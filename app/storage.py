"""Atomic persistence layer supporting SQLite (local/tests) and Firestore (Cloud Run)."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

ACTIVE_RESERVATION_STATUSES = ("Preparing", "Held")
ACTIVE_SESSION_STATUSES = ("Active", "Recovering", "Closing", "Assessing")
TERMINAL_SESSION_STATUSES = ("Completed", "PendingReview", "Incomplete", "Terminated")


def utc_now_ts() -> float:
    return time.time()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class StoreError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass
class StoreConfig:
    max_concurrent_sessions: int = 5
    session_duration_seconds: int = 300
    recovery_timeout_seconds: int = 60
    total_budget_thb: float = 1000.0
    session_reserve_thb: float = 5.0
    release_id: str = "CASE-RB-01-DEMO-v1.0"
    demo_window_start_iso: str = "2026-12-19T09:00:00+07:00"
    demo_window_end_iso: str = "2026-12-19T16:00:00+07:00"
    bypass_window_for_testing: bool = False


def _window_is_open(cfg: StoreConfig, now_ts: float) -> bool:
    if cfg.bypass_window_for_testing:
        return True
    start_ts = datetime.fromisoformat(cfg.demo_window_start_iso).timestamp()
    end_ts = datetime.fromisoformat(cfg.demo_window_end_iso).timestamp()
    return start_ts <= now_ts <= end_ts


class DataStore(Protocol):
    def create_access_context(self, token_hash: str, tester_id_hash: str, browser_family: str) -> dict[str, Any]: ...
    def get_access_context(self, token_hash: str) -> dict[str, Any] | None: ...
    def increment_counter(self, name: str) -> None: ...
    def get_counters(self) -> dict[str, int]: ...
    def set_system_suspended(self, suspended: bool, reason: str = "") -> None: ...
    def is_system_suspended(self) -> bool: ...
    def reserve_and_start_session(self, access_token_hash: str, tester_id_hash: str) -> dict[str, Any]: ...
    def record_prep_failure(self, tester_id_hash: str, reason: str) -> None: ...
    def get_session(self, session_id: str) -> dict[str, Any] | None: ...
    def update_heartbeat(self, session_id: str) -> dict[str, Any]: ...
    def enter_recovery(self, session_id: str, reason: str) -> dict[str, Any]: ...
    def exit_recovery(self, session_id: str) -> dict[str, Any]: ...
    def get_turn_by_request_id(self, session_id: str, client_request_id: str) -> dict[str, Any] | None: ...
    def record_pii_block(self, session_id: str) -> dict[str, Any]: ...
    def commit_turn(
        self,
        session_id: str,
        client_request_id: str,
        user_text: str,
        system_warning: str | None,
        farmer_text: str | None,
        latency_ms: int,
        new_disclosed_facts: list[str],
        invocations: list[dict[str, Any]],
    ) -> dict[str, Any]: ...
    def list_turns(self, session_id: str) -> list[dict[str, Any]]: ...
    def finish_session(self, session_id: str, end_reason: str) -> dict[str, Any]: ...
    def mark_incomplete(self, session_id: str, reason: str = "CLIENT_CLOSED") -> dict[str, Any]: ...
    def commit_evaluation(
        self,
        session_id: str,
        status: str,
        items: list[dict[str, Any]],
        domain_scores: dict[str, float],
        total_score: float,
        passed: bool | None,
        feedback_th: str | None,
        attempts_used: int,
        cost_thb: float,
        failure_reason: str | None = None,
    ) -> dict[str, Any]: ...
    def get_evaluation(self, session_id: str) -> dict[str, Any] | None: ...
    def trigger_incident(self, session_id: str, reason: str) -> dict[str, Any]: ...
    def get_budget_summary(self) -> dict[str, float]: ...
    def export_groups(self) -> tuple[dict[str, Any], dict[str, Any]]: ...
    def delete_group_d(self) -> dict[str, Any]: ...


class SQLiteStore:
    """Thread-safe SQLite store with WAL mode and BEGIN IMMEDIATE atomic transactions."""

    def __init__(self, db_path: str | Path, cfg: StoreConfig):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            -- Group A-C: governance, counters, budget ledger
            CREATE TABLE IF NOT EXISTS system_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS counters (
                name TEXT PRIMARY KEY,
                count INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS budget_ledger (
                entry_id TEXT PRIMARY KEY,
                session_id TEXT,
                kind TEXT NOT NULL, -- 'confirmed' | 'pending'
                amount_thb REAL NOT NULL,
                provider TEXT,
                model TEXT,
                created_at REAL NOT NULL
            );

            -- Group D: session-scoped data
            CREATE TABLE IF NOT EXISTS access_contexts (
                token_hash TEXT PRIMARY KEY,
                tester_id_hash TEXT NOT NULL,
                browser_family TEXT NOT NULL,
                revoked INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS prep_failures (
                failure_id TEXT PRIMARY KEY,
                tester_id_hash TEXT NOT NULL,
                reason TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                access_token_hash TEXT NOT NULL,
                tester_id_hash TEXT NOT NULL,
                release_id TEXT NOT NULL,
                reservation_status TEXT NOT NULL, -- Preparing, Held, Released
                status TEXT NOT NULL,             -- Active, Recovering, Closing, Assessing, Completed, PendingReview, Incomplete, Terminated
                review_state TEXT NOT NULL DEFAULT 'Clear', -- Clear, Restricted
                started_at REAL NOT NULL,
                expires_at REAL NOT NULL,
                paused_seconds REAL NOT NULL DEFAULT 0.0,
                outage_started_at REAL,
                recovery_deadline REAL,
                last_heartbeat_at REAL NOT NULL,
                ended_at REAL,
                end_reason TEXT,
                reserved_budget_thb REAL NOT NULL,
                disclosed_facts_json TEXT NOT NULL DEFAULT '[]',
                scope_warning_count INTEGER NOT NULL DEFAULT 0,
                pii_blocked_count INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS turns (
                turn_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                turn_index INTEGER NOT NULL,
                client_request_id TEXT NOT NULL,
                user_text TEXT NOT NULL,
                system_warning TEXT,
                farmer_text TEXT,
                latency_ms INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                UNIQUE(session_id, client_request_id)
            );
            CREATE TABLE IF NOT EXISTS invocations (
                invocation_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                model TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                cost_thb REAL NOT NULL DEFAULT 0.0,
                meta_json TEXT NOT NULL DEFAULT '{}',
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS evaluations (
                session_id TEXT PRIMARY KEY,
                status TEXT NOT NULL, -- Completed | PendingReview
                items_json TEXT NOT NULL,
                domain_scores_json TEXT NOT NULL,
                total_score REAL,
                passed INTEGER,
                feedback_th TEXT,
                attempts_used INTEGER NOT NULL,
                failure_reason TEXT,
                created_at REAL NOT NULL
            );
            """
        )

    def _begin(self) -> None:
        self._conn.execute("BEGIN IMMEDIATE;")

    def _commit(self) -> None:
        self._conn.execute("COMMIT;")

    def _rollback(self) -> None:
        try:
            self._conn.execute("ROLLBACK;")
        except sqlite3.Error:
            pass

    @staticmethod
    def _row_to_session(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        d = dict(row)
        d["disclosed_facts"] = json.loads(d.pop("disclosed_facts_json", "[]"))
        return d

    def create_access_context(self, token_hash: str, tester_id_hash: str, browser_family: str) -> dict[str, Any]:
        now = utc_now_ts()
        with self._lock:
            self._begin()
            try:
                self._conn.execute(
                    "INSERT INTO access_contexts (token_hash, tester_id_hash, browser_family, revoked, created_at) VALUES (?, ?, ?, 0, ?)",
                    (token_hash, tester_id_hash, browser_family, now),
                )
                self._commit()
            except Exception:
                self._rollback()
                raise
        return {
            "token_hash": token_hash,
            "tester_id_hash": tester_id_hash,
            "browser_family": browser_family,
            "revoked": 0,
            "created_at": now,
        }

    def get_access_context(self, token_hash: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM access_contexts WHERE token_hash = ?", (token_hash,)
            ).fetchone()
            return dict(row) if row else None

    def increment_counter(self, name: str) -> None:
        with self._lock:
            self._begin()
            try:
                self._conn.execute(
                    "INSERT INTO counters (name, count) VALUES (?, 1) ON CONFLICT(name) DO UPDATE SET count = count + 1",
                    (name,),
                )
                self._commit()
            except Exception:
                self._rollback()
                raise

    def get_counters(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute("SELECT name, count FROM counters").fetchall()
            return {r["name"]: int(r["count"]) for r in rows}

    def set_system_suspended(self, suspended: bool, reason: str = "") -> None:
        with self._lock:
            self._begin()
            try:
                val = json.dumps({"suspended": suspended, "reason": reason, "updated_at": utc_now_iso()})
                self._conn.execute(
                    "INSERT INTO system_state (key, value) VALUES ('suspension', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (val,),
                )
                self._commit()
            except Exception:
                self._rollback()
                raise

    def is_system_suspended(self) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT value FROM system_state WHERE key = 'suspension'").fetchone()
            if not row:
                return False
            return bool(json.loads(row["value"]).get("suspended", False))

    def _budget_summary_unlocked(self) -> dict[str, float]:
        confirmed = self._conn.execute(
            "SELECT COALESCE(SUM(amount_thb), 0.0) FROM budget_ledger WHERE kind = 'confirmed'"
        ).fetchone()[0]
        pending = self._conn.execute(
            "SELECT COALESCE(SUM(amount_thb), 0.0) FROM budget_ledger WHERE kind = 'pending'"
        ).fetchone()[0]
        reserved = self._conn.execute(
            "SELECT COALESCE(SUM(reserved_budget_thb), 0.0) FROM sessions WHERE reservation_status = 'Held'"
        ).fetchone()[0]
        available = self.cfg.total_budget_thb - float(confirmed) - float(pending) - float(reserved)
        return {
            "total_budget_thb": self.cfg.total_budget_thb,
            "confirmed_thb": round(float(confirmed), 6),
            "pending_thb": round(float(pending), 6),
            "reserved_thb": round(float(reserved), 6),
            "available_thb": round(available, 6),
        }

    def get_budget_summary(self) -> dict[str, float]:
        with self._lock:
            return self._budget_summary_unlocked()

    def reserve_and_start_session(self, access_token_hash: str, tester_id_hash: str) -> dict[str, Any]:
        now = utc_now_ts()
        with self._lock:
            self._begin()
            try:
                susp_row = self._conn.execute("SELECT value FROM system_state WHERE key = 'suspension'").fetchone()
                if susp_row and json.loads(susp_row["value"]).get("suspended"):
                    self._conn.execute(
                        "INSERT INTO counters (name, count) VALUES ('rejected_suspended', 1) ON CONFLICT(name) DO UPDATE SET count = count + 1"
                    )
                    self._commit()
                    raise StoreError("SUSPENDED", "ระบบระงับการเปิดรอบใหม่ชั่วคราว", 503)

                if not _window_is_open(self.cfg, now):
                    self._conn.execute(
                        "INSERT INTO counters (name, count) VALUES ('rejected_window', 1) ON CONFLICT(name) DO UPDATE SET count = count + 1"
                    )
                    self._commit()
                    raise StoreError("WINDOW_CLOSED", "ขณะนี้อยู่นอกช่วงเวลาเปิดใช้งานที่กำหนด", 403)

                budget = self._budget_summary_unlocked()
                if budget["available_thb"] < self.cfg.session_reserve_thb:
                    self._conn.execute(
                        "INSERT INTO counters (name, count) VALUES ('rejected_budget', 1) ON CONFLICT(name) DO UPDATE SET count = count + 1"
                    )
                    self._commit()
                    raise StoreError("BUDGET_EXCEEDED", "งบประมาณไม่เพียงพอสำหรับเปิดรอบใหม่", 503)

                tester_active = self._conn.execute(
                    "SELECT COUNT(*) FROM sessions WHERE tester_id_hash = ? AND reservation_status IN ('Preparing', 'Held')",
                    (tester_id_hash,),
                ).fetchone()[0]
                if tester_active > 0:
                    self._conn.execute(
                        "INSERT INTO counters (name, count) VALUES ('rejected_duplicate_tester', 1) ON CONFLICT(name) DO UPDATE SET count = count + 1"
                    )
                    self._commit()
                    raise StoreError("TESTER_ACTIVE_EXISTS", "ไม่สามารถเริ่มรอบซ้อนในรหัสผู้ทดลองเดียวกันได้", 409)

                total_active = self._conn.execute(
                    "SELECT COUNT(*) FROM sessions WHERE reservation_status IN ('Preparing', 'Held')"
                ).fetchone()[0]
                if total_active >= self.cfg.max_concurrent_sessions:
                    self._conn.execute(
                        "INSERT INTO counters (name, count) VALUES ('rejected_capacity', 1) ON CONFLICT(name) DO UPDATE SET count = count + 1"
                    )
                    self._commit()
                    raise StoreError("CAPACITY_FULL", "ขณะนี้มีผู้ใช้งานเต็มจำนวนที่รองรับ กรุณาลองใหม่อีกครั้งในภายหลัง", 429)

                session_id = str(uuid.uuid4())
                expires_at = now + self.cfg.session_duration_seconds
                self._conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id, access_token_hash, tester_id_hash, release_id,
                        reservation_status, status, review_state, started_at, expires_at,
                        paused_seconds, last_heartbeat_at, reserved_budget_thb
                    ) VALUES (?, ?, ?, ?, 'Held', 'Active', 'Clear', ?, ?, 0.0, ?, ?)
                    """,
                    (
                        session_id,
                        access_token_hash,
                        tester_id_hash,
                        self.cfg.release_id,
                        now,
                        expires_at,
                        now,
                        self.cfg.session_reserve_thb,
                    ),
                )
                row = self._conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                self._commit()
                return self._row_to_session(row)  # type: ignore[return-value]
            except StoreError:
                raise
            except Exception:
                self._rollback()
                raise

    def record_prep_failure(self, tester_id_hash: str, reason: str) -> None:
        with self._lock:
            self._begin()
            try:
                self._conn.execute(
                    "INSERT INTO prep_failures (failure_id, tester_id_hash, reason, created_at) VALUES (?, ?, ?, ?)",
                    (str(uuid.uuid4()), tester_id_hash, reason, utc_now_ts()),
                )
                self._commit()
            except Exception:
                self._rollback()
                raise

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
            return self._row_to_session(row)

    def update_heartbeat(self, session_id: str) -> dict[str, Any]:
        now = utc_now_ts()
        with self._lock:
            self._begin()
            try:
                row = self._conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                if not row:
                    raise StoreError("NOT_FOUND", "ไม่พบรอบสนทนา", 404)
                s = self._row_to_session(row)
                assert s is not None
                if s["status"] == "Recovering" and s["recovery_deadline"] and now > float(s["recovery_deadline"]):
                    self._conn.execute(
                        "UPDATE sessions SET status = 'Terminated', reservation_status = 'Released', ended_at = ?, end_reason = 'RECOVERY_TIMEOUT' WHERE session_id = ?",
                        (now, session_id),
                    )
                else:
                    self._conn.execute("UPDATE sessions SET last_heartbeat_at = ? WHERE session_id = ?", (now, session_id))
                updated = self._conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                self._commit()
                return self._row_to_session(updated)  # type: ignore[return-value]
            except StoreError:
                self._rollback()
                raise
            except Exception:
                self._rollback()
                raise

    def enter_recovery(self, session_id: str, reason: str) -> dict[str, Any]:
        now = utc_now_ts()
        with self._lock:
            self._begin()
            try:
                row = self._conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                if not row:
                    raise StoreError("NOT_FOUND", "ไม่พบรอบสนทนา", 404)
                s = self._row_to_session(row)
                assert s is not None
                if s["status"] == "Active":
                    # Freeze remaining clock at first confirmed outage; recovery window is 60s without reset
                    self._conn.execute(
                        "UPDATE sessions SET status = 'Recovering', outage_started_at = ?, recovery_deadline = ? WHERE session_id = ?",
                        (now, now + self.cfg.recovery_timeout_seconds, session_id),
                    )
                elif s["status"] == "Recovering" and s["recovery_deadline"] and now > float(s["recovery_deadline"]):
                    self._conn.execute(
                        "UPDATE sessions SET status = 'Terminated', reservation_status = 'Released', ended_at = ?, end_reason = ? WHERE session_id = ?",
                        (now, reason or "RECOVERY_TIMEOUT", session_id),
                    )
                updated = self._conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                self._commit()
                return self._row_to_session(updated)  # type: ignore[return-value]
            except StoreError:
                self._rollback()
                raise
            except Exception:
                self._rollback()
                raise

    def exit_recovery(self, session_id: str) -> dict[str, Any]:
        now = utc_now_ts()
        with self._lock:
            self._begin()
            try:
                row = self._conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                if not row:
                    raise StoreError("NOT_FOUND", "ไม่พบรอบสนทนา", 404)
                s = self._row_to_session(row)
                assert s is not None
                if s["status"] == "Recovering":
                    if s["recovery_deadline"] and now > float(s["recovery_deadline"]):
                        self._conn.execute(
                            "UPDATE sessions SET status = 'Terminated', reservation_status = 'Released', ended_at = ?, end_reason = 'RECOVERY_TIMEOUT' WHERE session_id = ?",
                            (now, session_id),
                        )
                    else:
                        outage_start = float(s["outage_started_at"] or now)
                        paused_delta = max(0.0, now - outage_start)
                        self._conn.execute(
                            "UPDATE sessions SET status = 'Active', paused_seconds = paused_seconds + ?, outage_started_at = NULL, recovery_deadline = NULL WHERE session_id = ?",
                            (paused_delta, session_id),
                        )
                updated = self._conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                self._commit()
                return self._row_to_session(updated)  # type: ignore[return-value]
            except StoreError:
                self._rollback()
                raise
            except Exception:
                self._rollback()
                raise

    def get_turn_by_request_id(self, session_id: str, client_request_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM turns WHERE session_id = ? AND client_request_id = ?",
                (session_id, client_request_id),
            ).fetchone()
            return dict(row) if row else None

    def record_pii_block(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            self._begin()
            try:
                self._conn.execute(
                    "UPDATE sessions SET pii_blocked_count = pii_blocked_count + 1 WHERE session_id = ?",
                    (session_id,),
                )
                row = self._conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                self._commit()
                return self._row_to_session(row)  # type: ignore[return-value]
            except Exception:
                self._rollback()
                raise

    def commit_turn(
        self,
        session_id: str,
        client_request_id: str,
        user_text: str,
        system_warning: str | None,
        farmer_text: str | None,
        latency_ms: int,
        new_disclosed_facts: list[str],
        invocations: list[dict[str, Any]],
    ) -> dict[str, Any]:
        now = utc_now_ts()
        with self._lock:
            self._begin()
            try:
                existing = self._conn.execute(
                    "SELECT * FROM turns WHERE session_id = ? AND client_request_id = ?",
                    (session_id, client_request_id),
                ).fetchone()
                if existing:
                    self._commit()
                    d = dict(existing)
                    d["idempotent_replay"] = True
                    return d

                s_row = self._conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                if not s_row:
                    raise StoreError("NOT_FOUND", "ไม่พบรอบสนทนา", 404)
                s = self._row_to_session(s_row)
                assert s is not None
                if s["review_state"] != "Clear" or s["status"] == "Terminated":
                    raise StoreError("SESSION_TERMINATED", "รอบสนทนาถูกยุติแล้ว", 409)

                next_idx = self._conn.execute(
                    "SELECT COALESCE(MAX(turn_index), 0) + 1 FROM turns WHERE session_id = ?",
                    (session_id,),
                ).fetchone()[0]

                turn_id = str(uuid.uuid4())
                self._conn.execute(
                    """
                    INSERT INTO turns (turn_id, session_id, turn_index, client_request_id, user_text, system_warning, farmer_text, latency_ms, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (turn_id, session_id, int(next_idx), client_request_id, user_text, system_warning, farmer_text, latency_ms, now),
                )

                merged_facts = sorted(set(s["disclosed_facts"]) | set(new_disclosed_facts))
                warn_inc = 1 if system_warning else 0
                self._conn.execute(
                    "UPDATE sessions SET disclosed_facts_json = ?, scope_warning_count = scope_warning_count + ? WHERE session_id = ?",
                    (json.dumps(merged_facts), warn_inc, session_id),
                )

                for inv in invocations:
                    inv_id = str(uuid.uuid4())
                    cost_thb = float(inv.get("cost_thb", 0.0))
                    self._conn.execute(
                        """
                        INSERT INTO invocations (invocation_id, session_id, role, model, attempt, input_tokens, output_tokens, cost_thb, meta_json, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            inv_id,
                            session_id,
                            inv["role"],
                            inv["model"],
                            int(inv.get("attempt", 1)),
                            int(inv.get("input_tokens", 0)),
                            int(inv.get("output_tokens", 0)),
                            cost_thb,
                            json.dumps(inv.get("meta", {}), ensure_ascii=False),
                            now,
                        ),
                    )
                    if cost_thb > 0:
                        self._conn.execute(
                            "INSERT INTO budget_ledger (entry_id, session_id, kind, amount_thb, provider, model, created_at) VALUES (?, ?, 'confirmed', ?, 'gemini', ?, ?)",
                            (str(uuid.uuid4()), session_id, cost_thb, inv["model"], now),
                        )

                created = self._conn.execute("SELECT * FROM turns WHERE turn_id = ?", (turn_id,)).fetchone()
                self._commit()
                d = dict(created)
                d["idempotent_replay"] = False
                return d
            except StoreError:
                self._rollback()
                raise
            except Exception:
                self._rollback()
                raise

    def list_turns(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM turns WHERE session_id = ? ORDER BY turn_index ASC", (session_id,)
            ).fetchall()
            return [dict(r) for r in rows]

    def finish_session(self, session_id: str, end_reason: str) -> dict[str, Any]:
        now = utc_now_ts()
        with self._lock:
            self._begin()
            try:
                row = self._conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                if not row:
                    raise StoreError("NOT_FOUND", "ไม่พบรอบสนทนา", 404)
                s = self._row_to_session(row)
                assert s is not None
                if s["status"] in ("Active", "Recovering"):
                    self._conn.execute(
                        "UPDATE sessions SET status = 'Assessing', ended_at = ?, end_reason = ? WHERE session_id = ?",
                        (now, end_reason, session_id),
                    )
                updated = self._conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                self._commit()
                return self._row_to_session(updated)  # type: ignore[return-value]
            except StoreError:
                self._rollback()
                raise
            except Exception:
                self._rollback()
                raise

    def mark_incomplete(self, session_id: str, reason: str = "CLIENT_CLOSED") -> dict[str, Any]:
        now = utc_now_ts()
        with self._lock:
            self._begin()
            try:
                row = self._conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                if not row:
                    raise StoreError("NOT_FOUND", "ไม่พบรอบสนทนา", 404)
                s = self._row_to_session(row)
                assert s is not None
                if s["status"] in ("Active", "Recovering"):
                    self._conn.execute(
                        "UPDATE sessions SET status = 'Incomplete', reservation_status = 'Released', ended_at = ?, end_reason = ? WHERE session_id = ?",
                        (now, reason, session_id),
                    )
                updated = self._conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                self._commit()
                return self._row_to_session(updated)  # type: ignore[return-value]
            except StoreError:
                self._rollback()
                raise
            except Exception:
                self._rollback()
                raise

    def commit_evaluation(
        self,
        session_id: str,
        status: str,
        items: list[dict[str, Any]],
        domain_scores: dict[str, float],
        total_score: float,
        passed: bool | None,
        feedback_th: str | None,
        attempts_used: int,
        cost_thb: float,
        failure_reason: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now_ts()
        with self._lock:
            self._begin()
            try:
                row = self._conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                if not row:
                    raise StoreError("NOT_FOUND", "ไม่พบรอบสนทนา", 404)
                s = self._row_to_session(row)
                assert s is not None
                # CR-BS-05: If incident terminated before commit, reject evaluation commit
                if s["review_state"] != "Clear" or s["status"] != "Assessing":
                    raise StoreError("COMMIT_REJECTED", "ไม่สามารถบันทึกผลประเมินเนื่องจากสถานะรอบเปลี่ยนไปแล้ว", 409)

                existing_eval = self._conn.execute("SELECT * FROM evaluations WHERE session_id = ?", (session_id,)).fetchone()
                if existing_eval:
                    self._commit()
                    return self._row_to_eval(existing_eval)

                if status == "PendingReview":
                    stored_total = None
                    stored_passed = None
                    stored_feedback = None
                    stored_domains = {}
                else:
                    stored_total = total_score
                    stored_passed = 1 if passed else 0
                    stored_feedback = feedback_th
                    stored_domains = domain_scores

                self._conn.execute(
                    """
                    INSERT INTO evaluations (session_id, status, items_json, domain_scores_json, total_score, passed, feedback_th, attempts_used, failure_reason, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        status,
                        json.dumps(items, ensure_ascii=False),
                        json.dumps(stored_domains, ensure_ascii=False),
                        stored_total,
                        stored_passed,
                        stored_feedback,
                        attempts_used,
                        failure_reason,
                        now,
                    ),
                )
                self._conn.execute(
                    "UPDATE sessions SET status = ?, reservation_status = 'Released' WHERE session_id = ?",
                    (status, session_id),
                )
                if cost_thb > 0:
                    self._conn.execute(
                        "INSERT INTO budget_ledger (entry_id, session_id, kind, amount_thb, provider, model, created_at) VALUES (?, ?, 'confirmed', ?, 'gemini', 'evaluator', ?)",
                        (str(uuid.uuid4()), session_id, cost_thb, now),
                    )
                ev = self._conn.execute("SELECT * FROM evaluations WHERE session_id = ?", (session_id,)).fetchone()
                self._commit()
                return self._row_to_eval(ev)
            except StoreError:
                self._rollback()
                raise
            except Exception:
                self._rollback()
                raise

    @staticmethod
    def _row_to_eval(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["items"] = json.loads(d.pop("items_json", "[]"))
        d["domain_scores"] = json.loads(d.pop("domain_scores_json", "{}"))
        if d["passed"] is not None:
            d["passed"] = bool(d["passed"])
        return d

    def get_evaluation(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM evaluations WHERE session_id = ?", (session_id,)).fetchone()
            return self._row_to_eval(row) if row else None

    def trigger_incident(self, session_id: str, reason: str) -> dict[str, Any]:
        now = utc_now_ts()
        with self._lock:
            self._begin()
            try:
                row = self._conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                if not row:
                    raise StoreError("NOT_FOUND", "ไม่พบรอบสนทนา", 404)
                s = self._row_to_session(row)
                assert s is not None
                # CR-BS-03/04/05
                if s["status"] in ("Active", "Recovering", "Closing", "Assessing"):
                    self._conn.execute(
                        "UPDATE sessions SET review_state = 'Restricted', status = 'Terminated', reservation_status = 'Released', ended_at = COALESCE(ended_at, ?), end_reason = ? WHERE session_id = ?",
                        (now, f"INCIDENT:{reason}", session_id),
                    )
                else:
                    self._conn.execute(
                        "UPDATE sessions SET review_state = 'Restricted' WHERE session_id = ?",
                        (session_id,),
                    )
                updated = self._conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                self._commit()
                return self._row_to_session(updated)  # type: ignore[return-value]
            except StoreError:
                self._rollback()
                raise
            except Exception:
                self._rollback()
                raise

    def export_groups(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return separate Group A-C (governance/counters/cost) and Group D (session data)."""
        with self._lock:
            group_ac = {
                "exported_at": utc_now_iso(),
                "release_id": self.cfg.release_id,
                "system_state": [dict(r) for r in self._conn.execute("SELECT * FROM system_state").fetchall()],
                "counters": [dict(r) for r in self._conn.execute("SELECT * FROM counters").fetchall()],
                "budget_summary": self._budget_summary_unlocked(),
            }
            group_d = {
                "exported_at": utc_now_iso(),
                "access_contexts": [dict(r) for r in self._conn.execute("SELECT * FROM access_contexts").fetchall()],
                "prep_failures": [dict(r) for r in self._conn.execute("SELECT * FROM prep_failures").fetchall()],
                "sessions": [dict(r) for r in self._conn.execute("SELECT * FROM sessions").fetchall()],
                "turns": [dict(r) for r in self._conn.execute("SELECT * FROM turns").fetchall()],
                "invocations": [dict(r) for r in self._conn.execute("SELECT * FROM invocations").fetchall()],
                "evaluations": [dict(r) for r in self._conn.execute("SELECT * FROM evaluations").fetchall()],
                "budget_ledger": [dict(r) for r in self._conn.execute("SELECT * FROM budget_ledger").fetchall()],
            }
            return group_ac, group_d

    def delete_group_d(self) -> dict[str, Any]:
        """Delete all Group D session data while preserving anonymized Group A-C summaries."""
        with self._lock:
            self._begin()
            try:
                counts_before = {
                    t: int(self._conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
                    for t in ("access_contexts", "prep_failures", "sessions", "turns", "invocations", "evaluations")
                }
                # Roll up budget ledger into an anonymized aggregate entry before wiping session links
                confirmed_total = float(
                    self._conn.execute("SELECT COALESCE(SUM(amount_thb), 0.0) FROM budget_ledger WHERE kind = 'confirmed'").fetchone()[0]
                )
                for t in ("evaluations", "invocations", "turns", "sessions", "prep_failures", "access_contexts", "budget_ledger"):
                    self._conn.execute(f"DELETE FROM {t};")
                if confirmed_total > 0:
                    self._conn.execute(
                        "INSERT INTO budget_ledger (entry_id, session_id, kind, amount_thb, provider, model, created_at) VALUES (?, NULL, 'confirmed', ?, 'aggregate', 'aggregate_post_deletion', ?)",
                        (str(uuid.uuid4()), confirmed_total, utc_now_ts()),
                    )
                self._commit()
                return {
                    "deleted_at": utc_now_iso(),
                    "status": "Verified",
                    "deleted_counts": counts_before,
                    "aggregate_confirmed_cost_thb": round(confirmed_total, 6),
                }
            except Exception:
                self._rollback()
                raise


class FirestoreStore:
    """Google Cloud Firestore (Native Mode, asia-southeast1) store for Cloud Run."""

    def __init__(self, project_id: str, database: str, cfg: StoreConfig):
        from google.cloud import firestore  # lazy import for local sqlite-only tests

        self._fs = firestore
        self.db = firestore.Client(project=project_id or None, database=database)
        self.cfg = cfg

    def _col(self, name: str):
        return self.db.collection(name)

    def create_access_context(self, token_hash: str, tester_id_hash: str, browser_family: str) -> dict[str, Any]:
        doc = {
            "token_hash": token_hash,
            "tester_id_hash": tester_id_hash,
            "browser_family": browser_family,
            "revoked": 0,
            "created_at": utc_now_ts(),
        }
        self._col("d_access_contexts").document(token_hash).set(doc)
        return doc

    def get_access_context(self, token_hash: str) -> dict[str, Any] | None:
        snap = self._col("d_access_contexts").document(token_hash).get()
        return snap.to_dict() if snap.exists else None

    def increment_counter(self, name: str) -> None:
        ref = self._col("ac_counters").document(name)
        ref.set({"name": name, "count": self._fs.Increment(1)}, merge=True)

    def get_counters(self) -> dict[str, int]:
        return {d.id: int((d.to_dict() or {}).get("count", 0)) for d in self._col("ac_counters").stream()}

    def set_system_suspended(self, suspended: bool, reason: str = "") -> None:
        self._col("ac_system_state").document("suspension").set(
            {"suspended": suspended, "reason": reason, "updated_at": utc_now_iso()}
        )

    def is_system_suspended(self) -> bool:
        snap = self._col("ac_system_state").document("suspension").get()
        return bool((snap.to_dict() or {}).get("suspended", False)) if snap.exists else False

    def get_budget_summary(self) -> dict[str, float]:
        snap = self._col("ac_system_state").document("budget_summary").get()
        data = snap.to_dict() if snap.exists else {}
        confirmed = float(data.get("confirmed_thb", 0.0))
        pending = float(data.get("pending_thb", 0.0))
        reserved = float(data.get("reserved_thb", 0.0))
        return {
            "total_budget_thb": self.cfg.total_budget_thb,
            "confirmed_thb": round(confirmed, 6),
            "pending_thb": round(pending, 6),
            "reserved_thb": round(reserved, 6),
            "available_thb": round(self.cfg.total_budget_thb - confirmed - pending - reserved, 6),
        }

    def reserve_and_start_session(self, access_token_hash: str, tester_id_hash: str) -> dict[str, Any]:
        now = utc_now_ts()
        susp_ref = self._col("ac_system_state").document("suspension")
        budget_ref = self._col("ac_system_state").document("budget_summary")
        pool_ref = self._col("ac_system_state").document("active_pool")

        @self._fs.transactional
        def _txn(transaction):
            susp = susp_ref.get(transaction=transaction)
            if susp.exists and (susp.to_dict() or {}).get("suspended"):
                raise StoreError("SUSPENDED", "ระบบระงับการเปิดรอบใหม่ชั่วคราว", 503)
            if not _window_is_open(self.cfg, now):
                raise StoreError("WINDOW_CLOSED", "ขณะนี้อยู่นอกช่วงเวลาเปิดใช้งานที่กำหนด", 403)

            b_snap = budget_ref.get(transaction=transaction)
            b = b_snap.to_dict() if b_snap.exists else {}
            confirmed = float(b.get("confirmed_thb", 0.0))
            pending = float(b.get("pending_thb", 0.0))
            reserved = float(b.get("reserved_thb", 0.0))
            available = self.cfg.total_budget_thb - confirmed - pending - reserved
            if available < self.cfg.session_reserve_thb:
                raise StoreError("BUDGET_EXCEEDED", "งบประมาณไม่เพียงพอสำหรับเปิดรอบใหม่", 503)

            p_snap = pool_ref.get(transaction=transaction)
            pool = (p_snap.to_dict() or {}).get("active_by_tester", {}) if p_snap.exists else {}
            if tester_id_hash in pool:
                raise StoreError("TESTER_ACTIVE_EXISTS", "ไม่สามารถเริ่มรอบซ้อนในรหัสผู้ทดลองเดียวกันได้", 409)
            if len(pool) >= self.cfg.max_concurrent_sessions:
                raise StoreError("CAPACITY_FULL", "ขณะนี้มีผู้ใช้งานเต็มจำนวนที่รองรับ กรุณาลองใหม่อีกครั้งในภายหลัง", 429)

            session_id = str(uuid.uuid4())
            pool[tester_id_hash] = session_id
            transaction.set(pool_ref, {"active_by_tester": pool})
            transaction.set(
                budget_ref,
                {
                    "confirmed_thb": confirmed,
                    "pending_thb": pending,
                    "reserved_thb": reserved + self.cfg.session_reserve_thb,
                },
            )
            sess_doc = {
                "session_id": session_id,
                "access_token_hash": access_token_hash,
                "tester_id_hash": tester_id_hash,
                "release_id": self.cfg.release_id,
                "reservation_status": "Held",
                "status": "Active",
                "review_state": "Clear",
                "started_at": now,
                "expires_at": now + self.cfg.session_duration_seconds,
                "paused_seconds": 0.0,
                "outage_started_at": None,
                "recovery_deadline": None,
                "last_heartbeat_at": now,
                "ended_at": None,
                "end_reason": None,
                "reserved_budget_thb": self.cfg.session_reserve_thb,
                "disclosed_facts": [],
                "scope_warning_count": 0,
                "pii_blocked_count": 0,
            }
            transaction.set(self._col("d_sessions").document(session_id), sess_doc)
            return sess_doc

        try:
            return _txn(self.db.transaction())
        except StoreError as e:
            counter_map = {
                "SUSPENDED": "rejected_suspended",
                "WINDOW_CLOSED": "rejected_window",
                "BUDGET_EXCEEDED": "rejected_budget",
                "TESTER_ACTIVE_EXISTS": "rejected_duplicate_tester",
                "CAPACITY_FULL": "rejected_capacity",
            }
            if e.code in counter_map:
                self.increment_counter(counter_map[e.code])
            raise

    def record_prep_failure(self, tester_id_hash: str, reason: str) -> None:
        fid = str(uuid.uuid4())
        self._col("d_prep_failures").document(fid).set(
            {"failure_id": fid, "tester_id_hash": tester_id_hash, "reason": reason, "created_at": utc_now_ts()}
        )

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        snap = self._col("d_sessions").document(session_id).get()
        return snap.to_dict() if snap.exists else None

    def _release_pool_and_reserve(self, transaction, tester_id_hash: str, reserved_amount: float) -> None:
        pool_ref = self._col("ac_system_state").document("active_pool")
        budget_ref = self._col("ac_system_state").document("budget_summary")
        p_snap = pool_ref.get(transaction=transaction)
        b_snap = budget_ref.get(transaction=transaction)
        pool = (p_snap.to_dict() or {}).get("active_by_tester", {}) if p_snap.exists else {}
        pool.pop(tester_id_hash, None)
        b = b_snap.to_dict() if b_snap.exists else {}
        reserved = max(0.0, float(b.get("reserved_thb", 0.0)) - reserved_amount)
        transaction.set(pool_ref, {"active_by_tester": pool})
        transaction.set(
            budget_ref,
            {
                "confirmed_thb": float(b.get("confirmed_thb", 0.0)),
                "pending_thb": float(b.get("pending_thb", 0.0)),
                "reserved_thb": reserved,
            },
        )

    def update_heartbeat(self, session_id: str) -> dict[str, Any]:
        now = utc_now_ts()
        sess_ref = self._col("d_sessions").document(session_id)

        @self._fs.transactional
        def _txn(transaction):
            snap = sess_ref.get(transaction=transaction)
            if not snap.exists:
                raise StoreError("NOT_FOUND", "ไม่พบรอบสนทนา", 404)
            s = snap.to_dict() or {}
            if s["status"] == "Recovering" and s.get("recovery_deadline") and now > float(s["recovery_deadline"]):
                if s.get("reservation_status") == "Held":
                    self._release_pool_and_reserve(transaction, s["tester_id_hash"], float(s["reserved_budget_thb"]))
                s.update({"status": "Terminated", "reservation_status": "Released", "ended_at": now, "end_reason": "RECOVERY_TIMEOUT"})
            else:
                s["last_heartbeat_at"] = now
            transaction.set(sess_ref, s)
            return s

        return _txn(self.db.transaction())

    def enter_recovery(self, session_id: str, reason: str) -> dict[str, Any]:
        now = utc_now_ts()
        sess_ref = self._col("d_sessions").document(session_id)

        @self._fs.transactional
        def _txn(transaction):
            snap = sess_ref.get(transaction=transaction)
            if not snap.exists:
                raise StoreError("NOT_FOUND", "ไม่พบรอบสนทนา", 404)
            s = snap.to_dict() or {}
            if s["status"] == "Active":
                s.update({"status": "Recovering", "outage_started_at": now, "recovery_deadline": now + self.cfg.recovery_timeout_seconds})
            elif s["status"] == "Recovering" and s.get("recovery_deadline") and now > float(s["recovery_deadline"]):
                if s.get("reservation_status") == "Held":
                    self._release_pool_and_reserve(transaction, s["tester_id_hash"], float(s["reserved_budget_thb"]))
                s.update({"status": "Terminated", "reservation_status": "Released", "ended_at": now, "end_reason": reason or "RECOVERY_TIMEOUT"})
            transaction.set(sess_ref, s)
            return s

        return _txn(self.db.transaction())

    def exit_recovery(self, session_id: str) -> dict[str, Any]:
        now = utc_now_ts()
        sess_ref = self._col("d_sessions").document(session_id)

        @self._fs.transactional
        def _txn(transaction):
            snap = sess_ref.get(transaction=transaction)
            if not snap.exists:
                raise StoreError("NOT_FOUND", "ไม่พบรอบสนทนา", 404)
            s = snap.to_dict() or {}
            if s["status"] == "Recovering":
                if s.get("recovery_deadline") and now > float(s["recovery_deadline"]):
                    if s.get("reservation_status") == "Held":
                        self._release_pool_and_reserve(transaction, s["tester_id_hash"], float(s["reserved_budget_thb"]))
                    s.update({"status": "Terminated", "reservation_status": "Released", "ended_at": now, "end_reason": "RECOVERY_TIMEOUT"})
                else:
                    paused_delta = max(0.0, now - float(s.get("outage_started_at") or now))
                    s.update({"status": "Active", "paused_seconds": float(s.get("paused_seconds", 0.0)) + paused_delta, "outage_started_at": None, "recovery_deadline": None})
                transaction.set(sess_ref, s)
            return s

        return _txn(self.db.transaction())

    def get_turn_by_request_id(self, session_id: str, client_request_id: str) -> dict[str, Any] | None:
        snap = self._col("d_sessions").document(session_id).collection("turns").document(client_request_id).get()
        return snap.to_dict() if snap.exists else None

    def record_pii_block(self, session_id: str) -> dict[str, Any]:
        sess_ref = self._col("d_sessions").document(session_id)
        sess_ref.update({"pii_blocked_count": self._fs.Increment(1)})
        return self.get_session(session_id) or {}

    def commit_turn(
        self,
        session_id: str,
        client_request_id: str,
        user_text: str,
        system_warning: str | None,
        farmer_text: str | None,
        latency_ms: int,
        new_disclosed_facts: list[str],
        invocations: list[dict[str, Any]],
    ) -> dict[str, Any]:
        now = utc_now_ts()
        sess_ref = self._col("d_sessions").document(session_id)
        turn_ref = sess_ref.collection("turns").document(client_request_id)
        budget_ref = self._col("ac_system_state").document("budget_summary")

        @self._fs.transactional
        def _txn(transaction):
            existing = turn_ref.get(transaction=transaction)
            if existing.exists:
                d = existing.to_dict() or {}
                d["idempotent_replay"] = True
                return d
            s_snap = sess_ref.get(transaction=transaction)
            if not s_snap.exists:
                raise StoreError("NOT_FOUND", "ไม่พบรอบสนทนา", 404)
            s = s_snap.to_dict() or {}
            if s.get("review_state") != "Clear" or s.get("status") == "Terminated":
                raise StoreError("SESSION_TERMINATED", "รอบสนทนาถูกยุติแล้ว", 409)

            b_snap = budget_ref.get(transaction=transaction)
            b = b_snap.to_dict() if b_snap.exists else {}
            turn_index = int(s.get("turn_count", 0)) + 1
            turn_doc = {
                "turn_id": str(uuid.uuid4()),
                "session_id": session_id,
                "turn_index": turn_index,
                "client_request_id": client_request_id,
                "user_text": user_text,
                "system_warning": system_warning,
                "farmer_text": farmer_text,
                "latency_ms": latency_ms,
                "created_at": now,
            }
            transaction.set(turn_ref, turn_doc)

            added_cost = sum(float(i.get("cost_thb", 0.0)) for i in invocations)
            merged_facts = sorted(set(s.get("disclosed_facts", [])) | set(new_disclosed_facts))
            s["turn_count"] = turn_index
            s["disclosed_facts"] = merged_facts
            if system_warning:
                s["scope_warning_count"] = int(s.get("scope_warning_count", 0)) + 1
            transaction.set(sess_ref, s)

            for inv in invocations:
                inv_id = str(uuid.uuid4())
                transaction.set(
                    sess_ref.collection("invocations").document(inv_id),
                    {"invocation_id": inv_id, "session_id": session_id, "created_at": now, **inv},
                )
            if added_cost > 0:
                transaction.set(
                    budget_ref,
                    {
                        "confirmed_thb": float(b.get("confirmed_thb", 0.0)) + added_cost,
                        "pending_thb": float(b.get("pending_thb", 0.0)),
                        "reserved_thb": float(b.get("reserved_thb", 0.0)),
                    },
                )
            d = dict(turn_doc)
            d["idempotent_replay"] = False
            return d

        return _txn(self.db.transaction())

    def list_turns(self, session_id: str) -> list[dict[str, Any]]:
        docs = self._col("d_sessions").document(session_id).collection("turns").order_by("turn_index").stream()
        return [d.to_dict() for d in docs]

    def finish_session(self, session_id: str, end_reason: str) -> dict[str, Any]:
        now = utc_now_ts()
        sess_ref = self._col("d_sessions").document(session_id)

        @self._fs.transactional
        def _txn(transaction):
            snap = sess_ref.get(transaction=transaction)
            if not snap.exists:
                raise StoreError("NOT_FOUND", "ไม่พบรอบสนทนา", 404)
            s = snap.to_dict() or {}
            if s["status"] in ("Active", "Recovering"):
                s.update({"status": "Assessing", "ended_at": now, "end_reason": end_reason})
                transaction.set(sess_ref, s)
            return s

        return _txn(self.db.transaction())

    def mark_incomplete(self, session_id: str, reason: str = "CLIENT_CLOSED") -> dict[str, Any]:
        now = utc_now_ts()
        sess_ref = self._col("d_sessions").document(session_id)

        @self._fs.transactional
        def _txn(transaction):
            snap = sess_ref.get(transaction=transaction)
            if not snap.exists:
                raise StoreError("NOT_FOUND", "ไม่พบรอบสนทนา", 404)
            s = snap.to_dict() or {}
            if s["status"] in ("Active", "Recovering"):
                if s.get("reservation_status") == "Held":
                    self._release_pool_and_reserve(transaction, s["tester_id_hash"], float(s["reserved_budget_thb"]))
                s.update({"status": "Incomplete", "reservation_status": "Released", "ended_at": now, "end_reason": reason})
                transaction.set(sess_ref, s)
            return s

        return _txn(self.db.transaction())

    def commit_evaluation(
        self,
        session_id: str,
        status: str,
        items: list[dict[str, Any]],
        domain_scores: dict[str, float],
        total_score: float,
        passed: bool | None,
        feedback_th: str | None,
        attempts_used: int,
        cost_thb: float,
        failure_reason: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now_ts()
        sess_ref = self._col("d_sessions").document(session_id)
        eval_ref = self._col("d_evaluations").document(session_id)
        budget_ref = self._col("ac_system_state").document("budget_summary")
        pool_ref = self._col("ac_system_state").document("active_pool")

        @self._fs.transactional
        def _txn(transaction):
            existing = eval_ref.get(transaction=transaction)
            if existing.exists:
                return existing.to_dict() or {}
            s_snap = sess_ref.get(transaction=transaction)
            if not s_snap.exists:
                raise StoreError("NOT_FOUND", "ไม่พบรอบสนทนา", 404)
            s = s_snap.to_dict() or {}
            if s.get("review_state") != "Clear" or s.get("status") != "Assessing":
                raise StoreError("COMMIT_REJECTED", "ไม่สามารถบันทึกผลประเมินเนื่องจากสถานะรอบเปลี่ยนไปแล้ว", 409)

            b_snap = budget_ref.get(transaction=transaction)
            p_snap = pool_ref.get(transaction=transaction)
            pool = (p_snap.to_dict() or {}).get("active_by_tester", {}) if p_snap.exists else {}
            pool.pop(s["tester_id_hash"], None)
            b = b_snap.to_dict() if b_snap.exists else {}
            transaction.set(pool_ref, {"active_by_tester": pool})
            transaction.set(
                budget_ref,
                {
                    "confirmed_thb": float(b.get("confirmed_thb", 0.0)) + cost_thb,
                    "pending_thb": float(b.get("pending_thb", 0.0)),
                    "reserved_thb": max(0.0, float(b.get("reserved_thb", 0.0)) - float(s["reserved_budget_thb"])),
                },
            )
            ev_doc = {
                "session_id": session_id,
                "status": status,
                "items": items,
                "domain_scores": {} if status == "PendingReview" else domain_scores,
                "total_score": None if status == "PendingReview" else total_score,
                "passed": None if status == "PendingReview" else bool(passed),
                "feedback_th": None if status == "PendingReview" else feedback_th,
                "attempts_used": attempts_used,
                "failure_reason": failure_reason,
                "created_at": now,
            }
            transaction.set(eval_ref, ev_doc)
            s.update({"status": status, "reservation_status": "Released"})
            transaction.set(sess_ref, s)
            return ev_doc

        return _txn(self.db.transaction())

    def get_evaluation(self, session_id: str) -> dict[str, Any] | None:
        snap = self._col("d_evaluations").document(session_id).get()
        return snap.to_dict() if snap.exists else None

    def trigger_incident(self, session_id: str, reason: str) -> dict[str, Any]:
        now = utc_now_ts()
        sess_ref = self._col("d_sessions").document(session_id)

        @self._fs.transactional
        def _txn(transaction):
            snap = sess_ref.get(transaction=transaction)
            if not snap.exists:
                raise StoreError("NOT_FOUND", "ไม่พบรอบสนทนา", 404)
            s = snap.to_dict() or {}
            if s["status"] in ("Active", "Recovering", "Closing", "Assessing"):
                if s.get("reservation_status") == "Held":
                    self._release_pool_and_reserve(transaction, s["tester_id_hash"], float(s["reserved_budget_thb"]))
                s.update({"review_state": "Restricted", "status": "Terminated", "reservation_status": "Released", "ended_at": s.get("ended_at") or now, "end_reason": f"INCIDENT:{reason}"})
            else:
                s["review_state"] = "Restricted"
            transaction.set(sess_ref, s)
            return s

        return _txn(self.db.transaction())

    def export_groups(self) -> tuple[dict[str, Any], dict[str, Any]]:
        group_ac = {
            "exported_at": utc_now_iso(),
            "release_id": self.cfg.release_id,
            "system_state": {d.id: d.to_dict() for d in self._col("ac_system_state").stream()},
            "counters": self.get_counters(),
            "budget_summary": self.get_budget_summary(),
        }
        sessions = []
        for s_doc in self._col("d_sessions").stream():
            s_data = s_doc.to_dict() or {}
            s_data["turns"] = [t.to_dict() for t in s_doc.reference.collection("turns").stream()]
            s_data["invocations"] = [i.to_dict() for i in s_doc.reference.collection("invocations").stream()]
            sessions.append(s_data)
        group_d = {
            "exported_at": utc_now_iso(),
            "access_contexts": [d.to_dict() for d in self._col("d_access_contexts").stream()],
            "prep_failures": [d.to_dict() for d in self._col("d_prep_failures").stream()],
            "sessions": sessions,
            "evaluations": [d.to_dict() for d in self._col("d_evaluations").stream()],
        }
        return group_ac, group_d

    def delete_group_d(self) -> dict[str, Any]:
        deleted = {"access_contexts": 0, "prep_failures": 0, "sessions": 0, "evaluations": 0}
        for col_name, key in (("d_access_contexts", "access_contexts"), ("d_prep_failures", "prep_failures"), ("d_evaluations", "evaluations")):
            for doc in self._col(col_name).stream():
                doc.reference.delete()
                deleted[key] += 1
        for s_doc in self._col("d_sessions").stream():
            for sub in ("turns", "invocations"):
                for sub_doc in s_doc.reference.collection(sub).stream():
                    sub_doc.reference.delete()
            s_doc.reference.delete()
            deleted["sessions"] += 1
        return {"deleted_at": utc_now_iso(), "status": "Verified", "deleted_counts": deleted}
