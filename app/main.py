"""FastAPI single-application server for Virtual Farmer AI Agent (CASE-RB-01 Demo)."""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.content import DOMAIN_MAX_SCORES, L0_BRIEF, verify_content_hashes
from app.evaluator import evaluate_session_transcript
from app.llm_client import GeminiLLMClient, LLMClient
from app.pipeline import PipelineUnavailableError, run_conversation_pipeline
from app.security import detect_obvious_pii, generate_opaque_token, sha256_hex, verify_hash
from app.storage import DataStore, FirestoreStore, SQLiteStore, StoreConfig, StoreError, utc_now_ts

logger = logging.getLogger("virtual_farmer")
STATIC_DIR = Path(__file__).resolve().parent / "static"


class AccessVerifyRequest(BaseModel):
    shared_code: str = Field(min_length=1, max_length=128)
    tester_id: str = Field(min_length=1, max_length=64)
    acknowledged: bool
    browser_family: str = "Other"


class StartSessionRequest(BaseModel):
    pass


class SendMessageRequest(BaseModel):
    client_request_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=2000)
    client_click_epoch_ms: int | None = None


class FinishSessionRequest(BaseModel):
    reason: str = "MANUAL_END"  # MANUAL_END | TIMEOUT
    client_click_epoch_ms: int | None = None


class SuspendRequest(BaseModel):
    suspended: bool
    reason: str = ""


class IncidentRequest(BaseModel):
    reason: str = Field(min_length=1, max_length=256)


def _normalize_browser_family(raw: str) -> str:
    val = (raw or "").lower()
    if "edg" in val:
        return "Edge"
    if "chrome" in val:
        return "Chrome"
    return "Other"


def _effective_deadline(session: dict[str, Any]) -> float:
    return float(session["expires_at"]) + float(session.get("paused_seconds", 0.0))


def _remaining_seconds(session: dict[str, Any], now_ts: float) -> float:
    if session["status"] == "Recovering" and session.get("outage_started_at"):
        # Clock is paused at outage_started_at
        return max(0.0, _effective_deadline(session) - float(session["outage_started_at"]))
    if session["status"] != "Active":
        return 0.0
    return max(0.0, _effective_deadline(session) - now_ts)


def create_app(
    settings: Settings | None = None,
    store: DataStore | None = None,
    llm_client: LLMClient | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    content_hashes = verify_content_hashes(cfg.content_dir)

    store_cfg = StoreConfig(
        max_concurrent_sessions=cfg.max_concurrent_sessions,
        session_duration_seconds=cfg.session_duration_seconds,
        recovery_timeout_seconds=cfg.recovery_timeout_seconds,
        total_budget_thb=cfg.total_budget_thb,
        session_reserve_thb=cfg.session_reserve_thb,
        release_id=cfg.release_id,
        demo_window_start_iso=cfg.demo_window_start_iso,
        demo_window_end_iso=cfg.demo_window_end_iso,
        bypass_window_for_testing=cfg.bypass_window_for_testing,
    )

    if store is None:
        if cfg.storage_backend == "firestore":
            store = FirestoreStore(cfg.gcp_project_id, cfg.firestore_database, store_cfg)
        else:
            store = SQLiteStore(cfg.sqlite_db_path, store_cfg)

    llm = llm_client or GeminiLLMClient(api_key=cfg.gemini_api_key, usd_to_thb=cfg.usd_to_thb_rate)

    # Track in-flight per-session turn lock (one pending Farmer response at a time)
    session_locks: dict[str, asyncio.Lock] = {}

    def _get_lock(session_id: str) -> asyncio.Lock:
        lock = session_locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            session_locks[session_id] = lock
        return lock

    async def _run_evaluation_job(session_id: str) -> None:
        turns = store.list_turns(session_id)
        ev_out = await evaluate_session_transcript(
            llm=llm,
            evaluator_model=cfg.evaluator_model,
            turns=turns,
            eval_timeout_seconds=cfg.eval_timeout_seconds,
        )
        try:
            if ev_out.status == "PendingReview":
                logger.warning("Session %s evaluation PendingReview: %s", session_id[:8], ev_out.failure_reason)
            store.commit_evaluation(
                session_id=session_id,
                status=ev_out.status,
                items=ev_out.items,
                domain_scores=ev_out.domain_scores,
                total_score=ev_out.total_score,
                passed=ev_out.passed,
                feedback_th=ev_out.feedback_th,
                attempts_used=ev_out.attempts_used,
                cost_thb=ev_out.cost_thb,
                failure_reason=ev_out.failure_reason,
            )
        except StoreError:
            # CR-BS-05: incident terminated session before commit; ignore late result
            pass

    def _require_access_context(access_token: str | None) -> dict[str, Any]:
        if not access_token:
            raise HTTPException(status_code=401, detail={"code": "UNAUTHORIZED", "message": "กรุณายืนยันรหัสเข้าใช้งานก่อน"})
        ctx = store.get_access_context(sha256_hex(access_token))
        if not ctx or ctx.get("revoked"):
            raise HTTPException(status_code=401, detail={"code": "UNAUTHORIZED", "message": "สิทธิ์การใช้งานไม่ถูกต้องหรือหมดอายุ"})
        return ctx

    def _require_session_owner(session_id: str, access_token: str | None) -> dict[str, Any]:
        ctx = _require_access_context(access_token)
        sess = store.get_session(session_id)
        if not sess:
            raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": "ไม่พบรอบสนทนา"})
        if sess["access_token_hash"] != ctx["token_hash"]:
            raise HTTPException(status_code=403, detail={"code": "FORBIDDEN", "message": "ไม่มีสิทธิ์เข้าถึงรอบสนทนานี้"})
        return sess

    def _require_committee(committee_code: str | None) -> None:
        if not committee_code or not cfg.committee_access_code_hash:
            raise HTTPException(status_code=401, detail={"code": "UNAUTHORIZED", "message": "ไม่มีสิทธิ์ผู้ดูแลระบบ/กรรมการ"})
        if not verify_hash(committee_code, cfg.committee_access_code_hash):
            store.increment_counter("committee_access_denied")
            raise HTTPException(status_code=403, detail={"code": "FORBIDDEN", "message": "รหัสกรรมการไม่ถูกต้อง"})

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield

    app = FastAPI(title="Virtual Farmer AI Agent — CASE-RB-01 Demo", lifespan=lifespan)
    app.state.store = store
    app.state.settings = cfg
    app.state.content_hashes = content_hashes

    @app.exception_handler(StoreError)
    async def _store_err_handler(_req: Request, exc: StoreError):
        return JSONResponse(status_code=exc.status_code, content={"code": exc.code, "message": exc.message})

    @app.get("/")
    async def serve_index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok", "release_id": cfg.release_id}

    @app.post("/api/access/verify")
    async def verify_access(req: AccessVerifyRequest):
        if not req.acknowledged:
            store.increment_counter("access_denied_unacknowledged")
            raise HTTPException(status_code=400, detail={"code": "ACK_REQUIRED", "message": "กรุณาติ๊กรับทราบประกาศก่อนเข้าใช้งาน"})
        if not cfg.shared_access_code_hash or not verify_hash(req.shared_code, cfg.shared_access_code_hash):
            store.increment_counter("access_denied_bad_code")
            raise HTTPException(status_code=401, detail={"code": "INVALID_CODE", "message": "รหัสร่วมไม่ถูกต้อง"})

        tester_hash = sha256_hex(req.tester_id)
        if cfg.allowed_tester_id_hashes and tester_hash not in [h.lower() for h in cfg.allowed_tester_id_hashes]:
            store.increment_counter("access_denied_bad_tester")
            raise HTTPException(status_code=403, detail={"code": "INVALID_TESTER_ID", "message": "รหัสผู้ทดลองไม่อยู่ในรายการที่อนุญาต"})

        raw_token = generate_opaque_token()
        token_hash = sha256_hex(raw_token)
        store.create_access_context(token_hash, tester_hash, _normalize_browser_family(req.browser_family))
        return {
            "access_token": raw_token,
            "brief": L0_BRIEF,
            "duration_seconds": cfg.session_duration_seconds,
            "release_id": cfg.release_id,
        }

    @app.post("/api/sessions/start")
    async def start_session(
        x_access_token: str | None = Header(default=None),
    ):
        ctx = _require_access_context(x_access_token)
        t0 = time.monotonic()
        try:
            sess = store.reserve_and_start_session(ctx["token_hash"], ctx["tester_id_hash"])
        except StoreError:
            raise
        except Exception as e:
            store.record_prep_failure(ctx["tester_id_hash"], f"PREP_ERR:{type(e).__name__}")
            raise HTTPException(status_code=503, detail={"code": "PREP_FAILED", "message": "ไม่สามารถเตรียมรอบสนทนาได้ กรุณาลองใหม่"})

        if (time.monotonic() - t0) > cfg.prep_timeout_seconds:
            store.mark_incomplete(sess["session_id"], "PREP_TIMEOUT")
            store.record_prep_failure(ctx["tester_id_hash"], "PREP_TIMEOUT")
            raise HTTPException(status_code=504, detail={"code": "PREP_TIMEOUT", "message": "หมดเวลาเตรียมระบบ กรุณาลองใหม่"})

        now_ts = utc_now_ts()
        return {
            "session_id": sess["session_id"],
            "status": sess["status"],
            "server_now_ms": int(round(now_ts * 1000)),
            "expires_at_ms": int(round(_effective_deadline(sess) * 1000)),
            "remaining_seconds": round(_remaining_seconds(sess, now_ts), 2),
        }

    @app.post("/api/sessions/{session_id}/heartbeat")
    async def heartbeat(session_id: str, x_access_token: str | None = Header(default=None)):
        _require_session_owner(session_id, x_access_token)
        sess = store.update_heartbeat(session_id)
        now_ts = utc_now_ts()
        return {
            "session_id": session_id,
            "status": sess["status"],
            "review_state": sess["review_state"],
            "server_now_ms": int(round(now_ts * 1000)),
            "expires_at_ms": int(round(_effective_deadline(sess) * 1000)),
            "remaining_seconds": round(_remaining_seconds(sess, now_ts), 2),
            "recovery_remaining_seconds": (
                max(0.0, round(float(sess["recovery_deadline"]) - now_ts, 2))
                if sess["status"] == "Recovering" and sess.get("recovery_deadline")
                else None
            ),
        }

    @app.post("/api/sessions/{session_id}/message")
    async def send_message(
        session_id: str,
        req: SendMessageRequest,
        background_tasks: BackgroundTasks,
        x_access_token: str | None = Header(default=None),
    ):
        sess = _require_session_owner(session_id, x_access_token)

        # Idempotent replay check before lock/LLM
        existing = store.get_turn_by_request_id(session_id, req.client_request_id)
        if existing:
            now_ts = utc_now_ts()
            fresh = store.get_session(session_id) or sess
            return {
                "turn": existing,
                "idempotent_replay": True,
                "status": fresh["status"],
                "server_now_ms": int(round(now_ts * 1000)),
                "expires_at_ms": int(round(_effective_deadline(fresh) * 1000)),
                "remaining_seconds": round(_remaining_seconds(fresh, now_ts), 2),
            }

        if sess["review_state"] != "Clear" or sess["status"] == "Terminated":
            raise HTTPException(status_code=409, detail={"code": "SESSION_TERMINATED", "message": "รอบสนทนาถูกยุติแล้ว"})
        if sess["status"] not in ("Active", "Recovering"):
            raise HTTPException(status_code=409, detail={"code": "SESSION_CLOSED", "message": "รอบสนทนาปิดรับข้อความแล้ว"})

        # Check server deadline + click-before-zero proof (no grace period); paused while Recovering
        now_ts = utc_now_ts()
        if sess["status"] == "Recovering":
            if sess.get("recovery_deadline") and now_ts > float(sess["recovery_deadline"]):
                store.exit_recovery(session_id)
                raise HTTPException(status_code=409, detail={"code": "RECOVERY_TIMEOUT", "message": "เกินระยะเวลากู้คืนระบบ 60 วินาที"})
        else:
            deadline = _effective_deadline(sess)
            if now_ts > deadline:
                accepted_before_zero = False
                if req.client_click_epoch_ms is not None:
                    click_ts = req.client_click_epoch_ms / 1000.0
                    if click_ts <= deadline and (now_ts - click_ts) <= 2.0:
                        accepted_before_zero = True
                if not accepted_before_zero:
                    updated = store.finish_session(session_id, "TIMEOUT")
                    if updated["status"] == "Assessing":
                        background_tasks.add_task(_run_evaluation_job, session_id)
                    raise HTTPException(status_code=409, detail={"code": "SESSION_EXPIRED", "message": "หมดเวลาการซักประวัติแล้ว"})

        # CR-BS-01: Block obvious PII BEFORE creating Turn or sending to AI; timer keeps running
        pii_cats = detect_obvious_pii(req.message)
        if pii_cats:
            updated = store.record_pii_block(session_id)
            return JSONResponse(
                status_code=422,
                content={
                    "code": "PII_BLOCKED",
                    "message": "ตรวจพบข้อมูลที่อาจระบุตัวตนได้ (เบอร์โทรศัพท์ อีเมล หรือเลขบัตรประชาชน) กรุณาแก้ไขข้อความโดยใช้ข้อมูลสมมติแล้วส่งใหม่",
                    "remaining_seconds": round(_remaining_seconds(updated, utc_now_ts()), 2),
                },
            )

        lock = _get_lock(session_id)
        if lock.locked():
            raise HTTPException(status_code=429, detail={"code": "TURN_IN_FLIGHT", "message": "กรุณารอคำตอบจากเกษตรกรก่อนส่งข้อความถัดไป"})

        async with lock:
            # Re-check idempotency inside lock
            existing = store.get_turn_by_request_id(session_id, req.client_request_id)
            if existing:
                now_replay = utc_now_ts()
                fresh = store.get_session(session_id) or sess
                return {
                    "turn": existing,
                    "idempotent_replay": True,
                    "status": fresh["status"],
                    "server_now_ms": int(round(now_replay * 1000)),
                    "expires_at_ms": int(round(_effective_deadline(fresh) * 1000)),
                    "remaining_seconds": round(_remaining_seconds(fresh, now_replay), 2),
                }

            fresh_sess = store.get_session(session_id) or sess
            if fresh_sess["review_state"] != "Clear" or fresh_sess["status"] == "Terminated":
                raise HTTPException(status_code=409, detail={"code": "SESSION_TERMINATED", "message": "รอบสนทนาถูกยุติแล้ว"})
            if fresh_sess["status"] == "Recovering":
                if fresh_sess.get("recovery_deadline") and utc_now_ts() > float(fresh_sess["recovery_deadline"]):
                    store.exit_recovery(session_id)
                    raise HTTPException(status_code=409, detail={"code": "RECOVERY_TIMEOUT", "message": "เกินระยะเวลากู้คืนระบบ 60 วินาที"})

            turns = store.list_turns(session_id)
            try:
                out = await run_conversation_pipeline(
                    llm=llm,
                    interpreter_model=cfg.interpreter_model,
                    farmer_model=cfg.farmer_model,
                    user_text=req.message.strip(),
                    turns=turns,
                    disclosed_facts=list(fresh_sess.get("disclosed_facts", [])),
                    strict_fact_text=cfg.strict_fact_text,
                    turn_timeout_seconds=cfg.turn_timeout_seconds,
                )
            except PipelineUnavailableError as e:
                logger.warning("Session %s recovery triggered: %s", session_id[:8], e)
                rec_sess = store.enter_recovery(session_id, str(e))
                if rec_sess["status"] == "Terminated":
                    raise HTTPException(status_code=409, detail={"code": "RECOVERY_TIMEOUT", "message": "เกินระยะเวลากู้คืนระบบ 60 วินาที"})
                now_err = utc_now_ts()
                return JSONResponse(
                    status_code=503,
                    content={
                        "code": "RECOVERING",
                        "message": "ระบบเชื่อมต่อบริการ AI ขัดข้องชั่วคราว กำลังพักเวลาและกู้คืน (ไม่เกิน 60 วินาที)",
                        "status": rec_sess["status"],
                        "remaining_seconds": round(_remaining_seconds(rec_sess, now_err), 2),
                        "recovery_remaining_seconds": (
                            max(0.0, round(float(rec_sess["recovery_deadline"]) - now_err, 2))
                            if rec_sess.get("recovery_deadline")
                            else None
                        ),
                    },
                )

            if fresh_sess["status"] == "Recovering":
                fresh_sess = store.exit_recovery(session_id)
                if fresh_sess["status"] == "Terminated":
                    raise HTTPException(status_code=409, detail={"code": "RECOVERY_TIMEOUT", "message": "เกินระยะเวลากู้คืนระบบ 60 วินาที"})

            # Commit before displaying to client (TR-102)
            committed_turn = store.commit_turn(
                session_id=session_id,
                client_request_id=req.client_request_id,
                user_text=req.message.strip(),
                system_warning=out.system_warning,
                farmer_text=out.farmer_text,
                latency_ms=out.latency_ms,
                new_disclosed_facts=out.new_disclosed_facts,
                invocations=out.invocations,
            )
            after_sess = store.get_session(session_id) or fresh_sess
            now_done = utc_now_ts()
            return {
                "turn": committed_turn,
                "idempotent_replay": False,
                "status": after_sess["status"],
                "server_now_ms": int(round(now_done * 1000)),
                "expires_at_ms": int(round(_effective_deadline(after_sess) * 1000)),
                "remaining_seconds": round(_remaining_seconds(after_sess, now_done), 2),
            }

    @app.post("/api/sessions/{session_id}/finish")
    async def finish_session(
        session_id: str,
        req: FinishSessionRequest,
        background_tasks: BackgroundTasks,
        x_access_token: str | None = Header(default=None),
    ):
        sess = _require_session_owner(session_id, x_access_token)
        if sess["status"] in ("Active", "Recovering"):
            # Distinguish manual end before zero from timeout
            now_ts = utc_now_ts()
            deadline = _effective_deadline(sess)
            reason = "TIMEOUT" if now_ts >= deadline else ("MANUAL_END" if req.reason == "MANUAL_END" else "TIMEOUT")
            sess = store.finish_session(session_id, reason)
            if sess["status"] == "Assessing":
                background_tasks.add_task(_run_evaluation_job, session_id)
        return {"session_id": session_id, "status": sess["status"], "end_reason": sess.get("end_reason")}

    @app.post("/api/sessions/{session_id}/close")
    async def close_before_finish(session_id: str, x_access_token: str | None = Header(default=None)):
        sess = _require_session_owner(session_id, x_access_token)
        if sess["status"] in ("Active", "Recovering"):
            sess = store.mark_incomplete(session_id, "CLIENT_CLOSED")
        return {"session_id": session_id, "status": sess["status"]}

    @app.get("/api/sessions/{session_id}/review")
    async def get_review(session_id: str, x_access_token: str | None = Header(default=None)):
        sess = _require_session_owner(session_id, x_access_token)
        # CR-BS-03: Restricted session hides evaluation details
        if sess["review_state"] == "Restricted":
            return {
                "session_id": session_id,
                "status": "Terminated",
                "restricted": True,
                "transcript": [],
                "message": "รอบสนทนานี้ถูกจำกัดการเข้าถึงเพื่อตรวจสอบภายใน",
            }

        turns = store.list_turns(session_id)
        clean_transcript = [
            {
                "turn_index": t["turn_index"],
                "user_text": t["user_text"],
                "system_warning": t.get("system_warning"),
                "farmer_text": t.get("farmer_text"),
            }
            for t in turns
        ]
        ev = store.get_evaluation(session_id)
        payload: dict[str, Any] = {
            "session_id": session_id,
            "status": sess["status"],
            "transcript": clean_transcript,
        }
        if sess["status"] == "Completed" and ev and ev["status"] == "Completed":
            # AF-23 / PR-37: Show ONLY total, pass status, 4 domain bars, and domain feedback (NO item breakdown)
            domains_out = [
                {
                    "domain_id": did,
                    "domain_name": name,
                    "score": ev["domain_scores"].get(did, 0.0),
                    "max_score": max_s,
                }
                for did, (name, max_s) in DOMAIN_MAX_SCORES.items()
            ]
            payload.update(
                {
                    "total_score": ev["total_score"],
                    "max_score": 15.0,
                    "passed": ev["passed"],
                    "domains": domains_out,
                    "feedback_th": ev["feedback_th"],
                }
            )
        elif sess["status"] == "PendingReview":
            payload["message"] = "ระบบบันทึกบทสนทนาไว้เพื่อรอตรวจสอบภายใน รอบนี้ไม่สามารถแสดงผลคะแนนได้ และจะไม่มีการแจ้งคะแนนย้อนหลัง"
        elif sess["status"] == "Terminated":
            payload["message"] = "รอบสนทนาสิ้นสุดเนื่องจากไม่สามารถกู้คืนการเชื่อมต่อภายใน 60 วินาที ระบบเก็บข้อความที่ส่งสำเร็จไว้แล้วและงดประเมินคะแนนรอบนี้"
        return payload

    # --- Internal governance & CR-BS-03/04/05 controls (Committee / Developer only) ---
    @app.get("/api/internal/status")
    async def internal_status(x_committee_code: str | None = Header(default=None)):
        _require_committee(x_committee_code)
        return {
            "release_id": cfg.release_id,
            "suspended": store.is_system_suspended(),
            "budget": store.get_budget_summary(),
            "counters": store.get_counters(),
            "content_hashes": content_hashes,
            "models": {
                "interpreter": cfg.interpreter_model,
                "farmer": cfg.farmer_model,
                "evaluator": cfg.evaluator_model,
            },
            "strict_fact_text": cfg.strict_fact_text,
        }

    @app.post("/api/internal/suspend")
    async def internal_suspend(req: SuspendRequest, x_committee_code: str | None = Header(default=None)):
        _require_committee(x_committee_code)
        store.set_system_suspended(req.suspended, req.reason)
        return {"suspended": store.is_system_suspended(), "reason": req.reason}

    @app.post("/api/internal/sessions/{session_id}/incident")
    async def internal_incident(
        session_id: str,
        req: IncidentRequest,
        x_committee_code: str | None = Header(default=None),
    ):
        _require_committee(x_committee_code)
        sess = store.trigger_incident(session_id, req.reason)
        return {"session_id": session_id, "status": sess["status"], "review_state": sess["review_state"]}

    return app


app = create_app()
