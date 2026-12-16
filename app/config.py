"""Server configuration loaded strictly from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
CONTENT_DIR = BASE_DIR / "CASE-RB-01_v1.0"


def _parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    app_env: str = os.getenv("APP_ENV", "local")
    port: int = int(os.getenv("PORT", "8080"))
    storage_backend: str = os.getenv("STORAGE_BACKEND", "sqlite").lower()
    sqlite_db_path: str = os.getenv("SQLITE_DB_PATH", str(BASE_DIR / "data" / "app.db"))

    gcp_project_id: str = os.getenv("GCP_PROJECT_ID", "")
    firestore_database: str = os.getenv("FIRESTORE_DATABASE", "(default)")
    backup_dir: str = os.getenv("BACKUP_DIR", str(BASE_DIR / "backups"))
    backup_encryption_key: str = os.getenv("BACKUP_ENCRYPTION_KEY", "")

    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""), repr=False)
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL") or "gemini-3.1-flash-lite")
    interpreter_model: str = field(default_factory=lambda: os.getenv("INTERPRETER_MODEL") or os.getenv("GEMINI_MODEL") or "gemini-3.1-flash-lite")
    farmer_model: str = field(default_factory=lambda: os.getenv("FARMER_MODEL") or os.getenv("GEMINI_MODEL") or "gemini-2.5-flash")
    evaluator_model: str = field(default_factory=lambda: os.getenv("EVALUATOR_MODEL") or os.getenv("GEMINI_MODEL") or "gemini-3.1-flash-lite")
    strict_fact_text: bool = field(default_factory=lambda: (os.getenv("STRICT_FACT_TEXT") or "true").lower() != "false")
    usd_to_thb_rate: float = float(os.getenv("USD_TO_THB_RATE", "35.0"))

    shared_access_code_hash: str = os.getenv("SHARED_ACCESS_CODE_HASH", "")
    committee_access_code_hash: str = os.getenv("COMMITTEE_ACCESS_CODE_HASH", "")
    allowed_tester_id_hashes: list[str] = field(
        default_factory=lambda: _parse_csv(os.getenv("ALLOWED_TESTER_ID_HASHES", ""))
    )

    demo_window_start_iso: str = os.getenv("DEMO_WINDOW_START_ISO", "2026-12-19T09:00:00+07:00")
    demo_window_end_iso: str = os.getenv("DEMO_WINDOW_END_ISO", "2026-12-19T16:00:00+07:00")
    bypass_window_for_testing: bool = os.getenv("BYPASS_WINDOW_FOR_TESTING", "false").lower() == "true"

    max_concurrent_sessions: int = int(os.getenv("MAX_CONCURRENT_SESSIONS", "5"))
    session_duration_seconds: int = int(os.getenv("SESSION_DURATION_SECONDS", "300"))
    prep_timeout_seconds: int = int(os.getenv("PREP_TIMEOUT_SECONDS", "15"))
    recovery_timeout_seconds: int = int(os.getenv("RECOVERY_TIMEOUT_SECONDS", "60"))
    turn_timeout_seconds: float = float(os.getenv("TURN_TIMEOUT_SECONDS", "30.0"))
    eval_timeout_seconds: float = float(os.getenv("EVAL_TIMEOUT_SECONDS", "30.0"))

    total_budget_thb: float = float(os.getenv("TOTAL_BUDGET_THB", "1000.0"))
    dev_budget_thb: float = float(os.getenv("DEV_BUDGET_THB", "250.0"))
    session_reserve_thb: float = float(os.getenv("SESSION_RESERVE_THB", "5.0"))

    release_id: str = os.getenv("RELEASE_ID", "CASE-RB-01-DEMO-v1.0")
    content_dir: Path = CONTENT_DIR


def get_settings() -> Settings:
    return Settings()
