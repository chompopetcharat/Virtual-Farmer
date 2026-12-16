"""Start a loopback-only trial with temporary credentials and SQLite storage."""
import getpass
import hashlib
import os
import secrets
import tempfile
from pathlib import Path

import uvicorn


if __name__ == "__main__":
    key = os.getenv("GEMINI_API_KEY") or getpass.getpass("Gemini API key (hidden): ").strip()
    if not key:
        raise SystemExit("Missing Gemini API key")
    code = secrets.token_urlsafe(12)
    with tempfile.TemporaryDirectory() as folder:
        os.environ.update(
            APP_ENV="local", STORAGE_BACKEND="sqlite",
            SQLITE_DB_PATH=str(Path(folder) / "trial.db"),
            GEMINI_API_KEY=key,
            INTERPRETER_MODEL=os.getenv("INTERPRETER_MODEL") or "gemini-3.1-flash-lite",
            FARMER_MODEL=os.getenv("FARMER_MODEL") or "gemini-2.5-flash",
            EVALUATOR_MODEL=os.getenv("EVALUATOR_MODEL") or "gemini-3.1-flash-lite",
            STRICT_FACT_TEXT="true", BYPASS_WINDOW_FOR_TESTING="true",
            SHARED_ACCESS_CODE_HASH=hashlib.sha256(code.encode()).hexdigest(),
            COMMITTEE_ACCESS_CODE_HASH="",
            ALLOWED_TESTER_ID_HASHES=hashlib.sha256(b"T01").hexdigest(),
        )
        print("http://127.0.0.1:8080   Tester: T01   Code:", code)
        print("Temporary session data will be removed on exit.")
        from app.main import app
        s = app.state.settings
        print(
            f"Models -> INTERPRETER: {s.interpreter_model} | "
            f"FARMER: {s.farmer_model} | EVALUATOR: {s.evaluator_model} | "
            f"STRICT_FACT_TEXT: {s.strict_fact_text}"
        )
        try:
            uvicorn.run(app, host="127.0.0.1", port=8080)
        finally:
            app.state.store._conn.close()
