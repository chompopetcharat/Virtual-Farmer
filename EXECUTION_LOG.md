# EXECUTION_LOG — Virtual Farmer AI Agent (Demo Milestone 1)

Project: Veterinary Outbreak Investigation Simulator — History Taking (`CASE-RB-01`)
Plan Baseline: `DEMO_IMPLEMENTATION_PLAN.md` v1.0 Frozen (16 Dec 2026)
Remaining Budget at Start: 18 hours · Demo Day: 19 Dec 2026 09:00–16:00 (Asia/Bangkok)

---

## 1. Milestone Tracking

| Task | Status | Effort | Summary & Verified Evidence |
|---|---|---|---|
| `M1-01` | **PASS** | 0.5 h | Verified 64 workspace files and SHA-256 hashes (100% match across `CASE-RB-01_v1.0/`, `BACKEND_*`, `TECHNICAL_*`, `APP_FLOW*`). Frozen specs untouched. |
| `M1-02` | **PASS** | 0.5 h | Verified `A01`, `A02`, `A03`. Owner resolved `CONTENT-ISSUE-01` and `CONTENT-ISSUE-02` (strict L2 sub-fact matching for supplementary items). |
| `M1-03` | **PASS** | 0.5 h | Service readiness, budget ledger (1,000 THB ceiling; 0 THB spent), and Demo window `19 Dec 2026 09:00–16:00` recorded. |
| `M1-04` | **PASS** | 1.0 h | `G01`–`G08` evaluated. Owner approved **Option B2** (`Python FastAPI` + `Google Cloud Run asia-southeast1` + `Firestore` + `Groq API` with ZDR) + Colab notebook `notebooks/IP_T01_12_Groq_Screening.ipynb`. |
| `M1-05` | **PASS (Local Git)** | 0.5 h | Initialized local Git repo (`git init`), `.gitignore` protecting `.env`/secrets/`data/`/`backups/`, `.env.example`, `requirements.txt`, `Dockerfile`. *(Remote Private GitHub push pending owner repo/credentials.)* |
| `M1-06` | **PASS** | 1.0 h | Built Pre-01 gate, `01` L0 brief, `02`/`03` KU UI (`app/static/index.html`), atomic max-5 capacity, 1 active/Tester ID, budget/window/suspension checks (`app/storage.py`, `app/main.py`). |
| `M1-07` | **PASS (Mocked)** | 2.0 h | Built 4-stage pipeline (`app/pipeline.py`): Interpreter (`<=2`), programmatic Disclosure Controller (`app/content.py`), Farmer (`<=3`), Validator (`CF-12` exact `ไม่แน่ใจ`, `CR-BS-01` PII blocker, mixed/pure `D28` scope warnings). |
| `M1-08` | **PASS (Mocked)** | 0.5 h | Verified normal & challenging disclosure/safety tests via `tests/test_pipeline_and_evaluator.py` and `tests/test_demo_controls.py`. |
| `M1-10` | **PASS** | 1.0 h | Implemented server-governed 300 s clock, click-before-zero boundary (no grace), `heartbeat`, 60 s non-resetting `Recovering` state, `Incomplete` on tab close, and `CR-BS-03/04/05` incident controls. |
| `M1-11`–`M1-12` | **PASS (Mocked)** | 2.5 h | Implemented separated 14-item Rubric Evaluator (`app/evaluator.py`), genuine interviewer-quote substring check, domain scores (`3+4+4+4=15`, pass `>=9`), 1 permitted retry, `PendingReview` fallback, empty-transcript `0/15`, and student-safe review payload. |
| `M1-13` | **READY (Artifacts)** | 1.0 h | Created `Dockerfile`, `FirestoreStore` (`asia-southeast1`), `scripts/backup_and_retention.py`, and `scripts/deploy_cloud_run.md`. *(Actual `gcloud run deploy` pending owner Cloud project/billing & `gcloud` CLI.)* |
| `M1-14`–`M1-16` | **PARTIAL (Offline Verified)** | — | `13/13` pytest tests + live Uvicorn HTTP probe (`/`, `/healthz`, `/api/access/verify`) PASSED. Live Groq `IP-T01`–`12` / `A04`–`A23` / `DT-01`–`14` and external Cloud Run URL tests remain **Not Tested** until owner supplies `GROQ_API_KEY` and deploys to Cloud Run. |

---

## 2. Verification Results (Post-Final Edit)

- `.\.venv\Scripts\python.exe -m pytest -v`: **13 passed** (`tests/test_demo_controls.py` [9], `tests/test_pipeline_and_evaluator.py` [4]) using deterministic `ScriptedLLM` / `EchoCaptureLLM` and local `SQLiteStore`.
- Live Uvicorn probe (`127.0.0.1:8099`): `GET /` -> `200`, `GET /healthz` -> `200`, `POST /api/access/verify` -> `200`.
- **Not Yet Executed (Requires Owner Credentials / Cloud Project):**
  - Live Groq screening (`notebooks/IP_T01_12_Groq_Screening.ipynb` — requires owner's `GROQ_API_KEY` + ZDR enabled in Groq Console)
  - Live `A04`–`A23` and `DT-01`–`DT-14` against real Groq LLM responses and Firestore (`asia-southeast1`)
  - Cloud Run external HTTPS deployment (`gcloud` CLI not installed locally) and Private GitHub push (`gh` CLI / remote URL not configured)
  - `M1-17`–`M1-22`: Project report, 15-min presentation, genuine backup video, rehearsal, owner Go/No-Go

---

## 3. Budget Ledger

- Total Approved Pilot Ceiling: `1,000.00` THB (Development `250.00` THB incl. screening `<=50.00` THB)
- Actual API / Cloud Spend to Date: **`0.00` THB** (Pending: **`0.00` THB**)

## M1-05 follow-up — 2026-12-16

GitHub showed chompopetcharat/Farmer-Virtual as Public, main with README and one commit. Existing Codespace active. Private repository criterion BLOCKED. No upload or push. Added local Python 3.13 dev container configuration and disabled Git line-ending conversion for frozen case files. Remote build untested. Local SQLite pytest rerun passed 13 tests with one warning in 3.44 s. No live provider or deployment validation.

## M1-05 repository synchronization evidence

Owner authorized visibility change, upload, Codespace synchronization and testing. GitHub Settings verified private. Pushed 29 selected files in commit a1d2a9050a42487d7c5fee50362d4e70d221101e, preserving README from 700e326. Commit author Codex <codex@localhost> used for this commit only because local identity was unset. Local and remote main matched. Selected-file pattern scan found no matching credential patterns; .env.example secret fields empty. Windows pytest 13 passed, one warning, 2.26 s. Codespace fast-forwarded to a1d2a90; Python 3.13.8 venv installed dependencies. First remote pytest displayed 100%, but summary not captured, so detailed remote result remains unverified. Codespace auto-stopped during follow-up, restart requested. Live Groq and remote HTTP checks remain pending. No public app deployment.

### Codespace verification completed

Existing Codespace restarted successfully. Python venv pytest returned 13 passed, 1 warning in 3.11 s. Uvicorn started on loopback port 8080. GET /healthz returned status ok and release CASE-RB-01-DEMO-v1.0; GET / returned HTTP 200. Git status main...origin/main without changes. Effective settings reported GROQ_KEY_PRESENT False. Live model tests blocked on credential setup. Browser showed Open in Browser and Make Public, confirming port remains private. Server left running for development.

## Provider and runtime change — 2026-12-16

Owner requested Colab plus Gemini API. Added `notebooks/IP_T01_12_Gemini_Screening.ipynb` for synthetic IP-T01–12 screening using `google-genai`, `GEMINI_API_KEY` from Colab Secrets, JSON responses, and no case or real transcript data. This changes the screening provider and notebook path only. The FastAPI server still uses its configured Groq client until a separate provider change is approved and implemented. Gemini live results remain NOT TESTED until the owner adds the secret and runs the notebook.

## Colab v2 Playground & Demo Day Handover Guide — 2026-12-17

Owner selected `CASE_RB_01_Agent_Colab_Playground_v2.ipynb` (Gemini `google-genai` SDK: `gemini-3.1-flash-lite` Interpreter/Evaluator, `gemini-2.5-flash` Farmer, `STRICT_FACT_TEXT=True`). Saved local script copy at `notebooks/CASE_RB_01_Agent_Colab_Playground_v2.py` (with `if __name__ == '__main__': run_offline_tests()` guard so no live API call runs on import) and created beginner-friendly handover guide `DEMO_DAY_HANDOVER_GUIDE.md` covering Colab, Private GitHub Repo, and optional Cloud Run channels. Live Gemini API interactive verification remains pending owner key/execution on Colab.
