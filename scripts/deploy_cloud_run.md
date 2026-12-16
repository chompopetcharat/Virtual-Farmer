# Cloud Run Deployment & Operations Guide (`asia-southeast1` Singapore)

## 1. Prerequisites (Owner Cloud Console / gcloud CLI)
1. Google Cloud Project with Cloud Billing enabled (`IP-26` resolved).
2. Enable APIs:
   - `run.googleapis.com`
   - `firestore.googleapis.com`
   - `secretmanager.googleapis.com`
   - `cloudbuild.googleapis.com`
3. Create Firestore Native database in **`asia-southeast1`** (Singapore).
4. In Groq Console (`Data Controls`), enable **Zero Data Retention (ZDR)**.

## 2. Generate Hashes (Never Store Raw Codes in Env/Repo)
```powershell
.\.venv\Scripts\python.exe -c "from app.security import sha256_hex; print('SHARED:', sha256_hex('YOUR_SHARED_CODE')); print('COMM:', sha256_hex('YOUR_COMMITTEE_CODE')); print('TESTERS:', ','.join(sha256_hex(f'T0{i}') for i in range(1,6)))"
```

## 3. Store `GROQ_API_KEY` in Secret Manager
```bash
printf '%s' "$GROQ_API_KEY" | gcloud secrets create groq-api-key --data-file=-
```

## 4. Deploy Single App to Cloud Run (`asia-southeast1`)
```bash
gcloud run deploy virtual-farmer-demo \
  --source . \
  --region asia-southeast1 \
  --platform managed \
  --allow-unauthenticated \
  --min-instances 0 \
  --max-instances 3 \
  --set-secrets "GROQ_API_KEY=groq-api-key:latest" \
  --set-env-vars "APP_ENV=demo,STORAGE_BACKEND=firestore,DEMO_WINDOW_START_ISO=2026-12-19T09:00:00+07:00,DEMO_WINDOW_END_ISO=2026-12-19T16:00:00+07:00,MAX_CONCURRENT_SESSIONS=5,SHARED_ACCESS_CODE_HASH=<HASH>,COMMITTEE_ACCESS_CODE_HASH=<HASH>,ALLOWED_TESTER_ID_HASHES=<HASHES>"
```

## 5. Post-Demo Closure & Group D Deletion (`19 Dec 2026 16:00`)
1. Suspend new sessions immediately:
   `POST /api/internal/suspend` with `{"suspended": true, "reason": "DEMO_CLOSED"}` and `X-Committee-Code`.
2. Export encrypted Group A-C & D backup + verify checksum:
   `python scripts/backup_and_retention.py backup --dir ./backups --key "<FERNET_KEY>"`
   `python scripts/backup_and_retention.py verify-restore --dir ./backups --key "<FERNET_KEY>"`
3. When retention trigger executes (`delete-d`), wipe Group D and keep aggregate report only (zero session IDs).
