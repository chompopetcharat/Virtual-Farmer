# คู่มือ Deploy เว็บแอปขึ้น Google Cloud Run (`asia-southeast1` สิงคโปร์)

> **สถานะซอร์สโค้ดปัจจุบัน (Gemini-only):**  
> - คู่มือนี้สอดคล้องกับ **Colab v2** (`CASE_RB_01_Agent_Colab_Playground_v2.ipynb`) และเว็บแอป FastAPI ใน [app/llm_client.py](file:///z:/MAI_project/ChatGPT/app/llm_client.py), [app/config.py](file:///z:/MAI_project/ChatGPT/app/config.py), [app/main.py](file:///z:/MAI_project/ChatGPT/app/main.py) ที่เชื่อมต่อ **Gemini API (`GEMINI_API_KEY`)** ผ่าน REST (`httpx`) โดยแยกโมเดลตามหน้าที่ (`gemini-3.1-flash-lite` สำหรับ Interpreter และ Evaluator, `gemini-2.5-flash` สำหรับ Farmer)
> - ยกเลิกการพึ่งพาผู้ให้บริการอื่นทั้งหมดแล้ว และไม่ต้องติดตั้งแพ็กเกจเพิ่มนอกเหนือจาก [requirements.txt](file:///z:/MAI_project/ChatGPT/requirements.txt)

---

## 0. เตรียมโค้ดบนเครื่องและอัปโหลดขึ้น GitHub (ทำก่อนเปิด Cloud Shell)

> **สำคัญ:** หากคุณแก้โค้ดในเครื่อง (เช่น ปรับโมเดลใน `app/`) แต่ยังไม่ได้ `git commit` และ `git push` ขึ้น GitHub เมื่อไป `git clone` / `git pull` บน Cloud Shell จะได้ **โค้ดเวอร์ชันเก่า**

1. เปิด **PowerShell** ในโฟลเดอร์ `Z:\MAI_project\ChatGPT` แล้วเช็คสถานะ Git:
   ```powershell
   git branch
   git status -s
   ```
   - ปกติ `git branch` ต้องขึ้น `* main`
   - **กรณีขึ้น `(no branch, rebasing main)`** (มี rebase ค้างอยู่ — *ห้ามใช้ `git rebase --abort`*): ให้รัน 3 คำสั่งนี้ตามลำดับ:
     ```powershell
     git stash push --keep-index -m "wip-deploy"
     git rebase --continue
     git stash pop
     ```
2. เลือกเฉพาะไฟล์โค้ดแอปและเอกสารที่จำเป็น (หลีกเลี่ยง `git add .` เพื่อไม่ให้เผลออัปโหลดไฟล์ `.zip` หรือโฟลเดอร์เก่า; ส่วน `.env` และ `data/app.db` ถูกกันไว้แล้วใน `.gitignore` แล้ว):
   ```powershell
   git add app/ tests/ .env.example run_local_gemini.py scripts/deploy_cloud_run.md notebooks/CASE_RB_01_Agent_Colab_Playground_v2.py DEMO_DAY_HANDOVER_GUIDE.md EXECUTION_LOG.md Dockerfile requirements.txt CASE-RB-01_v1.0/
   git commit -m "Prepare Cloud Run deployment (Gemini v2)"
   git push origin main
   ```

---

## 1. สิ่งที่ต้องเตรียมใน Google Cloud Console (ทำผ่านเว็บเบราว์เซอร์แบบละเอียดทีละคลิก)

> **คำแนะนำ:** เปิดเบราว์เซอร์ Chrome หรือ Edge แล้วล็อกอินด้วยบัญชี Google ที่ต้องการใช้ดูแลระบบตลอดงาน Demo Day

### 1.1 เข้าสู่ระบบและสร้าง Google Cloud Project
1. เปิดเว็บ https://console.cloud.google.com/ (หากเข้าครั้งแรก ให้กดยอมรับเงื่อนไข Terms of Service ของ Google Cloud)
2. มองที่แถบด้านบนสุดข้างโลโก้ Google Cloud คลิก **ปุ่มเลือกโปรเจกต์ (Project Dropdown)**
3. ในหน้าต่างที่เด้งขึ้นมา คลิกปุ่ม **New Project** (มุมขวาบนของหน้าต่างย่อย)
4. กรอกช่อง **Project name** เช่น `virtual-farmer-demo`
5. สังเกตข้อความเล็กๆ ใต้ช่อง Project name ที่เขียนว่า **Project ID** (เช่น `virtual-farmer-demo-481512`) — **ให้จดค่า Project ID นี้ไว้** เพราะคำสั่งในข้อ 2 ใช้ **Project ID** ไม่ใช่ Project Name
6. ช่อง Organization / Location ปล่อยเป็นค่าเริ่มต้น (`No organization`) แล้วกดปุ่ม **Create**
7. รอ ~10–15 วินาทีจนแจ้งเตือนมุมขวาบนสร้างเสร็จ จากนั้นคลิก **Select Project** (หรือคลิก Project Dropdown ด้านบนแล้วเลือกชื่อโปรเจกต์ที่เพิ่งสร้าง)

### 1.2 ผูก Cloud Billing Account และตั้ง Budget Alert กันงบเกิน
*(ต้องผูก Billing เพื่อให้ใช้ Cloud Run / Cloud Build / Secret Manager ได้ โดยงาน Demo ใช้ไม่เกินโควตา Always Free หรือเสียเพียงไม่กี่บาทหากเกิน)*
1. กดเมนู 3 ขีด (**`☰`**) มุมซ้ายบน → คลิก **Billing**
2. กรณีโปรเจกต์ยังไม่ผูก Billing ระบบจะถาม **This project has no billing account** ให้เลือก:
   - หากมีบัญชี Billing อยู่แล้ว: กด **Link a billing account** → เลือกบัญชี → กด **Set account**
   - หากยังไม่เคยสร้าง Billing Account เลย: กด **Manage billing accounts** → **Add billing account** → กรอกชื่อประเทศ (Thailand), ประเภทบัญชี (Individual), ข้อมูลบัตรเครดิต/เดบิต และที่อยู่ → กด **Start free** / **Submit** แล้วกลับมากดผูกเข้ากับโปรเจกต์ `virtual-farmer-demo`
3. **ตั้ง Budget Alert กันงบเกิน (แนะนำอย่างยิ่ง):**
   - ในหน้า **Billing** เมนูซ้ายคลิก **Budgets & alerts** → กด **+ Create budget**
   - ตั้งชื่อ เช่น `demo-budget-100thb` → เลือกโปรเจกต์ `virtual-farmer-demo` → กด **Next**
   - ช่อง **Target amount** เลือก `Specified amount` → ใส่ `100` (THB) หรือ `3` (USD) → กด **Next**
   - ช่อง Actions ตั้งแจ้งเตือนอีเมลที่ `50%`, `90%`, `100%` → กด **Finish**

### 1.3 สร้างฐานข้อมูล Firestore (โหมด Native mode) ที่ `asia-southeast1` (Singapore)
1. คลิกช่องค้นหาด้านบนสุดของหน้า Console แล้วพิมพ์ **`Firestore`** → คลิกเลือกบริการ **Firestore**
2. กดปุ่ม **Create a Firestore database** (หากมีหน้าแนะนำ ให้กด **Select Native mode** ก่อน)
3. เลือก Edition เป็น **Standard edition** (มี Always Free tier: อ่าน 50,000 / เขียน 20,000 / ลบ 20,000 ครั้งต่อวัน และพื้นที่ 1 GiB)
4. ตรวจสอบให้แน่ใจว่าเป็นโหมด **Native mode** *(ห้ามเลือก Datastore mode เพราะโค้ดของระบบใช้ Native mode)*
5. ช่อง **Database ID** ปล่อยเป็น **`(default)`**
6. ช่อง **Location type** เลือก **Region** → ช่อง **Region** เลือก **`asia-southeast1 (Singapore)`** *(สำคัญ: เมื่อสร้างแล้วจะเปลี่ยน Region ของ `(default)` ไม่ได้ ต้องเลือกให้ถูกตั้งแต่ครั้งแรก)*
7. ในหัวข้อ **Security Rules** (กฎการเข้าถึง): เลือก **Production mode** (ปิดไม่ให้บุคคลภายนอกอ่านเขียนตรงจากหน้าเว็บ เพราะระบบนี้ให้เฉพาะ Backend Server บน Cloud Run คุยกับ Firestore ผ่าน Service Account เท่านั้น)
8. กดปุ่ม **Create Database** แล้วรอ ~1–2 นาทีจนหน้าจอแสดงฐานข้อมูลว่างพร้อมใช้งาน

### 1.4 สร้าง `GEMINI_API_KEY` และตรวจสอบเงื่อนไขข้อมูลของบัญชี
1. เปิดแท็บใหม่ไปที่ **Google AI Studio**: https://aistudio.google.com/apikey
2. ล็อกอินด้วยบัญชี Google → กดปุ่ม **Create API key**
3. เลือกโปรเจกต์ Google Cloud ที่สร้างไว้ในข้อ 1.1 (เช่น `virtual-farmer-demo`) → กด **Create API key in existing project**
4. กด **Copy** คีย์ที่สร้างได้เก็บไว้ชั่วคราวในที่ปลอดภัย *(ห้ามวางคีย์ลงในโค้ด, GitHub, แชตสาธารณะ หรือไฟล์ `.env.example`)*
5. **ตรวจระดับบัญชีและนโยบายข้อมูล (Governance):**
   - ดูที่หน้า API Keys ว่าโปรเจกต์อยู่ในระดับ **Free tier** หรือ **Pay-as-you-go (Paid)** (หากผูก Billing ใน Google Cloud แล้ว สามารถอัปเกรดเป็น Paid tier เพื่อเลี่ยง rate limit ระหว่างกรรมการหลายคนทดสอบพร้อมกันได้)
   - ตรวจสอบเงื่อนไขการใช้ข้อมูลของ Gemini API ในบัญชีนั้น (เพราะโค้ดไม่สามารถเปิด Zero Data Retention แทนบัญชีได้)

### 1.5 เปิดใช้งาน Google Cloud Shell และตรวจว่าอยู่ถูก Project
1. กลับไปที่แท็บ **Google Cloud Console** (https://console.cloud.google.com/)
2. มองที่มุมขวาบนสุดของหน้าจอ คลิกไอคอนสี่เหลี่ยมที่มีเครื่องหมาย **`>_`** (**Activate Cloud Shell**)
3. รอ ~15–30 วินาที จะมีหน้าต่าง Terminal สีดำเปิดขึ้นมาที่ครึ่งล่างของหน้าจอ (หากขึ้นหน้าต่าง **Authorize Cloud Shell** ให้กดปุ่ม **Authorize**)
4. สังเกตบรรทัดพร้อมรับคำสั่ง (Prompt) ด้านล่างต้องแสดง Project ID ที่สร้างไว้ในวงเล็บ เช่น:
   `username@cloudshell:~ (virtual-farmer-demo-xxxxxx)$`
   *(หากยังไม่มีชื่อ Project ID ในวงเล็บ ให้พิมพ์ `gcloud config set project "YOUR_GCP_PROJECT_ID"` ก่อนทำขั้นที่ 2)*

---

## 2. เปิดใช้ API และกำหนดสิทธิ์ IAM (รันใน Google Cloud Shell)

ตั้งค่า Project ID แล้วเปิด API ที่จำเป็น:
```bash
export PROJECT_ID="YOUR_GCP_PROJECT_ID"
gcloud config set project "$PROJECT_ID"

gcloud services enable \
  run.googleapis.com \
  firestore.googleapis.com \
  secretmanager.googleapis.com \
  cloudbuild.googleapis.com
```

ให้สิทธิ์ Service Account เริ่มต้นของ Cloud Run อ่าน Secret และอ่าน/เขียน Firestore (ป้องกัน error `Permission Denied` ตอนสตาร์ต):
```bash
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')
SA_EMAIL="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"

gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/secretmanager.secretAccessor"

gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/datastore.user"
```

---

## 3. สร้าง Hash ของรหัสเข้าใช้งาน (ห้ามเก็บรหัสจริงใน Repo/Env)

รันใน PowerShell บนเครื่อง (`Z:\MAI_project\ChatGPT`) หรือใน Python เพื่อสร้างค่า SHA-256 สำหรับ:
- `SHARED_ACCESS_CODE_HASH` (รหัสร่วมเข้าทดลอง)
- `COMMITTEE_ACCESS_CODE_HASH` (รหัสกรรมการ/ผู้ดูแลระบบ)
- `ALLOWED_TESTER_ID_HASHES` (รายชื่อ Tester ID เช่น `T01`–`T05`)

```powershell
.\.venv\Scripts\python.exe -c "from app.security import sha256_hex; print('SHARED:', sha256_hex('YOUR_SHARED_CODE')); print('COMM:', sha256_hex('YOUR_COMMITTEE_CODE')); print('TESTERS:', ','.join(sha256_hex(f'T0{i}') for i in range(1,6)))"
```

---

## 4. เก็บ `GEMINI_API_KEY` ใน Secret Manager (รันใน Google Cloud Shell)

```bash
read -s -p "Paste GEMINI_API_KEY: " GEMINI_API_KEY; echo
printf '%s' "$GEMINI_API_KEY" | gcloud secrets create gemini-api-key --data-file=-
```
*(หากมี Secret นี้อยู่แล้วและต้องการอัปเดตค่าใหม่ ให้ใช้ `gcloud secrets versions add gemini-api-key --data-file=-`)*

---

## 5. Deploy เว็บแอปขึ้น Cloud Run (`asia-southeast1`)

อัปโหลดโค้ดจาก Private GitHub Repo (หรือดึงจาก `git clone` / `git pull`) เข้าไปใน Cloud Shell แล้วรัน:

```bash
git pull origin main
git log -n 1 --oneline   # ตรวจว่าได้ commit ล่าสุดตรงกับในเครื่อง

RELEASE_ID="CASE-RB-01-$(git rev-parse --short HEAD)"
gcloud run deploy virtual-farmer-demo \
  --source . \
  --region asia-southeast1 \
  --platform managed \
  --allow-unauthenticated \
  --min-instances 0 \
  --max-instances 3 \
  --set-secrets "GEMINI_API_KEY=gemini-api-key:latest" \
  --set-env-vars "APP_ENV=demo,STORAGE_BACKEND=firestore,RELEASE_ID=${RELEASE_ID},INTERPRETER_MODEL=gemini-3.1-flash-lite,FARMER_MODEL=gemini-2.5-flash,EVALUATOR_MODEL=gemini-3.1-flash-lite,DEMO_WINDOW_START_ISO=2026-12-19T09:00:00+07:00,DEMO_WINDOW_END_ISO=2026-12-19T16:00:00+07:00,MAX_CONCURRENT_SESSIONS=5,SHARED_ACCESS_CODE_HASH=<HASH>,COMMITTEE_ACCESS_CODE_HASH=<HASH>,ALLOWED_TESTER_ID_HASHES=<HASHES>"
```

### 5.1 วิธีตรวจเช็คหลัง Deploy ว่าเว็บใช้โค้ดและโมเดลล่าสุดจริง
หลัง Deploy เสร็จ Cloud Run จะให้ URL เช่น `https://virtual-farmer-demo-xxxx.a.run.app` ให้เช็ค 3 จุดนี้ก่อนส่งให้กรรมการ:

1. **เช็คเวอร์ชัน (`/healthz`):** เปิด `https://<URL-ของคุณ>/healthz` ในเบราว์เซอร์
   - ต้องขึ้น `"status": "ok"` และ `"release_id"` ตรงกับ `CASE-RB-01-<เลข commit>` ที่เพิ่ง deploy
2. **เช็คโมเดลที่รันจริง (`/api/internal/status`):** รันใน Cloud Shell:
   ```bash
   curl -s -H "X-Committee-Code: <รหัสกรรมการ>" https://<URL-ของคุณ>/api/internal/status
   ```
   - ตรวจสอบส่วน `"models"` ต้องเป็น `interpreter: "gemini-3.1-flash-lite"`, `farmer: "gemini-2.5-flash"`, `evaluator: "gemini-3.1-flash-lite"` และ `"strict_fact_text": true`
3. **เช็คหน้าเว็บในเบราว์เซอร์:** เปิด URL หลักด้วย Chrome/Edge แล้วกด **`Ctrl + Shift + R`** (Hard Refresh) เพื่อล้าง cache เก่าของเบราว์เซอร์
   - *(หากต้องการเช็ค Revision ที่รับ Traffic 100% บน Cloud Run ให้รัน `gcloud run services describe virtual-farmer-demo --region asia-southeast1 --format="yaml(status.traffic, status.latestReadyRevisionName)"`)*

---

## 6. การปิดระบบหลัง Demo Day (`19 ธ.ค. 2026 เวลา 16:00 น.`) และลบข้อมูลกลุ่ม D

1. **ระงับการเปิดรอบใหม่ทันทีหลัง 16:00 น.:**
   ส่งคำขอ `POST /api/internal/suspend` พร้อม Header `X-Committee-Code: <รหัสกรรมการ>` และ Body:
   ```json
   {"suspended": true, "reason": "DEMO_CLOSED"}
   ```
2. **สำรองข้อมูลเข้ารหัสแยกกลุ่ม A–C กับ D และตรวจ Checksum:**
   ```bash
   python scripts/backup_and_retention.py backup --dir ./backups --key "<FERNET_KEY>"
   python scripts/backup_and_retention.py verify-restore --dir ./backups --key "<FERNET_KEY>"
   ```
3. **ลบข้อมูลกลุ่ม D เมื่อครบกำหนดลบตามกฎ:**
   ```bash
   python scripts/backup_and_retention.py delete-d
   ```
   *(รายงานหลังลบจะเหลือเฉพาะยอดรวมที่ไม่อ้างกลับถึงรหัสรอบหรือผู้ทดลอง)*

---

## 7. วิธีเปิดดูบทสนทนาที่เก็บไว้ (Firestore บน Cloud Run)

1. เข้า [Google Cloud Console](https://console.cloud.google.com/) → เลือกโปรเจกต์ `virtual-farmer-demo`
2. ค้นหาและเปิดบริการ **Firestore** → เลือก Database **`(default)`**
3. เปิดดู collection **`d_sessions`** → คลิกที่ `session_id` ที่ต้องการ
4. กดเข้าไปดู subcollection ด้านใน:
   - **`turns`**: เก็บข้อความที่ผู้ซักประวัติถาม (`user_text`) และคำตอบเกษตรกร (`farmer_text`) เรียงตาม `turn_index`
   - **`invocations`**: เก็บประวัติการเรียกโมเดล AI และจำนวน token

*(หมายเหตุ: หากทดสอบบนเครื่องด้วย `STORAGE_BACKEND=sqlite` ข้อมูลจะอยู่ในไฟล์ `data/app.db` ตาราง `sessions` และ `turns`)*
