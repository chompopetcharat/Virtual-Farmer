# Farmer-Virtual (CASE-RB-01)

ระบบจำลองเกษตรกรเสมือน (Virtual Farmer) สำหรับฝึกทักษะการซักประวัติและสอบสวนโรคทางสัตวแพทย์ (กรณีศึกษาโรคพิษสุนัขบ้าในโค: `CASE-RB-01 v1.0`) พัฒนาด้วย Python และ Google Gemini API (`google-genai`)

## ความสามารถหลัก

- **จำลองบทบาทเกษตรกร (Virtual Farmer)**: โต้ตอบกับผู้ซักประวัติตามกรอบข้อมูลกรณีศึกษา (`CASE_FACTS` และ `UNKNOWN_FACTS`) พร้อมระบบควบคุมการเปิดเผยข้อมูล (Disclosure Controller)
- **แยกโมเดลตามบทบาท (3-Role Architecture)**:
  - `INTERPRETER_MODEL` (ค่าเริ่มต้น `gemini-3.1-flash-lite`): ตีความเจตนาและจับคู่หัวข้อคำถาม
  - `FARMER_MODEL` (ค่าเริ่มต้น `gemini-2.5-flash`): เรียบเรียงคำตอบในบทบาทเกษตรกรและตรวจสอบความถูกต้อง
  - `EVALUATOR_MODEL` (ค่าเริ่มต้น `gemini-3.1-flash-lite`): ประเมินผลตามเกณฑ์ OSCE 14 ข้อ
- **ระบบความปลอดภัยและคัดกรอง**: ตรวจจับข้อมูลส่วนบุคคล (PII) และป้องกันคำถามนอกขอบเขต (`out_of_scope`)
- **ประเมินผลและส่งออกข้อมูล**: ให้คะแนน 4 ด้าน (เต็ม 15 คะแนน ผ่านเกณฑ์ ≥ 9.0) พร้อมแนบหลักฐานคำถาม (`evidence_quotes`) และบันทึกผลเป็นไฟล์ JSON

## การติดตั้งและเตรียมความพร้อม

1. ติดตั้งไลบรารีที่จำเป็น:
   ```bash
   pip install google-genai
   ```

2. ตั้งค่า API Key ของ Gemini:
   - บนเครื่องทั่วไป: ตั้งค่า environment variable ชื่อ `GEMINI_API_KEY`
   - บน Google Colab: เพิ่ม `GEMINI_API_KEY` ใน **Secrets** (หรือกรอกผ่าน prompt เมื่อเรียก `connect()`)

## วิธีใช้งาน

### 1. รันชุดทดสอบออฟไลน์ (Offline Regression Checks)
รันสคริปต์โดยตรงเพื่อตรวจสอบการทำงานพื้นฐานของ Pipeline และ Evaluator โดยไม่เรียก API จริง:
```bash
python notebooks/CASE_RB_01_Agent_Colab_Playground_v2.py
```

### 2. เริ่มการสนทนาแบบโต้ตอบ (Interactive Chat)
เปิดใช้งานคำสั่งท้ายไฟล์ (uncomment) หรือเรียกใช้งานใน Python / Colab:
```python
connect()           # เชื่อมต่อ Gemini API
interactive_chat()  # เริ่มซักประวัติ (พิมพ์ 'reset' เพื่อเริ่มใหม่ หรือ 'จบ' เพื่อประเมินผล)
export_session()    # บันทึกประวัติการสนทนาและผลประเมินเป็นไฟล์ JSON
```

## โครงสร้างไฟล์ที่เกี่ยวข้อง

- `notebooks/CASE_RB_01_Agent_Colab_Playground_v2.py`: สคริปต์หลักของระบบ Agent และ Evaluator
- `project_summary_report.md`: รายงานสรุปโครงงาน ปัญหา ผู้ใช้เป้าหมาย และข้อจำกัดของต้นแบบ
