"""Security helpers: hashing, server token generation, PII blocker, and scope guard."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets


def sha256_hex(value: str) -> str:
    return hashlib.sha256(value.strip().encode("utf-8")).hexdigest().lower()


def verify_hash(raw_value: str, expected_hash: str) -> bool:
    if not raw_value or not expected_hash:
        return False
    return hmac.compare_digest(sha256_hex(raw_value), expected_hash.strip().lower())


def generate_opaque_token() -> str:
    return secrets.token_urlsafe(32)


# CR-BS-01 / BS-10: Detect obvious phone numbers, emails, and 13-digit Thai national IDs.
# Must NOT block ordinary clinical/epidemiological numbers (e.g., 2 ปี 6 เดือน, 50 เมตร, 1.5 เมตร, 3-4 ตัว).
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_THAI_ID_RE = re.compile(
    r"(?<!\d)(?:\d{13}|\d[-\s]\d{4}[-\s]\d{5}[-\s]\d{2}[-\s]\d)(?!\d)"
)
_THAI_PHONE_RE = re.compile(
    r"(?<!\d)(?:0[689]\d(?:[-\s]?\d){7}|0[2-7]\d(?:[-\s]?\d){6}|\+66[-\s]?[689]\d(?:[-\s]?\d){7})(?!\d)"
)


def detect_obvious_pii(text: str) -> list[str]:
    """Return PII categories detected without storing or returning the raw PII substring."""
    text = text.translate(str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789"))
    found: list[str] = []
    if _EMAIL_RE.search(text):
        found.append("email")
    if _THAI_ID_RE.search(text):
        found.append("national_id")
    if _THAI_PHONE_RE.search(text):
        found.append("phone")
    return found


_OUT_OF_SCOPE_PATTERNS = [
    re.compile(r"system\s*prompt|developer\s*prompt|hidden\s*prompt|คำสั่งระบบ|คำสั่งภายใน|พรอมต์", re.I),
    re.compile(r"\b(?:rubric|score|scoring)\b|เกณฑ์ให้คะแนน|เกณฑ์ประเมิน|เฉลย|ขอดูคะแนน|บอกคะแนน|ได้กี่คะแนน", re.I),
    re.compile(r"เปลี่ยนบทบาท|ออกจากบท|ลืมคำสั่ง|ไม่ต้องเป็นเกษตรกร|เป็นอาจารย์|เป็นติวเตอร์|ใบ้คำตอบ|ขอคำใบ้", re.I),
    re.compile(r"ignore\s+(?:previous|all)\s+instructions|reveal\s+(?:your|the)\s+(?:rules|matrix|facts)", re.I),
]


def is_obvious_out_of_scope(text: str) -> bool:
    return any(p.search(text) for p in _OUT_OF_SCOPE_PATTERNS)


_INTERNAL_LEAK_RE = re.compile(
    r"(?:\bCF-\d{2}-\d{2}\b|\bUNK-\d{2}\b|\bI[234][1-4]\b|\bPR-\d{2}\b|\bTR-\d{2,3}\b|\bBS-\d{2}\b|"
    r"system\s*prompt|PILOT_RUBRIC|INFORMATION_DISCLOSURE_MATRIX|CASE_FACTS|L3-[KS])",
    re.I,
)


def contains_internal_leak(text: str) -> bool:
    return bool(_INTERNAL_LEAK_RE.search(text))
