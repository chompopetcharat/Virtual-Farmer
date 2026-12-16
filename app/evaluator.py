"""Separated post-interview 14-item Rubric Evaluator & validator."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from app.content import DOMAIN_MAX_SCORES, L0_BRIEF, RUBRIC_ITEMS
from app.llm_client import LLMClient
from app.security import contains_internal_leak


@dataclass
class EvaluationOutput:
    status: str  # "Completed" | "PendingReview"
    items: list[dict[str, Any]]
    domain_scores: dict[str, float]
    total_score: float
    passed: bool | None
    feedback_th: str | None
    attempts_used: int
    cost_thb: float
    failure_reason: str | None = None


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _build_evaluator_prompt() -> str:
    rubric_spec = [
        {
            "item_id": r.item_id,
            "domain": r.domain_id,
            "title": r.title,
            "allowed_scores": list(r.allowed_scores),
            "full": r.full_criteria,
            "partial": r.partial_criteria,
        }
        for r in RUBRIC_ITEMS
    ]
    return (
        "You are an independent Veterinary OSCE Assessor for History Taking (CASE-RB-01).\n"
        "Score all 14 rubric items strictly based on the INTERVIEWER's actual questions/statements in the transcript.\n\n"
        f"Public L0 Brief already known to the interviewer (DO NOT award credit for merely repeating L0 district/species):\n{L0_BRIEF['prompt']}\n\n"
        f"14-Item Rubric:\n{json.dumps(rubric_spec, ensure_ascii=False, indent=2)}\n\n"
        "Mandatory Assessment Rules:\n"
        "1. NEVER award credit for facts volunteered by the Farmer unless the Interviewer explicitly asked or meaningfully confirmed them.\n"
        "2. Credit clear questions even when the Farmer answered 'ไม่ทราบ' / 'ไม่เห็น' / 'ไม่แน่ใจ'.\n"
        "3. Item 1.2 evaluates communication across the whole transcript (still cite an exact Interviewer quote as evidence if >0).\n"
        "4. Item 2.3: repeating 'อำเภอท่ามะกา' from L0 alone gets 0.\n"
        "5. Item 3.1 and 4.1 (PR-27.1): asking EITHER option clearly earns full 1.0; vague/related earns 0.5; not asked earns 0.\n"
        "6. Item 3.3: asking about cattle vaccine alone does NOT replace asking about pets/dogs around the outbreak site.\n"
        "7. Item 3.4: 3 groups (prevention/fence, shelter, stray dogs/rats); >=2 distinct groups earns 1.0, 1 group earns 0.5.\n"
        "8. Item 4.3 (PR-53): burial pathway — asking both method AND location earns 1.0; one of them earns 0.5; broad question without specifying method/location earns 0.\n"
        "9. For EVERY item with score > 0, `evidence_quotes` MUST contain 1 or more EXACT verbatim substrings copied from `Interviewer:` lines in the transcript.\n"
        "10. `feedback_th`: concise 2-3 Thai sentences summarizing strengths and general domains to improve based on actual behavior. "
        "NEVER list item numbers (1.1, 2.3, etc.), NEVER give away specific unasked questions/answers, and NEVER assume student lack of knowledge.\n"
        "11. If any item genuinely cannot be decided due to corrupted/missing transcript, set `undecidable: true` for that item.\n\n"
        "Return strict JSON:\n"
        '{"items": [{"item_id": "1.1", "score": 0.0, "evidence_quotes": ["..."], "reason_th": "...", "undecidable": false}, ...], '
        '"feedback_th": "..."}'
    )


def _format_transcript_for_evaluator(turns: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for t in turns:
        lines.append(f"[Turn {t['turn_index']}] Interviewer: {t['user_text']}")
        if t.get("farmer_text"):
            lines.append(f"[Turn {t['turn_index']}] Farmer: {t['farmer_text']}")
    return "\n".join(lines)


def _validate_evaluation_payload(
    payload: dict[str, Any],
    interviewer_messages: list[str],
) -> tuple[bool, str | None, list[dict[str, Any]], dict[str, float], float, str | None]:
    raw_items = payload.get("items")
    feedback_th = str(payload.get("feedback_th") or "").strip()
    if not isinstance(raw_items, list):
        return False, "ITEMS_NOT_LIST", [], {}, 0.0, None

    by_id: dict[str, dict[str, Any]] = {}
    for entry in raw_items:
        if isinstance(entry, dict) and "item_id" in entry:
            by_id[str(entry["item_id"])] = entry

    if len(by_id) != len(RUBRIC_ITEMS):
        return False, "INCOMPLETE_14_ITEMS", [], {}, 0.0, None

    norm_interviewer = [_normalize_ws(m) for m in interviewer_messages]
    validated_items: list[dict[str, Any]] = []
    domain_totals: dict[str, float] = {d: 0.0 for d in DOMAIN_MAX_SCORES}

    for spec in RUBRIC_ITEMS:
        entry = by_id.get(spec.item_id)
        if not entry:
            return False, f"MISSING_{spec.item_id}", [], {}, 0.0, None
        if entry.get("undecidable"):
            return False, f"UNDECIDABLE_{spec.item_id}", [], {}, 0.0, None
        try:
            score = float(entry.get("score"))
        except (TypeError, ValueError):
            return False, f"BAD_SCORE_{spec.item_id}", [], {}, 0.0, None
        if score not in spec.allowed_scores:
            return False, f"DISALLOWED_SCORE_{spec.item_id}", [], {}, 0.0, None

        quotes = [str(q).strip() for q in (entry.get("evidence_quotes") or []) if str(q).strip()]
        if score > 0:
            if not quotes:
                return False, f"MISSING_EVIDENCE_{spec.item_id}", [], {}, 0.0, None
            for q in quotes:
                nq = _normalize_ws(q)
                if not any(nq in msg for msg in norm_interviewer):
                    return False, f"FABRICATED_EVIDENCE_{spec.item_id}", [], {}, 0.0, None

        reason_th = str(entry.get("reason_th") or "").strip()
        validated_items.append(
            {
                "item_id": spec.item_id,
                "domain_id": spec.domain_id,
                "title": spec.title,
                "max_score": spec.max_score,
                "score": score,
                "evidence_quotes": quotes,
                "reason_th": reason_th,
            }
        )
        domain_totals[spec.domain_id] = round(domain_totals[spec.domain_id] + score, 2)

    if not feedback_th:
        return False, "EMPTY_FEEDBACK", [], {}, 0.0, None
    # PR-36/37: Feedback must not leak rubric item numbers or internal IDs
    if re.search(r"\b[1-4]\.[1-4]\b", feedback_th) or contains_internal_leak(feedback_th):
        return False, "FEEDBACK_LEAKS_ITEM_NUMBER", [], {}, 0.0, None

    total = round(sum(item["score"] for item in validated_items), 2)
    return True, None, validated_items, domain_totals, total, feedback_th


async def evaluate_session_transcript(
    *,
    llm: LLMClient,
    evaluator_model: str,
    turns: list[dict[str, Any]],
    eval_timeout_seconds: float = 30.0,
) -> EvaluationOutput:
    """Evaluate transcript once with at most 1 permitted retry (2 attempts max)."""
    interviewer_messages = [t["user_text"] for t in turns if (t.get("user_text") or "").strip()]

    # AF-18: Confirmed empty transcript -> deterministic 0/15, no fabricated evidence
    if not interviewer_messages:
        zero_items = [
            {
                "item_id": spec.item_id,
                "domain_id": spec.domain_id,
                "title": spec.title,
                "max_score": spec.max_score,
                "score": 0.0,
                "evidence_quotes": [],
                "reason_th": "ไม่พบข้อความซักประวัติจากผู้สอบในรอบนี้",
            }
            for spec in RUBRIC_ITEMS
        ]
        return EvaluationOutput(
            status="Completed",
            items=zero_items,
            domain_scores={d: 0.0 for d in DOMAIN_MAX_SCORES},
            total_score=0.0,
            passed=False,
            feedback_th="รอบนี้ยังไม่มีคำถามซักประวัติที่ส่งสำเร็จ จึงยังไม่พบหลักฐานการสื่อสารและการเก็บข้อมูลทางระบาดวิทยา",
            attempts_used=0,
            cost_thb=0.0,
        )

    eval_sys = _build_evaluator_prompt()
    transcript_text = _format_transcript_for_evaluator(turns)
    eval_user = f"บทสนทนาที่ส่งสำเร็จเรียงตามลำดับ:\n{transcript_text}"

    total_cost = 0.0
    last_reason = "EVAL_FAILED"
    for attempt in range(1, 3):
        try:
            res = await llm.complete_json(
                role="evaluator",
                model=evaluator_model,
                system_prompt=eval_sys,
                user_prompt=eval_user,
                temperature=0.0,
                max_tokens=1600,
                timeout_seconds=eval_timeout_seconds,
            )
            total_cost += res.cost_thb
            if not isinstance(res.parsed_json, dict):
                last_reason = "INVALID_JSON"
                continue
            ok, reason, items, domains, total, feedback = _validate_evaluation_payload(
                res.parsed_json, interviewer_messages
            )
            if ok:
                return EvaluationOutput(
                    status="Completed",
                    items=items,
                    domain_scores=domains,
                    total_score=total,
                    passed=(total >= 9.0),
                    feedback_th=feedback,
                    attempts_used=attempt,
                    cost_thb=round(total_cost, 6),
                )
            last_reason = reason or "VALIDATION_FAILED"
        except Exception as e:
            last_reason = f"EXCEPTION:{type(e).__name__}"

    # After 1 initial + 1 retry failure or undecidable -> PendingReview (suppress all scores/status/feedback)
    return EvaluationOutput(
        status="PendingReview",
        items=[],
        domain_scores={},
        total_score=0.0,
        passed=None,
        feedback_th=None,
        attempts_used=2,
        cost_thb=round(total_cost, 6),
        failure_reason=last_reason,
    )
