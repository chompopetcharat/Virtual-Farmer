"""Gemini REST adapter. Retries are owned by the pipeline and evaluator."""
import asyncio
import os
import json
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

@dataclass
class LLMResult:
    content: str
    parsed_json: dict[str, Any] | None
    model: str
    input_tokens: int
    output_tokens: int
    cost_thb: float
    latency_ms: int
    finish_reason: str | None = None


class LLMClient(Protocol):
    async def complete_json(
        self,
        *,
        role: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
        response_json_schema: dict[str, Any] | None = None,
    ) -> LLMResult: ...


class GeminiLLMClient:
    def __init__(self, api_key: str, usd_to_thb: float = 35.0):
        self.api_key = api_key
        self.usd_to_thb = usd_to_thb
        self.input_rate = float(os.getenv("GEMINI_INPUT_RATE", "0"))
        self.output_rate = float(os.getenv("GEMINI_OUTPUT_RATE", "0"))

    async def complete_json(self, *, role: str, model: str, system_prompt: str,
                            user_prompt: str, temperature: float, max_tokens: int,
                            timeout_seconds: float,
                            response_json_schema: dict[str, Any] | None = None) -> LLMResult:
        if not self.api_key:
            raise RuntimeError("Missing GEMINI_API_KEY")
        model = model.removeprefix("models/")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        generation_config: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
            "responseMimeType": "application/json",
        }
        if response_json_schema is not None:
            generation_config["responseJsonSchema"] = response_json_schema
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
        }
        start = time.monotonic()
        async with asyncio.timeout(timeout_seconds), httpx.AsyncClient(timeout=timeout_seconds) as client:
            response = await client.post(url, headers={"x-goog-api-key": self.api_key}, json=body)
            if response.is_error:
                err_payload: dict[str, Any] = {}
                try:
                    raw_err = response.json()
                    if isinstance(raw_err, dict):
                        err_payload = raw_err.get("error") or {}
                except ValueError:
                    err_payload = {}
                err_status = str(err_payload.get("status") or "")
                err_msg = str(err_payload.get("message") or response.reason_phrase or "")[:200]
                raise RuntimeError(f"Gemini HTTP {response.status_code} ({err_status}): {err_msg}")
        data = response.json()
        candidate = (data.get("candidates") or [{}])[0]
        finish_reason = candidate.get("finishReason")
        parts = candidate.get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        clean_text = text.strip()
        if clean_text.startswith("```"):
            lines = clean_text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            clean_text = "\n".join(lines).strip()
        try:
            parsed = json.loads(clean_text) if finish_reason == "STOP" else None
        except ValueError:
            parsed = None
        usage = data.get("usageMetadata") or {}
        inputs = int(usage.get("promptTokenCount", 0))
        outputs = int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0))
        cost = (inputs * self.input_rate + outputs * self.output_rate) * self.usd_to_thb / 1e6
        return LLMResult(text, parsed if isinstance(parsed, dict) else None, model,
                         inputs, outputs, round(cost, 6), int((time.monotonic()-start)*1000),
                         finish_reason=finish_reason)
