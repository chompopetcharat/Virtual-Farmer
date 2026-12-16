"""Groq OpenAI-compatible LLM client with strict timeouts and THB cost calculation."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

# Conservative verified pricing (USD per 1M tokens)
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-20b": (0.17, 0.36),
    "openai/gpt-oss-120b": (0.33, 0.71),
}


@dataclass
class LLMResult:
    content: str
    parsed_json: dict[str, Any] | None
    model: str
    input_tokens: int
    output_tokens: int
    cost_thb: float
    latency_ms: int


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
    ) -> LLMResult: ...


class GroqLLMClient:
    """Async httpx client for GroqChat Completions API."""

    def __init__(self, api_key: str, usd_to_thb: float = 35.0):
        self.api_key = api_key
        self.usd_to_thb = usd_to_thb

    def _compute_cost_thb(self, model: str, in_tok: int, out_tok: int) -> float:
        # Fallback to 120B pricing conservatively if unknown model name is used
        in_rate, out_rate = MODEL_PRICING_USD_PER_1M.get(model, (0.33, 0.71))
        cost_usd = (in_tok * in_rate + out_tok * out_rate) / 1_000_000.0
        return round(cost_usd * self.usd_to_thb, 6)

    async def complete_json(
        self,
        *,
        role: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 800,
        timeout_seconds: float = 6.0,
    ) -> LLMResult:
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is not configured on the server")

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            resp = await client.post(
                GROQ_CHAT_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
        latency_ms = int(round((time.perf_counter() - t0) * 1000))
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))
        parsed: dict[str, Any] | None = None
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            parsed = None
        return LLMResult(
            content=content,
            parsed_json=parsed,
            model=model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_thb=self._compute_cost_thb(model, in_tok, out_tok),
            latency_ms=latency_ms,
        )
