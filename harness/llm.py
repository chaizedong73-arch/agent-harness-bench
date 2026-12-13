"""OpenAI-compatible chat client with retries and exact usage accounting, plus a scripted fake for tests."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    message: dict[str, Any]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    raw_finish: str = ""

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        return self.message.get("tool_calls") or []


class OpenAICompatClient:
    """Minimal chat-completions client. Key is read from the environment, never logged."""

    def __init__(self, base_url: str, api_key_env: str, model: str, timeout: float = 90.0,
                 max_retries: int = 3, temperature: float = 0.0):
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.temperature = temperature
        self._client = httpx.Client(timeout=timeout)

    def chat(self, messages: list[dict], tools: list[dict] | None = None, max_tokens: int = 800) -> LLMResponse:
        key = os.environ.get(self.api_key_env, "")
        if not key:
            raise LLMError(f"environment variable {self.api_key_env} is not set")
        payload: dict[str, Any] = {"model": self.model, "messages": messages,
                                   "max_tokens": max_tokens, "temperature": self.temperature}
        if tools:
            payload["tools"] = tools
        last = ""
        for attempt in range(self.max_retries + 1):
            t0 = time.monotonic()
            try:
                r = self._client.post(self.base_url + "/chat/completions",
                                      headers={"Authorization": f"Bearer {key}"}, json=payload)
            except httpx.HTTPError as exc:
                last = f"transport:{type(exc).__name__}"
            else:
                if r.status_code == 200:
                    j = r.json()
                    ch = (j.get("choices") or [{}])[0]
                    u = j.get("usage") or {}
                    return LLMResponse(message=ch.get("message") or {}, prompt_tokens=int(u.get("prompt_tokens", 0)),
                                       completion_tokens=int(u.get("completion_tokens", 0)),
                                       latency_s=time.monotonic() - t0, raw_finish=str(ch.get("finish_reason", "")))
                last = f"http_{r.status_code}"
                if r.status_code not in (408, 429, 500, 502, 503, 504):
                    raise LLMError(last)
            time.sleep(min(2 ** attempt, 8))
        raise LLMError(f"exhausted retries: {last}")


class ScriptedLLM:
    """Deterministic stand-in: `policy(messages, tools) -> message dict`. Used by tests and CI."""

    def __init__(self, policy: Callable[[list[dict], list[dict] | None], dict]):
        self.policy = policy
        self.calls = 0

    def chat(self, messages: list[dict], tools: list[dict] | None = None, max_tokens: int = 800) -> LLMResponse:
        self.calls += 1
        msg = self.policy(messages, tools)
        text = json.dumps(messages, ensure_ascii=False)
        return LLMResponse(message=msg, prompt_tokens=max(1, len(text) // 3),
                           completion_tokens=max(1, len(json.dumps(msg, ensure_ascii=False)) // 3), latency_s=0.0)
