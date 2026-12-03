"""Gemini streaming client with warm connection, retry, and a thinking-off fast path."""
from __future__ import annotations

import asyncio
import logging
import time
from typing import AsyncIterator

from . import config as cfg
from .privacy import scrub
from .prompts import SUMMARY_PROMPT

log = logging.getLogger("voice.llm")


class LLMError(Exception):
    pass


def _make_client():
    from google import genai

    key = cfg.GEMINI_API_KEY
    if not key:
        raise LLMError("GEMINI_API_KEY is not set (put it in .env)")
    backend = cfg.GEMINI_BACKEND
    if backend == "auto":
        # AI Studio now issues "AQ." keys too, so the key prefix no longer identifies Vertex AI
        backend = "gemini"
    log.info("Gemini backend=%s model=%s", backend, cfg.GEMINI_MODEL)
    if backend == "vertex":
        return genai.Client(vertexai=True, api_key=key)
    return genai.Client(api_key=key)


def _retryable(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(s in text for s in ("429", "500", "502", "503", "504", "unavailable", "overloaded", "timed out", "timeout", "resource_exhausted"))


class GeminiLLM:
    def __init__(self) -> None:
        self.client = _make_client()
        self._thinking_ok = True

    def _config(self, system: str, max_tokens: int, temperature: float):
        from google.genai import types

        kwargs = dict(system_instruction=system, temperature=temperature, max_output_tokens=max_tokens)
        if self._thinking_ok:
            # least hidden reasoning = lower latency; Gemini 3+ takes a level, 2.x a token budget
            if cfg.GEMINI_MODEL.startswith("gemini-2"):
                kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            else:
                kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="MINIMAL")
        return types.GenerateContentConfig(**kwargs)

    @staticmethod
    def _contents(history: list[dict], user_text: str):
        from google.genai import types

        items = []
        for m in history:
            role = "user" if m["role"] == "user" else "model"
            if not items and role == "model":
                continue  # Gemini wants the conversation to start with the user
            items.append(types.Content(role=role, parts=[types.Part.from_text(text=scrub(m["text"]))]))
        items.append(types.Content(role="user", parts=[types.Part.from_text(text=scrub(user_text))]))
        return items

    async def stream(self, system: str, history: list[dict], user_text: str) -> AsyncIterator[str]:
        contents = self._contents(history, user_text)
        last_exc: Exception | None = None
        for attempt in range(3):
            got_text = False
            try:
                config = self._config(system, cfg.GEMINI_MAX_TOKENS, cfg.GEMINI_TEMPERATURE)
                stream = await self.client.aio.models.generate_content_stream(
                    model=cfg.GEMINI_MODEL, contents=contents, config=config
                )
                async for chunk in stream:
                    text = getattr(chunk, "text", None)
                    if text:
                        got_text = True
                        yield text
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                msg = str(exc).lower()
                if self._thinking_ok and ("thinking" in msg or "invalid_argument" in msg or "invalid argument" in msg):
                    log.warning("Model rejects thinking config; retrying without it")
                    self._thinking_ok = False
                    continue
                if got_text or attempt == 2 or not _retryable(exc):
                    break
                log.warning("Gemini error (%s), retrying", exc)
                await asyncio.sleep(0.35 * (attempt + 1))
        raise LLMError(str(last_exc))

    async def summarize(self, prior: str, transcript: str) -> str:
        prompt = SUMMARY_PROMPT.format(prior=prior or "(none)", transcript=scrub(transcript))
        try:
            resp = await self.client.aio.models.generate_content(
                model=cfg.GEMINI_MODEL, contents=prompt, config=self._config("You write concise private notes.", 220, 0.3)
            )
            return (resp.text or "").strip()
        except Exception as exc:  # noqa: BLE001
            log.warning("summary failed: %s", exc)
            return prior

    async def warmup(self) -> None:
        """Open the HTTPS/HTTP2 connection and prime DNS/TLS so the first real turn is fast."""
        t0 = time.perf_counter()
        try:
            async for _ in self.stream("Reply with one word.", [], "hi"):
                break
            log.info("Gemini warm-up ok in %.0f ms", (time.perf_counter() - t0) * 1000)
        except Exception as exc:  # noqa: BLE001
            log.warning("Gemini warm-up failed: %s", exc)
