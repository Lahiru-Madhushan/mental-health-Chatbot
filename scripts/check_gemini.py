"""Check your Gemini key and measure time-to-first-token for candidate models.

    python scripts/check_gemini.py

It tries both API flavours (Gemini Developer API and Vertex AI express mode, which uses keys that
start with "AQ.") and prints which one works and which model answers fastest. Put the winners in .env:
    GEMINI_BACKEND=gemini|vertex
    GEMINI_MODEL=<fastest model>
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from voice import config as cfg  # noqa: E402

CANDIDATES = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-flash-lite-latest", "gemini-flash-latest", "gemini-2.0-flash"]


async def ttft(client, model: str) -> tuple[float | None, float | None, str]:
    from google.genai import types

    cfgs = [types.GenerateContentConfig(max_output_tokens=60, thinking_config=types.ThinkingConfig(thinking_budget=0)),
            types.GenerateContentConfig(max_output_tokens=60)]
    last = ""
    for conf in cfgs:
        try:
            t0 = time.perf_counter()
            first = None
            text = ""
            stream = await client.aio.models.generate_content_stream(
                model=model, contents="Say hello to a friend in one short, warm sentence.", config=conf)
            async for chunk in stream:
                if chunk.text and first is None:
                    first = time.perf_counter() - t0
                text += chunk.text or ""
            return first, time.perf_counter() - t0, text.strip()[:60]
        except Exception as exc:  # noqa: BLE001
            last = str(exc).replace("\n", " ")[:160]
    return None, None, last


async def main() -> None:
    from google import genai

    key = cfg.GEMINI_API_KEY
    if not key:
        print("No GEMINI_API_KEY found in .env"); return
    print(f"Key found (starts with '{key[:3]}', length {len(key)}).\n")
    best = None
    for backend in ("gemini", "vertex"):
        client = genai.Client(vertexai=True, api_key=key) if backend == "vertex" else genai.Client(api_key=key)
        print(f"== backend: {backend}")
        for model in CANDIDATES:
            first, total, info = await ttft(client, model)
            if first is None:
                print(f"   {model:28s} FAILED  {info}")
            else:
                print(f"   {model:28s} first token {first*1000:6.0f} ms   total {total*1000:6.0f} ms   '{info}'")
                if best is None or first < best[0]:
                    best = (first, backend, model)
    print()
    if best:
        print(f"Fastest working option: GEMINI_BACKEND={best[1]}  GEMINI_MODEL={best[2]}  ({best[0]*1000:.0f} ms to first token)")
        print("Add those two lines to .env (first-token time varies by region and load; run it a couple of times).")
    else:
        print("Nothing worked. Check the key, that the Gemini API / Vertex AI API is enabled for it, and your network.")


asyncio.run(main())
