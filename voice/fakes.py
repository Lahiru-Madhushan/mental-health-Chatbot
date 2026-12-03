"""Model-free stand-ins so the UI and the whole pipeline can run (and be tested) without GPU/models/keys.
Enable with VOICE_FAKE=1."""
from __future__ import annotations

import asyncio
import math
import re

import numpy as np

from .knowledge import Analysis


class FakeSTT:
    next_text = "I've been feeling really stressed about my exams lately."

    def load(self) -> None:
        pass

    def transcribe(self, pcm16: bytes) -> str:
        return self.next_text


class FakeTTS:
    sample_rate = 22050

    def load(self) -> None:
        pass

    def synth(self, text: str) -> tuple[bytes, int]:
        """Speech-like noise: voiced buzz with a ~4 Hz syllable envelope. Duration scales with text."""
        sr = self.sample_rate
        dur = max(0.4, 0.062 * len(text))
        t = np.arange(int(sr * dur)) / sr
        env = 0.5 * (1 + np.sin(2 * math.pi * 4.2 * t - math.pi / 2)) ** 0.8
        f0 = 118 + 14 * np.sin(2 * math.pi * 0.7 * t)
        phase = 2 * math.pi * np.cumsum(f0) / sr
        wave = sum(np.sin(phase * k) / k for k in range(1, 8))
        audio = (0.22 * env * wave / 2).astype(np.float32)
        fade = int(sr * 0.01)
        audio[:fade] *= np.linspace(0, 1, fade)
        audio[-fade:] *= np.linspace(1, 0, fade)
        return (audio * 32767).astype(np.int16).tobytes(), sr


class FakeKnowledge:
    def load(self) -> None:
        pass

    def analyze(self, text: str) -> Analysis:
        return Analysis(cards=["Reflect the feeling you hear before offering any ideas."], embed_risk=0.0)

    @staticmethod
    def risk_is_elevated(a: Analysis) -> bool:
        return False


class FakeLLM:
    def __init__(self, delay: float = 0.02):
        self.delay = delay

    async def warmup(self) -> None:
        pass

    async def stream(self, system: str, history: list, user_text: str):
        topic = re.sub(r"[^\w\s']", "", user_text).strip().split(" ")
        snippet = " ".join(topic[:6]) if topic else "that"
        reply = (
            "[[warm]]That sounds really heavy, especially when you said " + snippet + ". "
            "I'm here with you, and there's no rush. What part of it is weighing on you the most right now?"
        )
        for word in re.findall(r"\S+\s*", reply):
            await asyncio.sleep(self.delay)
            yield word

    async def summarize(self, prior: str, transcript: str) -> str:
        return (prior + " " if prior else "") + "Talked about stress."
