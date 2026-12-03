"""Local text-to-speech with Piper (male English voice). Output: int16 PCM bytes + sample rate."""
from __future__ import annotations

import logging
import re
import time
import urllib.request
from pathlib import Path

from . import config as cfg

log = logging.getLogger("voice.tts")

_HF = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
_SPOKEN_NUMBERS = {"1926", "1333", "1990", "119", "1375", "1929", "911", "999"}
_EMOJI = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF]")


def normalize_for_speech(text: str) -> str:
    text = _EMOJI.sub("", text)
    text = re.sub(r"[*_#`>~|]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    def digits(m: re.Match) -> str:
        s = m.group(0)
        return " ".join(s) if s in _SPOKEN_NUMBERS else s

    return re.sub(r"\b\d{3,4}\b", digits, text)


def voice_urls(voice: str) -> tuple[str, str]:
    lang_region, name, quality = voice.split("-", 2)
    lang = lang_region.split("_")[0]
    base = f"{_HF}/{lang}/{lang_region}/{name}/{quality}/{voice}"
    return base + ".onnx", base + ".onnx.json"


def ensure_voice(voice: str, directory: Path | None = None) -> Path:
    directory = Path(directory or cfg.VOICES_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    model = directory / f"{voice}.onnx"
    config = directory / f"{voice}.onnx.json"
    if model.exists() and config.exists():
        return model
    for url, dest in zip(voice_urls(voice), (model, config)):
        if dest.exists():
            continue
        log.info("Downloading %s ...", url)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)  # noqa: S310 (fixed https host)
        tmp.replace(dest)
    return model


class PiperTTS:
    def __init__(self) -> None:
        self.voice = None
        self.sample_rate = 22050
        self.syn_config = None

    def load(self) -> None:
        from piper import PiperVoice, SynthesisConfig

        t0 = time.perf_counter()
        model = ensure_voice(cfg.PIPER_VOICE)
        self.voice = PiperVoice.load(model)
        self.sample_rate = self.voice.config.sample_rate
        self.syn_config = SynthesisConfig(length_scale=cfg.PIPER_LENGTH_SCALE)
        log.info("Piper voice %s loaded in %.1fs", cfg.PIPER_VOICE, time.perf_counter() - t0)
        self.synth("Hello.")  # warm-up

    def synth(self, text: str) -> tuple[bytes, int]:
        text = normalize_for_speech(text)
        if not text:
            return b"", self.sample_rate
        pcm = bytearray()
        for chunk in self.voice.synthesize(text, syn_config=self.syn_config):
            self.sample_rate = chunk.sample_rate
            pcm += chunk.audio_int16_bytes
        return bytes(pcm), self.sample_rate
