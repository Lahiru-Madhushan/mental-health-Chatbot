"""Local speech-to-text with faster-whisper. Input: 16 kHz mono int16 PCM bytes."""
from __future__ import annotations

import logging
import os
import time

import numpy as np

from . import config as cfg

log = logging.getLogger("voice.stt")

# Whisper tends to hallucinate these on near-silence
_PHANTOMS = {"you", "thank you", "thanks for watching", "thank you for watching", "bye", "the end", "so"}


def _add_cuda_dll_dirs() -> None:
    """On Windows, expose the pip-installed CUDA DLLs (nvidia-cublas-cu12, nvidia-cudnn-cu12) to ctranslate2."""
    if os.name != "nt":
        return
    try:
        import nvidia  # namespace package from the nvidia-* wheels
    except ImportError:
        return
    for root in getattr(nvidia, "__path__", []):
        for sub in ("cublas", "cudnn", "cuda_runtime", "cuda_nvrtc"):
            bin_dir = os.path.join(root, sub, "bin")
            if os.path.isdir(bin_dir):
                os.add_dll_directory(bin_dir)
                # ctranslate2 loads cuBLAS lazily with plain LoadLibrary, which only honours PATH
                if bin_dir not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")


_add_cuda_dll_dirs()


def _pick_device() -> tuple[str, str]:
    device = cfg.WHISPER_DEVICE
    if device == "auto":
        try:
            import ctranslate2

            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:  # noqa: BLE001
            device = "cpu"
    compute = cfg.WHISPER_COMPUTE
    if compute == "auto":
        compute = "float16" if device == "cuda" else "int8"
    return device, compute


class WhisperSTT:
    def __init__(self) -> None:
        self.model = None
        self.device = "cpu"

    def load(self) -> None:
        from faster_whisper import WhisperModel

        self.device, compute = _pick_device()
        t0 = time.perf_counter()
        try:
            self.model = WhisperModel(cfg.WHISPER_MODEL, device=self.device, compute_type=compute)
            # warm-up pass so the first real utterance does not pay one-time costs
            # (also the first point where missing CUDA libraries such as cuBLAS surface)
            self.transcribe(np.zeros(16000, dtype=np.int16).tobytes())
        except RuntimeError as exc:
            if self.device != "cuda":
                raise
            log.warning("Whisper on CUDA failed (%s); falling back to CPU/int8", exc)
            self.device, compute = "cpu", "int8"
            self.model = WhisperModel(cfg.WHISPER_MODEL, device="cpu", compute_type=compute)
            self.transcribe(np.zeros(16000, dtype=np.int16).tobytes())
        log.info("Whisper %s on %s/%s ready in %.1fs", cfg.WHISPER_MODEL, self.device, compute, time.perf_counter() - t0)

    def transcribe(self, pcm16: bytes) -> str:
        audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        if audio.size < 16000 * 0.3:
            return ""
        duration = audio.size / 16000.0
        segments, _ = self.model.transcribe(
            audio,
            language="en",
            beam_size=1,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            without_timestamps=True,
            vad_filter=False,  # the browser already trimmed the speech with Silero VAD
            no_speech_threshold=0.6,
        )
        parts = []
        for seg in segments:
            if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
                continue
            parts.append(seg.text.strip())
        text = " ".join(p for p in parts if p).strip()
        if duration < 1.5 and text.lower().strip(" .!?,") in _PHANTOMS:
            return ""
        return text
