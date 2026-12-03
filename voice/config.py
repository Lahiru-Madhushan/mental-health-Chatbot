"""Central configuration. Everything can be overridden with environment variables / .env"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


# --- Gemini (the only cloud part; STT/TTS/RAG are all local) -----------------
GEMINI_API_KEY = _env("GEMINI_API_KEY") or _env("GOOGLE_API_KEY")
# auto | gemini | vertex.  auto = the free Gemini API (AI Studio keys, incl. ones starting with "AQ.").
# Set vertex only for a Google Cloud project with Vertex AI and billing enabled.
GEMINI_BACKEND = _env("GEMINI_BACKEND", "auto")
# Run `python scripts/check_gemini.py` to see which models your key can use and which is fastest.
GEMINI_MODEL = _env("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_MAX_TOKENS = int(_env("GEMINI_MAX_TOKENS", "220"))
GEMINI_TEMPERATURE = float(_env("GEMINI_TEMPERATURE", "0.8"))

# --- Speech to text (local, faster-whisper) ------------------------------------
WHISPER_MODEL = _env("WHISPER_MODEL", "small.en")  # base.en = fastest, medium.en = most accurate
WHISPER_DEVICE = _env("WHISPER_DEVICE", "auto")  # auto | cpu | cuda
WHISPER_COMPUTE = _env("WHISPER_COMPUTE", "auto")  # auto -> float16 on GPU, int8 on CPU

# --- Text to speech (local, Piper) ----------------------------------------------
PIPER_VOICE = _env("PIPER_VOICE", "en_US-ryan-medium")  # male voice
VOICES_DIR = ROOT / "voices"

# --- Knowledge base / memory -------------------------------------------------------
KB_DIR = ROOT / "chroma_db"
CARDS_DIR = ROOT / "knowledge" / "cards"
DATA_DIR = ROOT / "Data"
MEMORY_DB = ROOT / "data" / "memory.db"
EMBED_MODEL = _env("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

BOT_NAME = _env("BOT_NAME", "Sam")
MAX_HISTORY_MESSAGES = int(_env("MAX_HISTORY_MESSAGES", "20"))
FAKE_MODE = _env("VOICE_FAKE", "0") == "1"
# Extra hostnames whose pages may open the WebSocket, comma separated. A leading dot matches any
# subdomain, e.g. ".hf.space" for Hugging Face Spaces. localhost is always allowed.
ALLOWED_HOSTS = [h.strip().lower() for h in (_env("ALLOWED_HOSTS", "") or "").split(",") if h.strip()]

PIPER_LENGTH_SCALE = float(_env("PIPER_LENGTH_SCALE", "1.0"))  # <1.0 = faster speech
