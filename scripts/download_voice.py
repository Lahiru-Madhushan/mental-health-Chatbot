"""Download a Piper voice (default: the male en_US-ryan-medium). Voices are also fetched automatically on first run.

    python scripts/download_voice.py                 # uses PIPER_VOICE from .env
    python scripts/download_voice.py en_GB-alan-medium
Other male voices to try: en_US-joe-medium, en_US-ryan-high (slower, nicer), en_GB-alan-medium, en_GB-northern_english_male-medium
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from voice import config as cfg  # noqa: E402
from voice.tts import ensure_voice  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else cfg.PIPER_VOICE
print("Downloading", name, "...")
print("Saved:", ensure_voice(name))
