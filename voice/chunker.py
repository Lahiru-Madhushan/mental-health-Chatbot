"""Streaming helpers: split an LLM token stream into speakable sentences as early as possible,
and strip the leading [[emotion]] tag."""
from __future__ import annotations

import re

EMOTIONS = ("neutral", "warm", "concern", "calm", "encouraging")

_SENT_END = re.compile(r"([.!?…]+[\"')\]]*)(\s+)")
_CLAUSE = re.compile(r"[,;:—–]\s")
_ABBREV = ("dr", "mr", "mrs", "ms", "prof", "vs", "etc", "e.g", "i.e", "st")


class SentenceChunker:
    """Feed streamed text, get back chunks that can go to TTS right away.

    The first chunk is released early (short sentence, or a clause boundary) so audio starts
    sooner; later chunks are whole sentences so prosody stays natural. Very short sentences
    ("Mm.") are merged into the next one.
    """

    def __init__(self, first_min: int = 16, first_clause_min: int = 34, min_len: int = 14):
        self.buf = ""
        self.emitted = False
        self.first_min = first_min
        self.first_clause_min = first_clause_min
        self.min_len = min_len

    def feed(self, text: str) -> list[str]:
        self.buf += text
        out: list[str] = []
        while True:
            chunk = self._take()
            if chunk is None:
                break
            out.append(chunk)
        return out

    def flush(self) -> list[str]:
        rest = self.buf.strip()
        self.buf = ""
        if rest:
            self.emitted = True
            return [rest]
        return []

    def _is_abbrev(self, candidate: str) -> bool:
        last = candidate.rstrip(".!?… ").split(" ")[-1].lower()
        return candidate.endswith(".") and last in _ABBREV

    def _take(self) -> str | None:
        need = self.min_len if self.emitted else self.first_min
        for m in _SENT_END.finditer(self.buf):
            candidate = self.buf[: m.end(1)].strip()
            if len(candidate) >= need and not self._is_abbrev(candidate):
                self.buf = self.buf[m.end():]
                self.emitted = True
                return candidate
        if not self.emitted:
            for m in _CLAUSE.finditer(self.buf):
                if m.start() >= self.first_clause_min:
                    candidate = self.buf[: m.start() + 1].strip()
                    self.buf = self.buf[m.end():]
                    self.emitted = True
                    return candidate
        return None


class EmotionTagParser:
    """Consumes the start of the stream, extracts `[[emotion]]`, passes everything else through."""

    def __init__(self) -> None:
        self.resolved = False
        self.buf = ""

    def feed(self, piece: str) -> tuple[str | None, str]:
        if self.resolved:
            return None, piece
        self.buf += piece
        stripped = self.buf.lstrip()
        if not stripped:
            return None, ""
        if not stripped.startswith("["):
            return self._release(None)
        if len(stripped) >= 2 and not stripped.startswith("[["):
            return self._release(None)
        end = stripped.find("]]")
        if end != -1:
            tag = stripped[2:end].strip().lower()
            rest = stripped[end + 2:].lstrip()
            self.resolved = True
            self.buf = ""
            return (tag if tag in EMOTIONS else "neutral"), rest
        if len(stripped) > 24:  # never closed: treat as ordinary text
            return self._release(None)
        return None, ""

    def finish(self) -> str:
        """Call at end of stream; returns any text still buffered."""
        if self.resolved:
            return ""
        self.resolved = True
        rest, self.buf = self.buf, ""
        return rest

    def _release(self, emotion: str | None) -> tuple[str | None, str]:
        self.resolved = True
        text, self.buf = self.buf.lstrip(), ""
        return emotion, text
