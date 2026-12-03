"""Per-connection conversation state and the lightweight session-stage heuristics."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from . import config as cfg

_ADVICE = re.compile(
    r"\b(what (should|can|do) i do|any (advice|tips|suggestions)|give me (some )?(advice|tips|ideas)|"
    r"how (can|do|should) i (stop|deal|cope|handle|fix|get over|manage)|help me (to )?(stop|deal|cope|calm|sleep|fix)|"
    r"what would you (do|suggest|recommend)|tell me what to do|can you help me with)\b",
    re.I,
)
_CLOSING = re.compile(
    r"\b(bye|goodbye|good night|see you|talk (to you )?later|that'?s all|i have to go|i should go|gotta go|thanks,? that helped|thank you,? that helped)\b",
    re.I,
)
_FILLER = {"yes", "yeah", "yep", "no", "nope", "ok", "okay", "hmm", "mm", "right", "sure", "maybe", "i guess", "thanks", "thank you"}


def wants_advice(text: str) -> bool:
    return bool(_ADVICE.search(text))


def is_closing(text: str) -> bool:
    return bool(_CLOSING.search(text))


def is_filler(text: str) -> bool:
    t = re.sub(r"[^\w\s']", "", text.lower()).strip()
    return len(t.split()) < 3 or t in _FILLER


def decide_stage(user_turns: int, text: str) -> str:
    """user_turns counts the turns BEFORE this one."""
    if is_closing(text):
        return "closing"
    if wants_advice(text):
        return "action"
    if user_turns == 0:
        return "opening"
    if user_turns <= 3:
        return "exploring"
    return "understanding"


@dataclass
class Session:
    user_id: str = "anonymous"
    remember: bool = False
    prior_summary: str = ""
    history: list[dict] = field(default_factory=list)  # {"role": "user"|"assistant", "text": str}
    user_turns: int = 0
    crisis_mode: bool = False
    merge_prefix: tuple[str, float] | None = None  # (text, timestamp) for interrupted-while-thinking turns

    def add_turn(self, user_text: str, reply_text: str) -> None:
        if user_text:
            self.history.append({"role": "user", "text": user_text})
            self.user_turns += 1
        if reply_text:
            self.history.append({"role": "assistant", "text": reply_text})
        if len(self.history) > cfg.MAX_HISTORY_MESSAGES:
            self.history = self.history[-cfg.MAX_HISTORY_MESSAGES:]

    def take_merge_prefix(self, max_age: float = 8.0) -> str:
        if not self.merge_prefix:
            return ""
        text, ts = self.merge_prefix
        self.merge_prefix = None
        return text if time.time() - ts <= max_age else ""

    def transcript(self) -> str:
        lines = []
        for m in self.history:
            who = "Person" if m["role"] == "user" else "Companion"
            lines.append(f"{who}: {m['text']}")
        return "\n".join(lines)
