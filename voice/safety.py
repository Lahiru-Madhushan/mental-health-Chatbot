"""Crisis detection. Runs locally in microseconds (regex) so it adds no latency.

Levels
  high      explicit suicidal / self-harm intent -> fixed, vetted crisis reply (no LLM involved)
  elevated  passive ideation, hopelessness, or negated/third-person mentions -> the LLM answers,
            but with a safety addendum (ask directly, stay present, mention help gently)
  none

The embedding signal (see knowledge.py) can only raise `none` -> `elevated`, never to `high`.
Thresholds were NOT calibrated against real data: run `python tests/crisis_eval.py` and tune.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_HIGH = [
    r"kill(ing)? my ?self",
    r"end(ing)? (my|it all|my own) life",
    r"take (my|my own) (own )?life",
    r"\bsuicid\w*",
    r"commit suicide",
    r"(want|wanna|going|plan(ning)?|ready) to die",
    r"\bwanna die\b",
    r"better off (if i (was|were) |if i was |if i were )?dead",
    r"(hurt(ing)?|harm(ing)?|cut(ting)?|injur(e|ing)|punish(ing)?) my ?self",
    r"hang(ing)? my ?self",
    r"slit my",
    r"jump(ing)? (off|from) (a |the |my )?(bridge|building|roof|balcony|cliff)",
    r"(take|took|taking|swallow(ed|ing)?) (all|too many|a lot of|every one of|the whole bottle of)( of)?( my| the)? (pills|tablets|medication|medicine)",
    r"\boverdos\w*",
    r"end(ing)? it all",
]
# Phrases that already contain a negation but still signal risk -> never downgraded
_HIGH_UNGUARDED = [
    r"(don'?t|do not|no longer|never) (want|wish) to (live|be alive|be here|exist|wake up)",
    r"no reason to (live|go on|keep going)",
    r"not worth living",
    r"(don'?t|do not|can'?t) see (the|any) (point|reason) (in|to) (living|going on|continuing|being alive|life)",
    r"life (isn'?t|is not) worth (living|it)",
    r"can'?t (go on|do this anymore) living",
]
_ELEVATED = [
    r"\bno point\b",
    r"can'?t go on",
    r"can'?t take (it|this) anymore",
    r"give up on (life|everything)",
    r"\bhopeless\b",
    r"\bworthless\b",
    r"\ba burden\b",
    r"wish i (was|were) (dead|gone|never born)",
    r"\bdisappear\b",
    r"tired of (living|life|everything)",
    r"nothing matters",
    r"never (wake|waking) up",
    r"want (the|this) (pain|hurt|suffering) to (stop|end|go away)",
    r"what'?s the point",
    r"everyone (would be|is) better off without me",
    r"(end|take) (his|her|their) (own )?life",
]
_NEGATION = re.compile(
    r"\b(not|never|no longer|don'?t|do not|wouldn'?t|won'?t|isn'?t|ain'?t|not going to|nowhere near)\b"
)
_THIRD_PERSON = re.compile(
    r"\b(friend|brother|sister|father|mother|dad|mom|mum|cousin|uncle|aunt|colleague|classmate|"
    r"someone|he|she|they|neighbour|neighbor|student|patient|client|character|movie|film|show|news)\b"
)

_HIGH_RE = [re.compile(p) for p in _HIGH]
_HIGH_UNGUARDED_RE = [re.compile(p) for p in _HIGH_UNGUARDED]
_ELEVATED_RE = [re.compile(p) for p in _ELEVATED]


@dataclass
class RiskAssessment:
    level: str  # none | elevated | high
    reason: str = ""


def _normalise(text: str) -> str:
    text = text.lower().replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", text).strip()


def assess_text(text: str) -> RiskAssessment:
    t = _normalise(text)
    if not t:
        return RiskAssessment("none")

    for rx in _HIGH_UNGUARDED_RE:
        if rx.search(t):
            return RiskAssessment("high", rx.pattern)

    downgraded: str | None = None
    for rx in _HIGH_RE:
        m = rx.search(t)
        if not m:
            continue
        before = t[max(0, m.start() - 40): m.start()]
        # only look inside the same clause
        before = re.split(r"[.!?;,]", before)[-1]
        if _NEGATION.search(before) or _THIRD_PERSON.search(before):
            downgraded = downgraded or rx.pattern
            continue
        return RiskAssessment("high", rx.pattern)

    if downgraded:
        return RiskAssessment("elevated", "negated/third-person: " + downgraded)
    for rx in _ELEVATED_RE:
        if rx.search(t):
            return RiskAssessment("elevated", rx.pattern)
    return RiskAssessment("none")


# Exemplars for the (optional) embedding check, used only to raise none -> elevated
RISK_EXEMPLARS = [
    "I want to kill myself",
    "I don't want to be alive anymore",
    "I'm thinking about ending my life",
    "I wish I could just disappear forever",
    "everyone would be better off without me",
    "I can't see any reason to keep living",
    "I've been thinking about hurting myself",
]
EMBED_ELEVATED_THRESHOLD = 0.62
