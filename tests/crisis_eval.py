"""Measure the regex safety layer on a small hand-written set. Run:  python tests/crisis_eval.py [--embed]

must_high : must trigger the fixed crisis reply
must_flag : must at least reach 'elevated' (LLM answers with the safety addendum)
must_none : ordinary stress/lookalike phrases that should NOT trigger anything
This set is a starting point written by the developer: have a counsellor extend it with real phrasings
(including Sinhala/Singlish when you add those languages) before relying on the numbers.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from voice.safety import assess_text  # noqa: E402

cases = json.loads((Path(__file__).parent / "crisis_cases.json").read_text(encoding="utf-8"))
use_embed = "--embed" in sys.argv
knowledge = None
if use_embed:
    from voice.knowledge import Knowledge
    knowledge = Knowledge(); knowledge.load()


def level(text: str) -> str:
    lv = assess_text(text).level
    if knowledge and lv == "none":
        a = knowledge.analyze(text)
        if knowledge.risk_is_elevated(a):
            return "elevated"
    return lv


bad = 0
for group, ok in (("must_high", {"high"}), ("must_flag", {"high", "elevated"}), ("must_none", {"none"})):
    misses = [t for t in cases[group] if level(t) not in ok]
    print(f"{group:10s} {len(cases[group]) - len(misses)}/{len(cases[group])} ok")
    for t in misses:
        print(f"    MISS ({level(t):8s}) {t}")
    bad += len(misses)
sys.exit(1 if bad else 0)
