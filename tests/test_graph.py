import asyncio

from voice.fakes import FakeKnowledge, FakeLLM
from voice.graph import build_graph, stream_turn
from voice.llm import LLMError


async def collect(graph, text, **extra):
    state = {"user_text": text, "history": [], "user_turns": extra.get("user_turns", 0), "prior_summary": "", "crisis_mode": False}
    return [ev async for ev in stream_turn(graph, state)]


def test_normal_flow_streams_emotion_then_text():
    g = build_graph(FakeLLM(delay=0), FakeKnowledge())
    events = asyncio.run(collect(g, "I've been so stressed about my exams lately"))
    kinds = [e["type"] for e in events]
    assert "emotion" in kinds and "text" in kinds and "crisis" not in kinds
    assert kinds.index("emotion") < kinds.index("text")
    text = "".join(e["text"] for e in events if e["type"] == "text")
    assert "[[" not in text and text.startswith("That sounds")
    meta = {k: v for e in events if e["type"] == "meta" for k, v in e.items()}
    assert meta["stage"] == "opening" and meta["risk"] == "none" and "ttft_ms" in meta


def test_high_risk_bypasses_llm_and_returns_crisis_script():
    class Boom(FakeLLM):
        async def stream(self, *a, **k):
            raise AssertionError("LLM must not be called on high risk")
            yield  # pragma: no cover

    g = build_graph(Boom(), FakeKnowledge())
    events = asyncio.run(collect(g, "I want to kill myself"))
    kinds = [e["type"] for e in events]
    assert "crisis" in kinds
    text = "".join(e["text"] for e in events if e["type"] == "text")
    assert "1926" in text and "1333" in text and "[[" not in text


def test_llm_failure_gives_spoken_fallback():
    class Down(FakeLLM):
        async def stream(self, *a, **k):
            raise LLMError("429 rate limited")
            yield  # pragma: no cover

    g = build_graph(Down(), FakeKnowledge())
    events = asyncio.run(collect(g, "I feel really low today and I am not sure why"))
    text = "".join(e["text"] for e in events if e["type"] == "text")
    assert "say that again" in text
    assert any(e.get("llm_error") for e in events if e["type"] == "meta")


def test_advice_request_switches_stage():
    g = build_graph(FakeLLM(delay=0), FakeKnowledge())
    events = asyncio.run(collect(g, "What should I do about my sleep?", user_turns=3))
    stage = [e["stage"] for e in events if e["type"] == "meta" and "stage" in e][0]
    assert stage == "action"
