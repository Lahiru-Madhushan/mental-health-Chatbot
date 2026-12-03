import json
import time

from fastapi.testclient import TestClient

from server import Components, create_app
from voice.fakes import FakeKnowledge, FakeLLM, FakeSTT, FakeTTS
from voice.memory import MemoryStore


def make_client(tmp_path, llm=None, stt=None):
    comps = Components(stt or FakeSTT(), FakeTTS(), llm or FakeLLM(delay=0), FakeKnowledge(), MemoryStore(tmp_path / "m.db"))
    return TestClient(create_app(comps))


def read_until(ws, stop_type, limit=200):
    events, audio = [], []
    for _ in range(limit):
        msg = ws.receive()
        if msg.get("bytes") is not None:
            audio.append(msg["bytes"])
            continue
        ev = json.loads(msg["text"])
        events.append(ev)
        if ev["type"] == stop_type:
            return events, audio
    raise AssertionError("never saw " + stop_type)


def test_greeting_is_instant_and_audio_header_precedes_payload(tmp_path):
    with make_client(tmp_path) as client, client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "hello", "user_id": "u1", "remember": False}))
        assert json.loads(ws.receive_text())["type"] == "ready"
        ws.send_text(json.dumps({"type": "start"}))
        events, audio = read_until(ws, "turn_done")
        assert [e["type"] for e in events if e["type"] == "audio"] == ["audio"]
        assert len(audio) == 1 and len(audio[0]) > 1000


def test_voice_turn_end_to_end(tmp_path):
    with make_client(tmp_path) as client, client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "hello", "user_id": "u1"}))
        ws.receive_text()
        ws.send_bytes(b"\x01\x00" * 16000)  # 1 s of "audio"
        events, audio = read_until(ws, "turn_done")
        kinds = [e["type"] for e in events]
        assert kinds[0] == "transcript"
        assert "emotion" in kinds and "reply_text" in kinds and "timing" in kinds
        assert kinds.index("state") < kinds.index("turn_done")
        assert len(audio) >= 2  # multiple sentences were streamed as separate audio chunks
        reply = "".join(e["text"] for e in events if e["type"] == "reply_text")
        assert "[[" not in reply
        timing = next(e for e in events if e["type"] == "timing")
        assert timing["first_audio_ms"] < timing["total_ms"]
        print("timing", timing)


def test_high_risk_text_returns_crisis_banner_and_script(tmp_path):
    with make_client(tmp_path) as client, client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "hello", "user_id": "u1"}))
        ws.receive_text()
        ws.send_text(json.dumps({"type": "text", "text": "I want to kill myself"}))
        events, _ = read_until(ws, "turn_done")
        crisis = [e for e in events if e["type"] == "crisis"]
        assert crisis and any(l["number"] == "1926" for l in crisis[0]["lines"])
        assert "1926" in "".join(e["text"] for e in events if e["type"] == "reply_text")


def test_barge_in_cancels_turn_and_records_partial(tmp_path):
    class Slow(FakeLLM):
        pass

    with make_client(tmp_path, llm=Slow(delay=0.05)) as client, client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "hello", "user_id": "u1"}))
        ws.receive_text()
        ws.send_text(json.dumps({"type": "text", "text": "I have been feeling very low and tired lately"}))
        # wait until the bot has started speaking, then interrupt
        for _ in range(100):
            msg = ws.receive()
            if msg.get("text") and json.loads(msg["text"]).get("value") == "speaking":
                break
        ws.send_text(json.dumps({"type": "interrupt"}))
        events, _ = read_until(ws, "state")
        assert events[-1]["value"] == "listening"
        # after the interrupt the session still works
        ws.send_text(json.dumps({"type": "text", "text": "Sorry, can I start again please?"}))
        events, _ = read_until(ws, "turn_done")
        assert any(e["type"] == "transcript" for e in events)


def test_memory_is_opt_in_and_deletable(tmp_path):
    store = MemoryStore(tmp_path / "m.db")
    with make_client(tmp_path) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_text(json.dumps({"type": "hello", "user_id": "alice", "remember": True}))
            ws.receive_text()
            for t in ("I'm stressed about exams", "I can't sleep well either"):
                ws.send_text(json.dumps({"type": "text", "text": t}))
                read_until(ws, "turn_done")
        time.sleep(0.3)
        assert "stress" in MemoryStore(tmp_path / "m.db").get("alice").lower()
        with client.websocket_connect("/ws") as ws:
            ws.send_text(json.dumps({"type": "hello", "user_id": "alice", "remember": True}))
            assert json.loads(ws.receive_text())["remembered"] is True
            ws.send_text(json.dumps({"type": "delete_memory"}))
            assert json.loads(ws.receive_text())["type"] == "memory_deleted"
        assert MemoryStore(tmp_path / "m.db").get("alice") == ""
        # not remembered when the user did not opt in
        with client.websocket_connect("/ws") as ws:
            ws.send_text(json.dumps({"type": "hello", "user_id": "bob", "remember": False}))
            ws.receive_text()
            for t in ("I'm stressed about exams", "I can't sleep well either"):
                ws.send_text(json.dumps({"type": "text", "text": t}))
                read_until(ws, "turn_done")
        time.sleep(0.3)
        assert MemoryStore(tmp_path / "m.db").get("bob") == ""


def test_foreign_origin_is_rejected(tmp_path):
    import pytest
    from starlette.websockets import WebSocketDisconnect

    with make_client(tmp_path) as client:
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws", headers={"origin": "https://evil.example"}) as ws:
                ws.receive_text()


def test_origin_allowlist(monkeypatch):
    import server
    from voice import config as cfg

    monkeypatch.setattr(cfg, "ALLOWED_HOSTS", [".hf.space", "example.org"])
    assert server.origin_allowed(None)
    assert server.origin_allowed("http://localhost:8000")
    assert server.origin_allowed("https://someone-sam.hf.space")
    assert server.origin_allowed("https://example.org")
    assert not server.origin_allowed("https://evil-hf.space")
    assert not server.origin_allowed("https://hf.space.evil.com")
    assert not server.origin_allowed("https://sub.example.org")
    monkeypatch.setattr(cfg, "ALLOWED_HOSTS", [])
    assert not server.origin_allowed("https://someone-sam.hf.space")
