"""Real-time voice counsellor server (FastAPI + WebSocket).

Run:   uvicorn server:app --host 127.0.0.1 --port 8000
Deploy: see DEPLOY.md (Docker / Hugging Face Spaces).
Demo UI without any models/keys:   set VOICE_FAKE=1 first.

Latency design
  * browser VAD (Silero, local wasm) ends the utterance -> raw PCM goes straight over the WebSocket
  * local faster-whisper (greedy decoding, no extra VAD pass)
  * LangGraph: regex safety + one local embedding + RAG, then Gemini streaming with thinking disabled
  * first sentence (or clause) goes to Piper TTS while Gemini is still writing; audio streams per sentence
  * barge-in: the browser stops playback instantly and the server cancels the turn
  * pauses mid-thought: if the user keeps talking before the bot has started speaking, both pieces are merged
"""
from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.websockets import WebSocketDisconnect

from voice import config as cfg
from voice import prompts
from voice.chunker import SentenceChunker
from voice.graph import build_graph, stream_turn
from voice.memory import MemoryStore
from voice.session import Session

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("voice.server")

# Windows registries sometimes map .js to text/plain, which browsers refuse for module/worklet scripts
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/octet-stream", ".onnx")

STATIC = cfg.ROOT / "static"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]"}


def origin_allowed(origin: str | None) -> bool:
    """Same-machine pages always; other sites only if listed in ALLOWED_HOSTS (".example.com" = any subdomain)."""
    if not origin:
        return True
    host = (urlparse(origin).hostname or "").lower()
    if host in LOCAL_HOSTS:
        return True
    for allowed in cfg.ALLOWED_HOSTS:
        if host == allowed.lstrip(".") or (allowed.startswith(".") and host.endswith(allowed)):
            return True
    return False
_USER_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_AUDIO_BYTES = 16000 * 2 * 60  # 60 s


@dataclass
class Components:
    stt: object
    tts: object
    llm: object
    knowledge: object
    memory: MemoryStore
    graph: object = None
    greeting: tuple[bytes, int, str] | None = None


def build_components() -> Components:
    if cfg.FAKE_MODE:
        from voice.fakes import FakeKnowledge, FakeLLM, FakeSTT, FakeTTS

        log.warning("VOICE_FAKE=1: running with fake STT/TTS/LLM (UI demo mode)")
        return Components(FakeSTT(), FakeTTS(), FakeLLM(), FakeKnowledge(), MemoryStore())
    from voice.knowledge import Knowledge
    from voice.llm import GeminiLLM
    from voice.stt import WhisperSTT
    from voice.tts import PiperTTS

    return Components(WhisperSTT(), PiperTTS(), GeminiLLM(), Knowledge(), MemoryStore())


async def load_components(c: Components) -> None:
    t0 = time.perf_counter()
    await asyncio.gather(
        asyncio.to_thread(c.stt.load),
        asyncio.to_thread(c.tts.load),
        asyncio.to_thread(c.knowledge.load),
        c.llm.warmup(),
    )
    c.graph = build_graph(c.llm, c.knowledge)
    text = prompts.GREETING.format(name=cfg.BOT_NAME)
    pcm, sr = await asyncio.to_thread(c.tts.synth, text)  # cached: greeting plays with zero latency
    c.greeting = (pcm, sr, text)
    log.info("All components ready in %.1fs", time.perf_counter() - t0)


class TurnCtx:
    def __init__(self, pcm: bytes | None = None, text: str = "", prefix: str = ""):
        self.pcm = pcm
        self.text = text
        self.prefix = prefix
        self.phase = "stt" if pcm is not None else "think"  # stt | think | speak
        self.user_text = ""
        self.audio_started = False
        self.committed = False
        self.sent_sentences: list[str] = []
        self.reply_parts: list[str] = []
        self.task: asyncio.Task | None = None
        self.t_start = time.perf_counter()


def create_app(components: Components | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        comps = components or build_components()
        await load_components(comps)
        app.state.components = comps
        yield

    app = FastAPI(lifespan=lifespan, title="Voice counsellor")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "voice.html", headers={"Cache-Control": "no-cache"})

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon():
        return Response(status_code=204)

    @app.get("/api/health")
    async def health():
        return JSONResponse({"status": "ok", "fake": cfg.FAKE_MODE, "model": cfg.GEMINI_MODEL})

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        if not origin_allowed(ws.headers.get("origin")):
            await ws.close(code=1008)
            return
        await ws.accept()
        comps: Components = app.state.components
        sess = Session()
        send_lock = asyncio.Lock()
        turn: TurnCtx | None = None
        closed = False

        async def jsend(obj: dict) -> None:
            if closed:
                return
            async with send_lock:
                await ws.send_text(json.dumps(obj))

        async def send_audio(pcm: bytes, sr: int, text: str, idx: int) -> None:
            if closed:
                return
            async with send_lock:  # header + payload must stay adjacent
                await ws.send_text(json.dumps({"type": "audio", "sr": sr, "text": text, "id": idx}))
                await ws.send_bytes(pcm)

        def commit_partial(ctx: TurnCtx) -> None:
            if ctx.audio_started and not ctx.committed and ctx.user_text:
                ctx.committed = True
                spoken = " ".join(ctx.sent_sentences).strip()
                sess.add_turn(ctx.user_text, (spoken + " …") if spoken else "")

        async def cancel_turn(ctx: TurnCtx) -> None:
            if ctx.task and not ctx.task.done():
                ctx.task.cancel()
                try:
                    await ctx.task
                except BaseException:  # noqa: BLE001
                    pass

        async def tts_worker(ctx: TurnCtx, q: asyncio.Queue, timing: dict) -> None:
            idx = 0
            while True:
                sentence = await q.get()
                if sentence is None:
                    return
                pcm, sr = await asyncio.to_thread(comps.tts.synth, sentence)
                if not pcm:
                    continue
                if not ctx.audio_started:
                    ctx.audio_started = True
                    ctx.phase = "speak"
                    timing["first_audio_ms"] = round((time.perf_counter() - ctx.t_start) * 1000)
                    await jsend({"type": "state", "value": "speaking"})
                idx += 1
                await send_audio(pcm, sr, sentence, idx)
                ctx.sent_sentences.append(sentence)

        async def run_turn(ctx: TurnCtx) -> None:
            timing: dict = {}
            try:
                if ctx.pcm is not None:
                    t = time.perf_counter()
                    heard = await asyncio.to_thread(comps.stt.transcribe, ctx.pcm)
                    timing["stt_ms"] = round((time.perf_counter() - t) * 1000)
                    ctx.phase = "think"
                else:
                    heard = ctx.text
                heard = (heard or "").strip()
                if not heard:
                    await jsend({"type": "state", "value": "listening"})
                    await jsend({"type": "turn_done", "empty": True})
                    return
                ctx.user_text = f"{ctx.prefix} {heard}".strip() if ctx.prefix else heard
                await jsend({"type": "transcript", "text": ctx.user_text})
                await jsend({"type": "state", "value": "thinking"})

                state_in = {
                    "user_text": ctx.user_text,
                    "history": list(sess.history),
                    "user_turns": sess.user_turns,
                    "prior_summary": sess.prior_summary,
                    "crisis_mode": sess.crisis_mode,
                }
                q: asyncio.Queue = asyncio.Queue()
                tts_task = asyncio.create_task(tts_worker(ctx, q, timing))
                chunker = SentenceChunker()
                try:
                    async for ev in stream_turn(comps.graph, state_in):
                        kind = ev.get("type")
                        if kind == "text":
                            ctx.reply_parts.append(ev["text"])
                            await jsend({"type": "reply_text", "text": ev["text"]})
                            for s in chunker.feed(ev["text"]):
                                await q.put(s)
                        elif kind == "emotion":
                            await jsend({"type": "emotion", "value": ev["value"]})
                        elif kind == "crisis":
                            sess.crisis_mode = True
                            await jsend({"type": "crisis", "lines": prompts.CRISIS_BANNER})
                        elif kind == "meta":
                            for k in ("stage", "risk", "retrieve_ms", "ttft_ms", "llm_error"):
                                if k in ev:
                                    timing[k] = ev[k]
                    for s in chunker.flush():
                        await q.put(s)
                    await q.put(None)
                    await tts_task
                except BaseException:
                    tts_task.cancel()
                    raise
                ctx.committed = True
                sess.add_turn(ctx.user_text, "".join(ctx.reply_parts).strip())
                timing["total_ms"] = round((time.perf_counter() - ctx.t_start) * 1000)
                await jsend({"type": "timing", **timing})
                await jsend({"type": "turn_done"})
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.exception("turn failed")
                await jsend({"type": "error", "message": str(exc)[:200]})
                await jsend({"type": "state", "value": "listening"})

        async def start_turn(pcm: bytes | None = None, text: str = "") -> None:
            nonlocal turn
            prefix = ""
            prev = turn
            if prev and prev.task and not prev.task.done():
                if prev.phase == "stt" and pcm is not None and prev.pcm is not None:
                    # user kept talking while we were still transcribing: join the audio
                    await cancel_turn(prev)
                    pcm = prev.pcm + b"\x00\x00" * 4800 + pcm
                    prefix = prev.prefix
                elif prev.phase == "think" and not prev.audio_started:
                    # the bot had not started speaking: treat both pieces as one thought
                    await cancel_turn(prev)
                    prefix = f"{prev.prefix} {prev.user_text}".strip()
                else:
                    await cancel_turn(prev)
                    commit_partial(prev)
            if not prefix:
                prefix = sess.take_merge_prefix()
            ctx = TurnCtx(pcm=pcm, text=text, prefix=prefix)
            turn = ctx
            ctx.task = asyncio.create_task(run_turn(ctx))

        async def on_interrupt() -> None:
            prev = turn
            if not prev or not prev.task or prev.task.done():
                return
            if prev.phase == "speak":
                await cancel_turn(prev)
                commit_partial(prev)
                await jsend({"type": "state", "value": "listening"})
            elif prev.phase == "think":
                await cancel_turn(prev)
                sess.merge_prefix = (f"{prev.prefix} {prev.user_text}".strip(), time.time())
                await jsend({"type": "state", "value": "listening"})

        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    data = msg["bytes"]
                    if 0 < len(data) <= MAX_AUDIO_BYTES:
                        await start_turn(pcm=data)
                    else:
                        await jsend({"type": "error", "message": "bad audio length"})
                    continue
                raw = msg.get("text")
                if not raw:
                    continue
                try:
                    data = json.loads(raw)
                except ValueError:
                    continue
                kind = data.get("type")
                if kind == "hello":
                    uid = str(data.get("user_id") or "")
                    sess.user_id = uid if _USER_ID.match(uid) else "anonymous"
                    sess.remember = bool(data.get("remember")) and sess.user_id != "anonymous"
                    if sess.remember:
                        sess.prior_summary = await asyncio.to_thread(comps.memory.get, sess.user_id)
                    await jsend({"type": "ready", "bot": cfg.BOT_NAME, "remembered": bool(sess.prior_summary)})
                elif kind == "start":
                    pcm, sr, text = comps.greeting
                    await jsend({"type": "state", "value": "speaking"})
                    await jsend({"type": "reply_text", "text": text})
                    await send_audio(pcm, sr, text, 0)
                    sess.history.append({"role": "assistant", "text": text})
                    await jsend({"type": "turn_done"})
                elif kind == "text":
                    text = str(data.get("text") or "").strip()[:2000]
                    if text:
                        await start_turn(text=text)
                elif kind == "interrupt":
                    await on_interrupt()
                elif kind == "set_remember":
                    sess.remember = bool(data.get("remember")) and sess.user_id != "anonymous"
                elif kind == "delete_memory":
                    await asyncio.to_thread(comps.memory.delete, sess.user_id)
                    sess.prior_summary = ""
                    await jsend({"type": "memory_deleted"})
        except WebSocketDisconnect:
            pass
        finally:
            closed = True
            if turn:
                await cancel_turn(turn)
                commit_partial(turn)
            if sess.remember and sess.user_turns >= 2:
                try:
                    summary = await asyncio.wait_for(comps.llm.summarize(sess.prior_summary, sess.transcript()), 25)
                    if summary:
                        await asyncio.to_thread(comps.memory.save, sess.user_id, summary)
                except Exception:  # noqa: BLE001
                    log.exception("could not save session summary")

    return app


app = create_app()
