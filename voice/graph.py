"""The per-turn LangGraph.

    understand ──high risk──► crisis ─────────────► END
        │
        └─────────────────► retrieve ──► respond ──► END

`understand` (regex safety + stage) and `retrieve` (one local embedding, RAG) are millisecond-scale and
local; `respond` pushes Gemini tokens out through a per-run event channel (`stream_turn`) so the server can
start TTS on the first sentence while the model is still writing. (LangGraph's built-in stream writer
does not work inside async nodes on Python < 3.11, so an explicit channel is used instead.)
Events: meta | emotion | text | crisis
"""
from __future__ import annotations

import asyncio
import logging
import time
import contextlib
from typing import AsyncIterator, TypedDict

from langgraph.graph import END, START, StateGraph
from langchain_core.runnables import RunnableConfig

from . import config as cfg
from . import prompts, safety
from .chunker import EmotionTagParser
from .llm import LLMError
from .session import decide_stage, is_filler

log = logging.getLogger("voice.graph")


class TurnState(TypedDict, total=False):
    user_text: str
    history: list
    user_turns: int
    prior_summary: str
    crisis_mode: bool
    stage: str
    risk: str
    cards: list
    reply: str


def build_graph(llm, knowledge):
    async def understand(state: TurnState, config: RunnableConfig) -> dict:
        writer = config['configurable']['emit']
        text = state["user_text"]
        assessment = safety.assess_text(text)
        stage = decide_stage(state.get("user_turns", 0), text)
        writer({"type": "meta", "stage": stage, "risk": assessment.level, "reason": assessment.reason})
        return {"risk": assessment.level, "stage": stage, "cards": []}

    def route(state: TurnState) -> str:
        return "crisis" if state["risk"] == "high" else "retrieve"

    async def crisis(state: TurnState, config: RunnableConfig) -> dict:
        writer = config['configurable']['emit']
        writer({"type": "crisis"})
        parser = EmotionTagParser()
        emotion, text = parser.feed(prompts.CRISIS_REPLY)
        writer({"type": "emotion", "value": emotion or "concern"})
        writer({"type": "text", "text": text})
        return {"reply": text}

    async def retrieve(state: TurnState, config: RunnableConfig) -> dict:
        writer = config['configurable']['emit']
        text = state["user_text"]
        if knowledge is None or is_filler(text):
            return {"cards": []}
        t0 = time.perf_counter()
        analysis = await asyncio.to_thread(knowledge.analyze, text)
        risk = state["risk"]
        if risk == "none" and knowledge.risk_is_elevated(analysis):
            risk = "elevated"
            writer({"type": "meta", "risk": risk, "reason": f"embedding {analysis.embed_risk:.2f}"})
        writer({"type": "meta", "retrieve_ms": round((time.perf_counter() - t0) * 1000)})
        return {"cards": analysis.cards, "risk": risk}

    async def respond(state: TurnState, config: RunnableConfig) -> dict:
        writer = config['configurable']['emit']
        system = prompts.build_system(
            name=cfg.BOT_NAME,
            stage=state["stage"],
            risk=state["risk"],
            crisis_mode=state.get("crisis_mode", False),
            prior_summary=state.get("prior_summary", ""),
            cards=state.get("cards") or [],
        )
        parser = EmotionTagParser()
        parts: list[str] = []
        t0 = time.perf_counter()
        first = True

        def emit(emotion: str | None, text: str) -> None:
            nonlocal first
            if emotion:
                writer({"type": "emotion", "value": emotion})
            if text:
                if first:
                    first = False
                    writer({"type": "meta", "ttft_ms": round((time.perf_counter() - t0) * 1000)})
                parts.append(text)
                writer({"type": "text", "text": text})

        try:
            async for piece in llm.stream(system, state.get("history", []), state["user_text"]):
                emit(*parser.feed(piece))
            tail = parser.finish()
            if tail:
                emit(None, tail)
        except LLMError as exc:
            log.error("LLM failed: %s", exc)
            if not parts:
                parser = EmotionTagParser()
                emotion, text = parser.feed(prompts.FALLBACK_REPLY)
                emit(emotion, text)
            writer({"type": "meta", "llm_error": str(exc)[:200]})
        return {"reply": "".join(parts)}

    graph = StateGraph(TurnState)
    graph.add_node("understand", understand)
    graph.add_node("crisis", crisis)
    graph.add_node("retrieve", retrieve)
    graph.add_node("respond", respond)
    graph.add_edge(START, "understand")
    graph.add_conditional_edges("understand", route, {"crisis": "crisis", "retrieve": "retrieve"})
    graph.add_edge("retrieve", "respond")
    graph.add_edge("respond", END)
    graph.add_edge("crisis", END)
    return graph.compile()


_DONE = object()


async def stream_turn(graph, state: dict) -> AsyncIterator[dict]:
    """Run the graph and yield its events as they are produced (cancellation-safe)."""
    queue: asyncio.Queue = asyncio.Queue()

    async def runner() -> None:
        try:
            await graph.ainvoke(state, config={"configurable": {"emit": queue.put_nowait}})
        finally:
            queue.put_nowait(_DONE)

    task = asyncio.create_task(runner())
    try:
        while True:
            event = await queue.get()
            if event is _DONE:
                break
            yield event
        await task  # surface exceptions
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
