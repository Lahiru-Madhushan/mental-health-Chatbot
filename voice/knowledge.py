"""Local RAG: multilingual MiniLM embeddings + ChromaDB. One embedding per user turn is reused for
retrieval and for the embedding-based risk hint."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from . import config as cfg
from .safety import EMBED_ELEVATED_THRESHOLD, RISK_EXEMPLARS

log = logging.getLogger("voice.knowledge")
MAX_CARD_CHARS = 600


@dataclass
class Analysis:
    cards: list[str] = field(default_factory=list)
    embed_risk: float = 0.0


class Knowledge:
    def __init__(self) -> None:
        self.model = None
        self.collection = None
        self._risk_vecs = None

    def load(self) -> None:
        from sentence_transformers import SentenceTransformer

        t0 = time.perf_counter()
        self.model = SentenceTransformer(cfg.EMBED_MODEL)
        self._risk_vecs = self.model.encode(RISK_EXEMPLARS, normalize_embeddings=True)
        try:
            import chromadb

            client = chromadb.PersistentClient(path=str(cfg.KB_DIR))
            self.collection = client.get_collection("counselling_kb")
            log.info("Knowledge base: %d chunks", self.collection.count())
        except Exception as exc:  # noqa: BLE001
            log.warning("No knowledge base yet (%s). Run `python build_kb.py`. Continuing without RAG.", exc)
            self.collection = None
        self.analyze("warm up the embedding model")
        log.info("Knowledge ready in %.1fs", time.perf_counter() - t0)

    def embed(self, text: str) -> np.ndarray:
        return self.model.encode([text], normalize_embeddings=True)[0]

    def _query(self, vec: np.ndarray, kind: str, n: int) -> list[str]:
        res = self.collection.query(
            query_embeddings=[vec.tolist()], n_results=n, where={"kind": kind}, include=["documents", "distances"]
        )
        docs = res["documents"][0]
        dists = res["distances"][0]
        # cosine distance: lower is closer
        return [d[:MAX_CARD_CHARS] for d, dist in zip(docs, dists) if dist <= 0.75]

    def analyze(self, text: str) -> Analysis:
        vec = self.embed(text)
        risk = float(np.max(self._risk_vecs @ vec)) if self._risk_vecs is not None else 0.0
        cards: list[str] = []
        if self.collection is not None:
            try:
                cards = self._query(vec, "card", 2) + self._query(vec, "book", 1)
            except Exception as exc:  # noqa: BLE001
                log.warning("retrieval failed: %s", exc)
        return Analysis(cards=cards, embed_risk=risk)

    @staticmethod
    def risk_is_elevated(a: Analysis) -> bool:
        return a.embed_risk >= EMBED_ELEVATED_THRESHOLD
