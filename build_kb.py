"""Build the local knowledge base (ChromaDB) from knowledge/cards/*.md and the PDFs in Data/.

    python build_kb.py                 # build / update
    python build_kb.py --rebuild       # start from scratch
    python build_kb.py --exclude "The-Sexual-Relationship.pdf" --exclude pandemic_manual_aug09.pdf

Technique cards are small and precise (kind=card); PDFs are chunked into ~200-word passages (kind=book).
At answer time two cards and one book passage are retrieved per turn.
Only use documents you are licensed to use; textbooks are for private research use.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

from voice import config as cfg

COLLECTION = "counselling_kb"


def chunk_words(text: str, size: int = 200, overlap: int = 40) -> list[str]:
    words = text.split()
    out, i = [], 0
    while i < len(words):
        out.append(" ".join(words[i : i + size]))
        if i + size >= len(words):
            break
        i += size - overlap
    return out


def load_cards() -> list[tuple[str, str, dict]]:
    items = []
    for path in sorted(cfg.CARDS_DIR.glob("*.md")):
        text = re.sub(r"<!--.*?-->", "", path.read_text(encoding="utf-8"), flags=re.S)
        for block in re.split(r"(?m)^## ", text)[1:]:
            title, _, body = block.partition("\n")
            tags = ""
            lines = []
            for line in body.strip().splitlines():
                if line.lower().startswith("tags:"):
                    tags = line.split(":", 1)[1].strip()
                else:
                    lines.append(line)
            content = f"{title.strip()}. " + " ".join(l.strip() for l in lines if l.strip())
            items.append((f"card-{path.stem}-{len(items)}", content, {"kind": "card", "source": title.strip(), "tags": tags}))
    return items


def load_pdfs(exclude: set[str]) -> list[tuple[str, str, dict]]:
    from pypdf import PdfReader

    items = []
    for pdf in sorted(cfg.DATA_DIR.glob("*.pdf")):
        if pdf.name in exclude:
            print(f"  skip   {pdf.name}")
            continue
        t0 = time.time()
        try:
            reader = PdfReader(str(pdf))
            text = " ".join((page.extract_text() or "") for page in reader.pages)
        except Exception as exc:  # noqa: BLE001
            print(f"  FAILED {pdf.name}: {exc}")
            continue
        text = re.sub(r"\s+", " ", text)
        chunks = [c for c in chunk_words(text) if len(re.findall(r"[A-Za-z]", c)) > 400]
        for n, chunk in enumerate(chunks):
            items.append((f"book-{pdf.stem}-{n}", chunk, {"kind": "book", "source": pdf.name}))
        print(f"  {len(chunks):5d} chunks  {pdf.name}  ({time.time() - t0:.1f}s)")
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--exclude", action="append", default=[], help="PDF file name to skip (repeatable)")
    ap.add_argument("--no-pdfs", action="store_true", help="index only the technique cards")
    args = ap.parse_args()

    import chromadb
    from sentence_transformers import SentenceTransformer

    client = chromadb.PersistentClient(path=str(cfg.KB_DIR))
    if args.rebuild:
        try:
            client.delete_collection(COLLECTION)
        except Exception:  # noqa: BLE001
            pass
    collection = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    print("Reading cards...")
    items = load_cards()
    print(f"  {len(items)} cards")
    if not args.no_pdfs:
        print("Reading PDFs...")
        items += load_pdfs(set(args.exclude))

    print(f"Embedding {len(items)} items with {cfg.EMBED_MODEL} ...")
    model = SentenceTransformer(cfg.EMBED_MODEL)
    batch = 128
    for i in range(0, len(items), batch):
        part = items[i : i + batch]
        vecs = model.encode([p[1] for p in part], normalize_embeddings=True, show_progress_bar=False)
        collection.upsert(
            ids=[p[0] for p in part],
            documents=[p[1] for p in part],
            metadatas=[p[2] for p in part],
            embeddings=vecs.tolist(),
        )
        print(f"  {min(i + batch, len(items))}/{len(items)}", end="\r")
    print(f"\nDone. Collection '{COLLECTION}' now has {collection.count()} items at {cfg.KB_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
