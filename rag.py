"""Shared RAG core: load -> chunk -> embed/store -> search.

Backends
  chroma : ChromaDB + its default embedding model (all-MiniLM-L6-v2). Use this for the assignment.
  tfidf  : scikit-learn TF-IDF fallback so the code can run where ChromaDB cannot be installed.
Select with env RAG_BACKEND=chroma|tfidf|auto (default auto = chroma if importable).
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent
DOCS_DIR = ROOT / "cafe_docs"
DB_DIR = ROOT / ".chroma"
EXPECTED_DOCUMENTS = {
    "accessibility.txt", "allergies.txt", "faqs.txt", "hours.txt",
    "menu.txt", "prices.txt", "staff_policies.txt",
}


# ---------- 1. LOAD ----------
def load_documents() -> list[dict]:
    paths = sorted(DOCS_DIR.glob("*.txt"))
    actual = {path.name for path in paths}
    if actual != EXPECTED_DOCUMENTS:
        missing, extra = sorted(EXPECTED_DOCUMENTS - actual), sorted(actual - EXPECTED_DOCUMENTS)
        raise RuntimeError(f"Unexpected cafe document set; missing={missing}, extra={extra}")
    docs = []
    for p in paths:
        text = p.read_text(encoding="utf-8")
        title = next((l[2:].strip() for l in text.splitlines() if l.startswith("# ")), p.stem)
        docs.append({"source": p.name, "topic": p.stem, "title": title, "text": text})
    return docs


# ---------- 2. CHUNK ----------
def whole_document_chunks(doc: dict) -> list[dict]:
    """Baseline: one record per file."""
    return [{"id": f"{doc['topic']}::0", "text": doc["text"],
             "meta": {"source": doc["source"], "topic": doc["topic"], "section": "(whole document)"}}]


def section_chunks(doc: dict) -> list[dict]:
    """Improvement: one record per '## Section', with metadata (source, topic, section).
    The title and section name are prepended so each chunk is self-describing."""
    chunks, section, buf = [], "Overview", []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            chunks.append({
                "id": f"{doc['topic']}::{len(chunks)}",
                "text": f"{doc['title']} - {section}\n{body}",
                "meta": {"source": doc["source"], "topic": doc["topic"], "section": section},
            })

    for line in doc["text"].splitlines():
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            flush()
            buf.clear()
            section = line[3:].strip()
        else:
            buf.append(line)
    flush()
    return chunks


def build_chunks(mode: str) -> list[dict]:
    chunkers = {"chunked": section_chunks, "whole": whole_document_chunks}
    try:
        fn = chunkers[mode]
    except KeyError as exc:
        raise ValueError(f"Unknown chunking mode {mode!r}; choose from {sorted(chunkers)}") from exc
    return [c for d in load_documents() for c in fn(d)]


# ---------- 3. EMBED + STORE + 4. SEARCH ----------
class ChromaStore:
    backend = "chroma"
    min_score = float(os.getenv("MIN_SCORE", "0.30"))  # weak-match threshold; CALIBRATE with part_a (section 5)

    def __init__(self, chunks, collection):
        import chromadb
        DB_DIR.mkdir(exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(DB_DIR))
        try:
            self.client.delete_collection(collection)
        except chromadb.errors.NotFoundError:
            pass
        self.col = self.client.create_collection(collection, metadata={"hnsw:space": "cosine"})
        # chroma embeds `documents` with its default embedding function at add() time
        self.col.add(ids=[c["id"] for c in chunks],
                     documents=[c["text"] for c in chunks],
                     metadatas=[c["meta"] for c in chunks])

    def search(self, query, top_k=3, topic=None):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        count = self.col.count()
        if count == 0:
            return []
        params = {"query_texts": [query], "n_results": min(top_k, count)}
        if topic:
            params["where"] = {"topic": topic}
        res = self.col.query(**params)
        return [{"text": d, **m, "score": round(1 - dist, 4)}
                for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]


class TfidfStore:
    backend = "tfidf"
    min_score = float(os.getenv("MIN_SCORE", "0.08"))

    def __init__(self, chunks, collection=None):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.chunks = chunks
        self.vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2))
        self.matrix = self.vec.fit_transform([c["text"] for c in chunks])

    def search(self, query, top_k=3, topic=None):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        from sklearn.metrics.pairwise import linear_kernel
        scores = linear_kernel(self.vec.transform([query]), self.matrix).ravel()
        order = scores.argsort()[::-1]
        out = []
        for i in order:
            c = self.chunks[i]
            if topic and c["meta"]["topic"] != topic:
                continue
            out.append({"text": c["text"], **c["meta"], "score": round(float(scores[i]), 4)})
            if len(out) == top_k:
                break
        return out


_cache: dict = {}


def get_store(mode: str = "chunked", backend: str | None = None):
    backend = backend or os.getenv("RAG_BACKEND", "auto")
    if backend == "auto":
        try:
            import chromadb  # noqa: F401
            backend = "chroma"
        except ImportError:
            print("[rag] chromadb not installed -> using TF-IDF fallback", file=sys.stderr)
            backend = "tfidf"
    if backend not in ("chroma", "tfidf"):
        raise ValueError(f"Unknown RAG backend {backend!r}; choose from 'chroma' or 'tfidf'")
    key = (mode, backend)
    if key not in _cache:
        chunks = build_chunks(mode)
        cls = ChromaStore if backend == "chroma" else TfidfStore
        _cache[key] = cls(chunks, collection=f"kettle_{mode}")
    return _cache[key]


def keyword_search(query: str, mode: str = "chunked") -> list[dict]:
    """Exact keyword baseline: chunks that contain EVERY word of the query (case-insensitive)."""
    words = [w.lower() for w in query.split()]
    if not words:
        raise ValueError("query must contain at least one word")
    return [{**c["meta"], "text": c["text"]} for c in build_chunks(mode)
            if all(w in c["text"].lower() for w in words)]
