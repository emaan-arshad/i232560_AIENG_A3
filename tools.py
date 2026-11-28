"""Plain Python tool functions. These do the REAL work (retrieval).
MCP (raw or SDK) only wraps them so that any client can discover and call them."""
from __future__ import annotations
import json
from rag import get_store, load_documents


def _topics() -> dict[str, dict]:
    return {d["topic"]: d for d in load_documents()}


def search_cafe_docs(query: str, top_k: int = 3, topic: str | None = None) -> str:
    """Semantic search over The Wandering Kettle's documents. Returns the top_k most relevant
    passages with source file, section and similarity score. Optional `topic` restricts the search
    to one document (see list_topics)."""
    top_k = max(1, min(int(top_k), 8))
    if topic and topic not in _topics():
        raise ValueError(f"Unknown topic '{topic}'. Valid topics: {sorted(_topics())}")
    store = get_store("chunked")
    hits = store.search(query, top_k, topic)
    best = max((h["score"] for h in hits), default=0.0)
    payload = {
        "query": query, "topic_filter": topic, "top_k": top_k,
        "results": [{"source": h["source"], "section": h["section"], "score": h["score"], "text": h["text"]}
                    for h in hits],
    }
    if best < store.min_score:   # application-level safeguard (Part C, item 15)
        payload["confidence_note"] = ("LOW CONFIDENCE: no passage matched the query well. "
                                      "The answer is probably NOT in the documents.")
    return json.dumps(payload, indent=2)


def list_topics() -> str:
    """List the available document topics (one per source file) with their section headings."""
    out = []
    for topic, d in _topics().items():
        sections = [l[3:].strip() for l in d["text"].splitlines() if l.startswith("## ")]
        out.append({"topic": topic, "title": d["title"], "sections": sections})
    return json.dumps(out, indent=2)


def get_document(topic: str) -> str:
    """Return the full text of one document by topic name (e.g. 'faqs', 'menu', 'allergies')."""
    docs = _topics()
    if topic not in docs:
        raise ValueError(f"Unknown topic '{topic}'. Valid topics: {sorted(docs)}")
    return docs[topic]["text"]


# Hand-written JSON Schemas for the RAW JSON-RPC server (the SDK derives these from type hints).
TOOL_SPECS = [
    {"name": "search_cafe_docs", "description": search_cafe_docs.__doc__.strip(),
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string", "description": "Natural-language search query"},
         "top_k": {"type": "integer", "description": "Number of passages to return (1-8, default 3)"},
         "topic": {"type": "string", "description": "Optional document topic filter"}},
         "required": ["query"]}},
    {"name": "list_topics", "description": list_topics.__doc__.strip(),
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "get_document", "description": get_document.__doc__.strip(),
     "inputSchema": {"type": "object", "properties": {
         "topic": {"type": "string", "description": "Document topic name"}}, "required": ["topic"]}},
]
DISPATCH = {"search_cafe_docs": search_cafe_docs, "list_topics": list_topics, "get_document": get_document}
