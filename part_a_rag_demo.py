"""PART A: RAG pipeline walkthrough + retrieval experiment.
  1 load -> chunk -> embed -> store     2 five+ test queries (with relevance check)
  3 semantic vs keyword                 4 improvement experiment (whole-doc vs section chunks, k)
  5 score calibration for the 'no answer' guard (used in Part C)
Usage: python part_a_rag_demo.py [--backend chroma|tfidf]"""
import argparse
import os

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default=os.getenv("RAG_BACKEND", "auto"))
a = ap.parse_args()
os.environ["RAG_BACKEND"] = a.backend
import rag  # noqa: E402
from evaluation_questions import (  # noqa: E402
    RAG_QUESTIONS,
    SEMANTIC_QUERIES,
    UNSUPPORTED_QUESTIONS,
)

def is_relevant(results, case):
    return any(
        result["source"] in case.sources
        and case.evidence.lower() in result["text"].lower()
        for result in results
    )


def head(t):
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


# ---- 1. pipeline -------------------------------------------------------------
head("1. LOAD -> CHUNK -> EMBED -> STORE")
docs = rag.load_documents()
chunks = rag.build_chunks("chunked")
print(f"loaded {len(docs)} documents: {[d['source'] for d in docs]}")
print(f"chunked into {len(chunks)} section-level chunks. Example chunk:")
print(f"  id={chunks[0]['id']}  meta={chunks[0]['meta']}\n  text={chunks[0]['text'][:120]!r}...")
store = rag.get_store("chunked")
print(f"stored in backend: {store.backend}" + (f"  (persisted in {rag.DB_DIR})" if store.backend == 'chroma' else ""))

# ---- 2. test queries ---------------------------------------------------------
head("2. VERIFIED TEST QUESTIONS (top_k=3)  -> retrieved chunks + relevance check")
for case in RAG_QUESTIONS:
    res = store.search(case.question, 3)
    print(f"\nQ: {case.question}")
    for i, r in enumerate(res, 1):
        print(f"  {i}. {r['source']} § {r['section']}  score={r['score']}")
    print(f"  relevant? {'YES' if is_relevant(res, case) else 'NO'}  (expected: {case.expected_answer})")

# ---- 3. semantic vs keyword --------------------------------------------------
head("3. SEMANTIC vs EXACT-KEYWORD SEARCH")
for case in SEMANTIC_QUERIES:
    kw = rag.keyword_search(case.question)
    sem = store.search(case.question, 2)
    print(f"\nQ: {case.question!r}\n  keyword (all words must appear): {len(kw)} match(es)")
    print("  semantic:", [f"{r['source']} § {r['section']} ({r['score']})" for r in sem])
    print(f"  relevant? {'YES' if is_relevant(sem, case) else 'NO'}  (expected: {case.expected_answer})")
if store.backend == "tfidf":
    print("\n[note] TF-IDF is still lexical; run with --backend chroma for semantic matching.")

# ---- 4. improvement experiment ----------------------------------------------
head("4. IMPROVEMENT: whole-document records vs section chunks + metadata, and top_k")
print(f"{'config':32} {'hit@k':>7} {'avg chars':>10} {'avg top score':>15} {'hits per 1k chars':>18}")
for mode, k in [("whole", 1), ("whole", 3), ("chunked", 1), ("chunked", 3), ("chunked", 5)]:
    st = rag.get_store(mode)
    hits, chars, scores = 0, 0, []
    for case in RAG_QUESTIONS:
        res = st.search(case.question, k)
        hits += is_relevant(res, case)
        chars += sum(len(r["text"]) for r in res)
        if res:
            scores.append(res[0]["score"])
    n = len(RAG_QUESTIONS)
    avg = chars / n
    avg_score = sum(scores) / len(scores) if scores else 0
    print(f"{mode + ' docs, k=' + str(k):32} {hits}/{n:<5} {avg:10.0f} {avg_score:15.3f} "
          f"{(hits / n) / (avg / 1000):18.2f}")
print("\nMetadata filter example (topic='faqs'):")
for r in store.search("pets", 3, topic="faqs"):
    print(f"  {r['source']} § {r['section']} ({r['score']})")

# ---- 5. calibration ----------------------------------------------------------
head("5. CALIBRATE THE 'NOT IN DOCS' THRESHOLD (best score per query)")
inn = [(case, max((r["score"] for r in store.search(case.question, 3)), default=0.0))
       for case in RAG_QUESTIONS]
out = [(case, max((r["score"] for r in store.search(case.question, 3)), default=0.0))
       for case in UNSUPPORTED_QUESTIONS]
print(f"in-scope  best scores: min={min(score for _, score in inn):.3f}  "
      f"max={max(score for _, score in inn):.3f}")
for case, score in out:
    print(f"out-scope best score: {score:.3f}  <- {case.question}")
in_scope_floor = min(score for _, score in inn)
out_scope_ceiling = max(score for _, score in out)
if out_scope_ceiling >= in_scope_floor:
    print("The in-scope and unsupported score ranges overlap; no single MIN_SCORE separates these test sets.")
else:
    print(f"A candidate threshold lies between {out_scope_ceiling:.3f} and {in_scope_floor:.3f}; "
          "validate it on additional questions before adopting it.")
print(f"Current MIN_SCORE = {store.min_score}. Treat this score as a warning signal, not proof of answer coverage; "
      "the strict answer prompt must also check that retrieved text supports the requested fact.")
