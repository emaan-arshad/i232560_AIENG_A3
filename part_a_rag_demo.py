"""PART A: RAG pipeline walkthrough + retrieval experiment.
  1 load -> chunk -> embed -> store     2 five+ test queries (with relevance check)
  3 semantic vs keyword                 4 improvement experiment (whole-doc vs section chunks, k)
  5 score calibration for the 'no answer' guard (used in Part C)
Usage: python part_a_rag_demo.py [--backend chroma|tfidf]"""
import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default=os.getenv("RAG_BACKEND", "auto"))
a = ap.parse_args()
os.environ["RAG_BACKEND"] = a.backend
import rag  # noqa: E402

# (question, phrase that MUST appear in a correct retrieved passage)
GOLD = [
    ("Can I bring my dog?", "leash"),
    ("What time do you open on Sunday?", "Sunday 9:00 AM"),
    ("How much is a flat white?", "Flat White $4.20"),
    ("Which dishes are vegan?", "Vegan: Overnight Oats"),
    ("Is there a step-free entrance for wheelchairs?", "Step-free entrance"),
    ("Does the almond croissant contain nuts?", "Almond Croissant: tree nuts"),
    ("Do you have wifi?", "Free Wi-Fi"),
    ("Where can someone with pet allergies sit?", "animal-free"),
    ("Can I reserve a table for a big group?", "parties of six or more"),
    ("What happens to the patio when it rains?", "heavy rain"),
    ("Is there something for children to eat?", "Mini Cheese Toastie"),
    ("Which items are gluten free?", "Gluten-free: Tomato Basil Soup"),
]
OUT_OF_SCOPE = ["Do you offer catering for weddings?", "Do you sell gift cards?", "Is there a swimming pool?"]


def hit(results, phrase):
    return any(phrase.lower() in r["text"].lower() for r in results)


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
head("2. TEST QUESTIONS (top_k=3)  -> retrieved chunks + relevance check")
for q, phrase in GOLD[:6]:
    res = store.search(q, 3)
    print(f"\nQ: {q}")
    for i, r in enumerate(res, 1):
        print(f"  {i}. {r['source']} § {r['section']}  score={r['score']}")
    print(f"  relevant? {'YES' if hit(res, phrase) else 'NO'}  (looking for {phrase!r})")

# ---- 3. semantic vs keyword --------------------------------------------------
head("3. SEMANTIC vs EXACT-KEYWORD SEARCH")
for q in ["somewhere to sit with my furry friend", "is it okay to bring a puppy", "can I use a wheelchair"]:
    kw = rag.keyword_search(q)
    sem = store.search(q, 2)
    print(f"\nQ: {q!r}\n  keyword (all words must appear): {len(kw)} match(es)")
    print("  semantic:", [f"{r['source']} § {r['section']} ({r['score']})" for r in sem])
if store.backend == "tfidf":
    print("\n[note] TF-IDF is still lexical - run with --backend chroma to see true semantic matching "
          "(e.g. 'furry friend' -> dog policy).")

# ---- 4. improvement experiment ----------------------------------------------
head("4. IMPROVEMENT: whole-document records vs section chunks + metadata, and top_k")
print(f"{'config':32} {'hit@k':>7} {'avg chars':>10} {'hits per 1k chars':>18}")
for mode, k in [("whole", 1), ("whole", 3), ("chunked", 1), ("chunked", 3), ("chunked", 5)]:
    st = rag.get_store(mode)
    hits, chars = 0, 0
    for q, phrase in GOLD:
        res = st.search(q, k)
        hits += hit(res, phrase)
        chars += sum(len(r["text"]) for r in res)
    n = len(GOLD)
    avg = chars / n
    print(f"{mode + ' docs, k=' + str(k):32} {hits}/{n:<5} {avg:10.0f} {(hits / n) / (avg / 1000):18.2f}")
print("\nMetadata filter example (topic='faqs'):")
for r in store.search("pets", 3, topic="faqs"):
    print(f"  {r['source']} § {r['section']} ({r['score']})")

# ---- 5. calibration ----------------------------------------------------------
head("5. CALIBRATE THE 'NOT IN DOCS' THRESHOLD (best score per query)")
inn = [max(r["score"] for r in store.search(q, 3)) for q, _ in GOLD]
out = [(q, max(r["score"] for r in store.search(q, 3))) for q in OUT_OF_SCOPE]
print(f"in-scope  best scores: min={min(inn):.3f}  max={max(inn):.3f}")
for q, s in out:
    print(f"out-scope best score: {s:.3f}  <- {q}")
print(f"current MIN_SCORE = {store.min_score}. Pick a value between the out-of-scope scores and the in-scope minimum,\n"
      "and set it with e.g.  export MIN_SCORE=0.35  (overlap means a score guard alone is not enough -> keep the strict prompt too).")
