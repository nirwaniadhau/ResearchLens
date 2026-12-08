"""
Is each figure-only fact present in the index at all?

    python -m app.evaluation.coverage_check

Separates two failure modes of a miss in run_eval:
  * not indexed  - no chunk states the fact (parser/vision model missed it)
  * ranked low   - some chunk states it, retrieval just did not surface it
Uses the cached indexes built by run_eval; makes no API calls.
"""

import argparse
import json
import os

from app.evaluation.passage_match import contains_terms


def find_hits(chunks, terms):
    """Sorted (page, in_visual_block) for every chunk containing all terms."""
    hits = set()
    for doc in chunks:
        if contains_terms(doc.page_content, terms):
            hits.add((doc.metadata.get("page"),
                      "[VISUAL ANALYSIS]" in doc.page_content))
    return sorted(hits, key=lambda h: (h[0] is None, h[0]))


def describe(hits):
    if not hits:
        return "NOT IN INDEX"
    return ", ".join(f"p{p}{' (visual)' if v else ' (text)'}" for p, v in hits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="eval/visual_questions.json")
    ap.add_argument("--cache-dir", default="vectorstore/eval")
    args = ap.parse_args()

    from app.retrieval.embeddings import create_embedding_model
    from app.retrieval.faiss_store import load_faiss_store

    with open(args.dataset, encoding="utf-8") as f:
        dataset = [d for d in json.load(f) if d.get("must_contain")]
    embeddings = create_embedding_model()

    chunks = {}
    for variant in ("text", "mm"):
        for paper in {d["paper"] for d in dataset}:
            stem = os.path.splitext(paper)[0]
            store = load_faiss_store(
                os.path.join(args.cache_dir, f"{stem}_{variant}"), embeddings)
            chunks[(paper, variant)] = (
                list(store.docstore._dict.values()) if store else None)

    print("| id | question | text-only index | text + visuals index |")
    print("|---|---|---|---|")
    totals = {"text": 0, "mm": 0}
    for d in dataset:
        row = []
        for variant in ("text", "mm"):
            c = chunks[(d["paper"], variant)]
            if c is None:
                row.append("(index not cached)")
                continue
            hits = find_hits(c, d["must_contain"])
            totals[variant] += bool(hits)
            row.append(describe(hits))
        print(f"| {d['id']} | {d['question'][:60]}... | {row[0]} | {row[1]} |")
    print(f"\nFacts present in index: text-only {totals['text']}/{len(dataset)}, "
          f"text + visuals {totals['mm']}/{len(dataset)}")


if __name__ == "__main__":
    main()
