"""
Compare how follow-up questions are turned into retrieval queries.

    python -m app.evaluation.followup_eval \
        --dataset eval/followups.json --papers-dir data/papers

Strategies:
  question_only   the follow-up as typed ("What are the weights?")
  concat_history  old behaviour: last 6 messages + question
  rewritten       LLM rewrites it into a standalone question

Rewrites are cached in eval/rewrite_cache.json so repeat runs are free
and reproducible.
"""

import argparse
import hashlib
import json
import os
from collections import defaultdict

from app.evaluation.metrics import aggregate, markdown_table, mean, score_question
from app.evaluation.passage_match import covered_evidence
from app.generation.query_rewriter import (
    REWRITE_MODEL, build_concat_query, condense_question
)

STRATEGIES = ("question_only", "concat_history", "rewritten")
MAX_K = 10


def cache_key(item, model):
    raw = json.dumps([item["history"], item["question"], model],
                     sort_keys=True)
    return hashlib.sha1(raw.encode()).hexdigest()


def build_queries(item, groq_client, cache, model):
    key = cache_key(item, model)
    if key not in cache:
        cache[key] = condense_question(
            item["question"], item["history"], groq_client, model=model
        )
    return {
        "question_only": item["question"],
        "concat_history": build_concat_query(item["question"], item["history"]),
        "rewritten": cache[key],
    }


def run(dataset, retrievers_by_paper, groq_client, cache, model, ks, threshold):
    per_strategy = {s: [] for s in STRATEGIES}
    detail = []
    for item in dataset:
        retriever = retrievers_by_paper[item["paper"]]
        queries = build_queries(item, groq_client, cache, model)
        row = {"id": item["id"], "kind": item.get("followup_kind", "follow_up"),
               "question": item["question"], "rewritten": queries["rewritten"],
               "first_rank": {}}
        for name in STRATEGIES:
            docs = retriever.invoke(queries[name])[:MAX_K]
            covered = [covered_evidence(d.page_content, item["evidence"], threshold)
                       for d in docs]
            sc = score_question(covered, len(item["evidence"]), ks)
            sc["kind"] = row["kind"]
            per_strategy[name].append(sc)
            row["first_rank"][name] = sc["first_rank"]
        detail.append(row)
    return per_strategy, detail


def by_kind_table(per_strategy, ks):
    k = 1 if 1 in ks else ks[0]
    lines = [f"| Case type | n | " + " | ".join(f"{s} Hit@{k}" for s in STRATEGIES) + " |",
             "|---|---|" + "---|" * len(STRATEGIES)]
    for kind in sorted({q["kind"] for q in per_strategy[STRATEGIES[0]]}):
        cells, n = [], 0
        for s in STRATEGIES:
            qs = [q for q in per_strategy[s] if q["kind"] == kind]
            n = len(qs)
            cells.append(f"{mean(q['hit'][k] for q in qs) * 100:.0f}%")
        lines.append(f"| {kind} | {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="eval/followups.json")
    ap.add_argument("--papers-dir", default="data/papers")
    ap.add_argument("--cache-dir", default="vectorstore/eval")
    ap.add_argument("--rewrite-cache", default="eval/rewrite_cache.json")
    ap.add_argument("--model", default=REWRITE_MODEL)
    ap.add_argument("--retriever", default="hybrid",
                    choices=["faiss", "bm25", "hybrid"])
    ap.add_argument("--no-visuals", action="store_true",
                    help="Text-only index (no vision calls)")
    ap.add_argument("--allow-partial", action="store_true",
                    help="Cache the index even if some figure pages failed")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--out", default="eval/followup_results")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv()
    from app.evaluation.run_eval import get_vector_store, make_retrievers
    from app.generation.llm import create_groq_client
    from app.retrieval.embeddings import create_embedding_model

    with open(args.dataset, encoding="utf-8") as f:
        dataset = json.load(f)
    cache = {}
    if os.path.exists(args.rewrite_cache):
        with open(args.rewrite_cache, encoding="utf-8") as f:
            cache = json.load(f)

    embeddings = create_embedding_model()
    retrievers = {}
    for paper in {d["paper"] for d in dataset}:
        store = get_vector_store(os.path.join(args.papers_dir, paper),
                                 args.cache_dir, not args.no_visuals, embeddings,
                                 args.allow_partial)
        retrievers[paper] = make_retrievers(store)[args.retriever]

    per_strategy, detail = run(dataset, retrievers, create_groq_client(),
                               cache, args.model, args.ks, args.threshold)

    with open(args.rewrite_cache, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)

    names = [f"Hit@{k}" for k in args.ks] + ["MRR"]
    agg = {s: aggregate(q, args.ks) for s, q in per_strategy.items()}
    report = [
        f"# Follow-up retrieval ({args.retriever}, rewrite model: {args.model})",
        f"{len(dataset)} multi-turn cases. Mean (95% bootstrap CI).", "",
        markdown_table(agg, names), "", "## By case type", "",
        by_kind_table(per_strategy, args.ks), "", "## Rewrites", "",
        "| Follow-up | Rewritten query |", "|---|---|",
        *[f"| {d['question']} | {d['rewritten']} |" for d in detail],
    ]
    text = "\n".join(report)
    print("\n" + text)
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(detail, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
