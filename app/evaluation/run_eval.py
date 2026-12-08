"""
Run the retrieval evaluation across papers and strategies.

    python -m app.evaluation.run_eval \
        --dataset eval/dataset.json --papers-dir data/papers

Dataset format (list of objects):
    {
      "id": "p1-03",
      "paper": "attention.pdf",              # file inside --papers-dir
      "question": "...",
      "ground_truth": "...",                 # short reference answer
      "evidence": ["verbatim sentence from the paper", ...],
      "question_type": "numerical",          # conceptual / numerical / method / ...
      "answerable": true
    }
Legacy questions with only "relevant_pages" still work (page-level).
Unanswerable questions are skipped for retrieval metrics.
"""

import argparse
import json
import os
import time
from collections import defaultdict

from app.evaluation.metrics import (
    aggregate, bootstrap_ci, markdown_table, mean, score_question
)
from app.evaluation.passage_match import contains_terms, covered_evidence

MAX_K = 10
DEFAULT_STRATEGIES = ("faiss", "bm25", "hybrid")


def load_dataset(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def covered_sets(docs, item, threshold):
    """Per-rank sets of covered evidence indices (or relevant pages)."""
    terms = item.get("must_contain")
    if terms:  # fact-level: the chunk must state the figure-only facts
        return [{0} if contains_terms(d.page_content, terms) else set()
                for d in docs], 1
    evidence = item.get("evidence")
    if evidence:
        return [covered_evidence(d.page_content, evidence, threshold)
                for d in docs], len(evidence)
    pages = list(item.get("relevant_pages", []))  # legacy, page-level
    return [
        {pages.index(d.metadata.get("page"))}
        if d.metadata.get("page") in pages else set()
        for d in docs
    ], len(pages)


def get_vector_store(paper_path, cache_dir, use_visuals, embeddings,
                     allow_partial=False):
    """
    Build (or load from cache) the FAISS index for one paper.

    A multimodal ("mm") index is only cached if every figure page was
    analysed; otherwise a "text + visuals" run would silently be a
    text-only run. Pass allow_partial=True to cache anyway.
    """
    from app.pipeline import build_index
    from app.retrieval.faiss_store import (
        load_faiss_store, save_faiss_store
    )

    stem = os.path.splitext(os.path.basename(paper_path))[0]
    variant = "mm" if use_visuals else "text"
    path = os.path.join(cache_dir, f"{stem}_{variant}")

    store = load_faiss_store(path, embeddings)
    if store is not None:
        return store

    store, report = build_index(
        paper_path, embeddings=embeddings,
        use_visuals=use_visuals, return_report=True
    )

    if use_visuals and not report.complete and not allow_partial:
        raise RuntimeError(
            f"Visual analysis failed on pages {report.failed_pages} of "
            f"{os.path.basename(paper_path)}; index NOT cached as "
            "multimodal. Successful pages are cached, so re-running "
            "later only retries the failed ones. Use --allow-partial to "
            "keep this index anyway."
        )

    save_faiss_store(store, path)
    return store


def build_strategy(name, store, bm25, reranker, k=MAX_K):
    """
    Strategy names:
      faiss | bm25 | hybrid | hybrid@0.3   (number = BM25 weight, FAISS gets
                                             the rest; plain 'hybrid' = 0.5)
      any of the above + '+rerank'          cross-encoder reorders the pool
    """
    from app.retrieval.hybrid import create_hybrid_retriever
    from app.retrieval.reranker import RerankingRetriever

    rerank = name.endswith("+rerank")
    base = name[: -len("+rerank")] if rerank else name

    if base == "faiss":
        retriever = store.as_retriever(search_kwargs={"k": k})
    elif base == "bm25":
        retriever = bm25
    elif base.split("@")[0] == "hybrid":
        w = float(base.split("@")[1]) if "@" in base else 0.5
        retriever = create_hybrid_retriever(
            store, bm25, k=k, weights=(round(1 - w, 6), w))
    else:
        raise ValueError(f"Unknown strategy: {name}")

    return RerankingRetriever(retriever, reranker, top_n=k) if rerank \
        else retriever


def make_retrievers(store, strategies=DEFAULT_STRATEGIES, reranker=None,
                    k=MAX_K):
    from app.retrieval.bm25 import create_bm25_retriever

    bm25 = create_bm25_retriever(store, k=k)
    return {name: build_strategy(name, store, bm25, reranker, k)
            for name in strategies}


def evaluate(dataset, papers_dir, cache_dir, use_visuals, ks, threshold,
             allow_partial=False, strategies=DEFAULT_STRATEGIES):
    from app.retrieval.embeddings import create_embedding_model

    embeddings = create_embedding_model()
    reranker = None
    if any(n.endswith("+rerank") for n in strategies):
        from app.retrieval.reranker import create_cross_encoder
        reranker = create_cross_encoder()
    by_paper = defaultdict(list)
    for item in dataset:
        if item.get("answerable", True) and (
            item.get("evidence") or item.get("relevant_pages")
            or item.get("must_contain")
        ):
            by_paper[item.get("paper", "")].append(item)

    per_strategy = {s: [] for s in strategies}   # question score dicts
    latency = {s: [] for s in strategies}        # seconds per query
    detail = []

    for paper, items in by_paper.items():
        path = os.path.join(papers_dir, paper)
        print(f"\n== {paper}: {len(items)} questions")
        store = get_vector_store(path, cache_dir, use_visuals, embeddings,
                                 allow_partial)
        retrievers = make_retrievers(store, strategies, reranker)

        for item in items:
            row = {"id": item["id"], "paper": paper,
                   "type": item.get("question_type", "unknown")}
            for name, retriever in retrievers.items():
                started = time.perf_counter()
                docs = retriever.invoke(item["question"])[:MAX_K]
                latency[name].append(time.perf_counter() - started)
                covered, n_ev = covered_sets(docs, item, threshold)
                sc = score_question(covered, n_ev, ks)
                sc["type"] = row["type"]
                per_strategy[name].append(sc)
                row[name] = {"first_rank": sc["first_rank"],
                             "rr": sc["rr"]}
            detail.append(row)

    return per_strategy, detail, latency


def relevance_label(dataset):
    """Say honestly how relevance was judged for the questions used."""
    counts = {"passage-level (evidence quote)": 0,
              "fact-level (figure-only facts)": 0,
              "page-level (legacy)": 0}
    for item in dataset:
        if not item.get("answerable", True):
            continue
        if item.get("must_contain"):
            counts["fact-level (figure-only facts)"] += 1
        elif item.get("evidence"):
            counts["passage-level (evidence quote)"] += 1
        elif item.get("relevant_pages"):
            counts["page-level (legacy)"] += 1
    return ", ".join(f"{n} {name}" for name, n in counts.items() if n)


def by_type_table(per_strategy, ks):
    kk = ks[0] if 1 not in ks else 1
    lines = ["| Question type | n | " +
             " | ".join(f"{s} Hit@{kk}" for s in per_strategy) + " |",
             "|---|---|" + "---|" * len(per_strategy)]
    first = next(iter(per_strategy))
    types = sorted({q["type"] for q in per_strategy[first]})
    for t in types:
        cells = []
        n = 0
        for s in per_strategy:
            qs = [q for q in per_strategy[s] if q["type"] == t]
            n = len(qs)
            cells.append(f"{mean(q['hit'][kk] for q in qs)*100:.0f}%")
        lines.append(f"| {t} | {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="eval/dataset.json")
    ap.add_argument("--papers-dir", default="data/papers")
    ap.add_argument("--cache-dir", default="vectorstore/eval")
    ap.add_argument("--no-visuals", action="store_true",
                    help="Text-only ingestion (ablation: no Gemini)")
    ap.add_argument("--allow-partial", action="store_true",
                    help="Cache the index even if some figure pages failed")
    ap.add_argument("--strategies", nargs="+", default=list(DEFAULT_STRATEGIES),
                    help="e.g. faiss bm25 hybrid hybrid@0.3 hybrid+rerank")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--out", default="eval/results")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv()

    dataset = load_dataset(args.dataset)
    per_strategy, detail, latency = evaluate(
        dataset, args.papers_dir, args.cache_dir,
        not args.no_visuals, args.ks, args.threshold,
        args.allow_partial, tuple(args.strategies)
    )

    metric_names = [f"Hit@{k}" for k in args.ks] + ["MRR"]
    agg = {s: aggregate(q, args.ks) for s, q in per_strategy.items()}
    n_q = len(next(iter(per_strategy.values())))
    n_papers = len({d["paper"] for d in detail})
    mode = "text-only" if args.no_visuals else "text + visuals"

    report = [
        f"# Retrieval evaluation ({mode})",
        f"{n_q} answerable questions, {n_papers} paper(s). "
        f"Relevance: {relevance_label(dataset)}. "
        "Values are mean (95% bootstrap CI).",
        "", markdown_table(agg, metric_names), "",
        "Mean retrieval latency per query: " + ", ".join(
            f"{s} {mean(v) * 1000:.0f} ms" for s, v in latency.items()), "",
        "## By question type", "", by_type_table(per_strategy, args.ks),
    ]
    text = "\n".join(report)
    print("\n" + text)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tag = "text" if args.no_visuals else "mm"
    with open(f"{args.out}_{tag}.md", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(f"{args.out}_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(detail, f, indent=2)


if __name__ == "__main__":
    main()
