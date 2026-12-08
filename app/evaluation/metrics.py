"""
Retrieval metrics, bootstrap confidence intervals and a results table.
Pure Python (no heavy dependencies) so it is easy to unit test.
"""

import random


def score_question(covered_per_rank, n_evidence, ks):
    """
    Score one question.

    covered_per_rank: for each retrieved chunk (in rank order), the set of
                      evidence indices that chunk contains.
    n_evidence:       number of evidence passages for the question.
    Returns {"hit": {k: 0/1}, "recall": {k: float}, "rr": float, ...}.
    """
    hit, recall = {}, {}
    first_rank = None
    seen = set()
    cumulative = []

    for rank, found in enumerate(covered_per_rank, start=1):
        if found and first_rank is None:
            first_rank = rank
        seen = seen | set(found)
        cumulative.append(seen)

    for k in ks:
        covered = cumulative[min(k, len(cumulative)) - 1] if cumulative else set()
        hit[k] = 1 if covered else 0
        recall[k] = len(covered) / n_evidence if n_evidence else 0.0

    return {
        "hit": hit,
        "recall": recall,
        "rr": 1.0 / first_rank if first_rank else 0.0,
        "first_rank": first_rank,
    }


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def bootstrap_ci(values, n_resamples=2000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for the mean."""
    values = list(values)
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        mean(rng.choices(values, k=n)) for _ in range(n_resamples)
    )
    lo = means[int((alpha / 2) * n_resamples)]
    hi = means[int((1 - alpha / 2) * n_resamples) - 1]
    return (lo, hi)


def aggregate(question_scores, ks):
    """
    question_scores: list of score_question() dicts.
    Returns {metric_name: (mean, ci_low, ci_high)}.
    """
    out = {}
    for k in ks:
        for name, key in (("Hit@%d" % k, "hit"), ("Recall@%d" % k, "recall")):
            vals = [s[key][k] for s in question_scores]
            out[name] = (mean(vals), *bootstrap_ci(vals))
    rr = [s["rr"] for s in question_scores]
    out["MRR"] = (mean(rr), *bootstrap_ci(rr))
    return out


def markdown_table(results_by_strategy, metric_names):
    """results_by_strategy: {strategy: {metric: (m, lo, hi)}}."""
    header = "| Strategy | " + " | ".join(metric_names) + " |"
    sep = "|---|" + "---|" * len(metric_names)
    rows = []
    for strategy, metrics in results_by_strategy.items():
        cells = []
        for name in metric_names:
            m, lo, hi = metrics[name]
            cells.append(f"{m*100:.1f}% ({lo*100:.0f}-{hi*100:.0f})"
                         if name != "MRR"
                         else f"{m:.3f} ({lo:.2f}-{hi:.2f})")
        rows.append(f"| {strategy} | " + " | ".join(cells) + " |")
    return "\n".join([header, sep] + rows)
