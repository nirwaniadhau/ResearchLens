"""
Paired comparison of two evaluation runs on the SAME questions.

    python -m app.evaluation.compare_runs eval/visual_results_text.json \
        eval/visual_results_mm.json --strategy hybrid

Two separate confidence intervals can overlap even when one system is
better on nearly every question. A paired test looks at the per-question
differences, which is the right way to answer "did the visuals help?".
"""

import argparse
import json
import random

from app.evaluation.metrics import mean


def per_question(detail, strategy):
    return {d["id"]: d[strategy] for d in detail}


def paired_stats(a, b, ks=(1, 3, 5), n_resamples=5000, seed=0):
    """a, b: {question_id: {'first_rank': int|None, 'rr': float}}"""
    ids = sorted(set(a) & set(b))
    out = {"n": len(ids)}

    def hit(x, k):
        r = x["first_rank"]
        return 1 if r is not None and r <= k else 0

    metrics = {f"Hit@{k}": (lambda x, k=k: hit(x, k)) for k in ks}
    metrics["MRR"] = lambda x: x["rr"]

    rng = random.Random(seed)
    for name, f in metrics.items():
        diffs = [f(b[i]) - f(a[i]) for i in ids]
        boots = sorted(
            mean(rng.choices(diffs, k=len(diffs))) for _ in range(n_resamples)
        )
        out[name] = {
            "mean_diff": mean(diffs),
            "ci": (boots[int(0.025 * n_resamples)],
                   boots[int(0.975 * n_resamples) - 1]),
            "better": sum(d > 0 for d in diffs),
            "worse": sum(d < 0 for d in diffs),
            "same": sum(d == 0 for d in diffs),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline_json")
    ap.add_argument("candidate_json")
    ap.add_argument("--strategy", default="hybrid",
                    help="strategy to read from the baseline file")
    ap.add_argument("--candidate-strategy", default=None,
                    help="strategy to read from the candidate file "
                         "(default: same as --strategy). Pass the same file "
                         "twice to compare two strategies from one run.")
    args = ap.parse_args()

    load = lambda p, strat: per_question(
        json.load(open(p, encoding="utf-8")), strat)
    candidate = args.candidate_strategy or args.strategy
    stats = paired_stats(load(args.baseline_json, args.strategy),
                         load(args.candidate_json, candidate))
    print(f"{candidate} minus {args.strategy}, over "
          f"{stats['n']} paired questions")
    print("| Metric | mean diff | 95% CI | better / worse / same |")
    print("|---|---|---|---|")
    for name, s in stats.items():
        if name == "n":
            continue
        lo, hi = s["ci"]
        print(f"| {name} | {s['mean_diff']:+.3f} | ({lo:+.2f}, {hi:+.2f}) | "
              f"{s['better']} / {s['worse']} / {s['same']} |")


if __name__ == "__main__":
    main()
