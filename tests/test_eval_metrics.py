from app.evaluation.metrics import (
    aggregate, bootstrap_ci, score_question
)
from app.evaluation.passage_match import coverage, is_relevant

EVIDENCE = "The model achieved 78.40% validation accuracy on the five-class task."


def test_coverage_exact_and_unrelated():
    assert coverage("x " + EVIDENCE + " y", EVIDENCE) == 1.0
    assert coverage("completely different text about cats", EVIDENCE) == 0.0


def test_match_survives_formatting_and_linebreaks():
    messy = "The model achieved\n**78.40%** validation accuracy on the\nfive-class task."
    assert is_relevant(messy, [EVIDENCE])


def test_match_survives_chunk_boundary_overlap():
    # evidence split across a boundary but fully present in an overlapping chunk
    chunk = "before text. " + EVIDENCE + " after text."
    assert is_relevant(chunk, [EVIDENCE])


def test_score_rank_and_mrr():
    s = score_question([set(), {0}, set()], n_evidence=1, ks=[1, 3])
    assert s["hit"] == {1: 0, 3: 1}
    assert s["rr"] == 0.5 and s["first_rank"] == 2


def test_recall_counts_multiple_evidence():
    s = score_question([{0}, set(), {1}], n_evidence=2, ks=[1, 3])
    assert s["recall"][1] == 0.5 and s["recall"][3] == 1.0


def test_no_hit_gives_zero():
    s = score_question([set(), set()], n_evidence=1, ks=[1, 3])
    assert s["rr"] == 0.0 and s["hit"][3] == 0


def test_fewer_results_than_k_is_safe():
    s = score_question([{0}], n_evidence=1, ks=[5])
    assert s["hit"][5] == 1


def test_bootstrap_ci_contains_mean_and_is_deterministic():
    vals = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1]
    lo, hi = bootstrap_ci(vals)
    assert lo <= sum(vals) / len(vals) <= hi
    assert (lo, hi) == bootstrap_ci(vals)


def test_aggregate_shapes():
    qs = [score_question([{0}], 1, [1, 3]), score_question([set()], 1, [1, 3])]
    agg = aggregate(qs, [1, 3])
    assert agg["Hit@1"][0] == 0.5 and "MRR" in agg


def test_sentence_final_period_does_not_break_match():
    chunk = "analysis provides supplementary evidence for LSB-based concealment. Next sentence."
    ev = "analysis provides supplementary evidence for LSB-based concealment"
    assert coverage(chunk, ev) == 1.0


def test_decimals_are_preserved():
    from app.evaluation.passage_match import normalize
    assert "0.435" in normalize("DCT (F1 = 0.435).").split()
