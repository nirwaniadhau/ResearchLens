from types import SimpleNamespace as D

from app.evaluation.compare_runs import paired_stats
from app.evaluation.passage_match import contains_terms
from app.evaluation.run_eval import covered_sets, relevance_label

DESC = ("[VISUAL ANALYSIS]\nAnnotated Oklahoma driver license with red boxes "
        "labelled License No., DOB, Expiry, Name and Address.\n"
        "[END VISUAL ANALYSIS]")


def test_terms_match_with_punctuation_and_case():
    assert contains_terms(DESC, ["oklahoma"])
    assert contains_terms(DESC, ["license no", "dob"])
    assert contains_terms("Passport/Card No. and Nationality / Identity",
                          ["passport/card no", "nationality / identity"])


def test_all_terms_required_and_alternatives_allowed():
    assert not contains_terms(DESC, ["oklahoma", "passport"])
    assert contains_terms("an Irish passport", ["ireland|irish|irl"])


def test_whole_words_only():
    assert not contains_terms("adobe photoshop", ["dob"])


def test_fact_level_items_score_text_vs_visual_chunks():
    item = {"must_contain": ["oklahoma"]}
    text_only = [D(page_content="Fig. 2. Sample driving-license image.", metadata={})]
    with_visual = [D(page_content=DESC, metadata={})]
    assert covered_sets(text_only, item, 0.7) == ([set()], 1)
    assert covered_sets(with_visual, item, 0.7) == ([{0}], 1)


def test_relevance_label_is_honest_about_mode():
    ds = [{"relevant_pages": [1]}, {"relevant_pages": [2]},
          {"must_contain": ["x"]}, {"evidence": ["e"]},
          {"relevant_pages": [], "answerable": False}]
    label = relevance_label(ds)
    assert "2 page-level (legacy)" in label
    assert "1 fact-level" in label and "1 passage-level" in label


def test_paired_comparison_counts_better_worse_same():
    a = {"q1": {"first_rank": None, "rr": 0.0},
         "q2": {"first_rank": 2, "rr": 0.5},
         "q3": {"first_rank": 1, "rr": 1.0}}
    b = {"q1": {"first_rank": 1, "rr": 1.0},
         "q2": {"first_rank": 2, "rr": 0.5},
         "q3": {"first_rank": 1, "rr": 1.0}}
    s = paired_stats(a, b)
    assert s["n"] == 3
    assert (s["Hit@1"]["better"], s["Hit@1"]["worse"], s["Hit@1"]["same"]) == (1, 0, 2)
    assert s["MRR"]["mean_diff"] == 1.0 / 3


def test_coverage_check_separates_text_visual_and_missing():
    from app.evaluation.coverage_check import describe, find_hits
    chunks = [
        D(page_content="[TEXT] plain", metadata={"page": 7}),
        D(page_content="[VISUAL ANALYSIS] Oklahoma license", metadata={"page": 7}),
        D(page_content="Oklahoma in the parsed text", metadata={"page": 9}),
    ]
    assert find_hits(chunks, ["oklahoma"]) == [(7, True), (9, False)]
    assert find_hits(chunks, ["masked records"]) == []
    assert describe([]) == "NOT IN INDEX"
    assert describe([(7, True)]) == "p7 (visual)"
