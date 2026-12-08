from app.evaluation.review_drafts import flag_draft, locate_page, load_json, save_json

PAGES = {1: "intro text about things", 2: "TabNet is a single architecture and its "
         "size is 26k for Syn1-Syn3 and 31k for Syn4-Syn6 in these experiments"}


def draft(question, evidence):
    return {"id": "x", "question": question, "evidence": [evidence]}


def test_locate_page_finds_the_right_page_or_none():
    ev = "TabNet is a single architecture and its size is 26k for Syn1-Syn3"
    assert locate_page(ev, PAGES) == 2
    assert locate_page("completely unrelated statement here", PAGES) is None


def test_good_draft_has_no_warnings():
    w, s = flag_draft(draft("What is the size of TabNet for Syn1-Syn3?",
                            "TabNet is a single architecture and its size is "
                            "26k for Syn1-Syn3 and 31k for Syn4-Syn6"), PAGES)
    assert w == [] and s == "keep?"


def test_table_markup_and_reference_entries_are_suggested_for_drop():
    w, s = flag_draft(draft("What is the largest number?",
                            "<td>121</td><td>122</td>"), PAGES)
    assert s == "drop" and "table markup" in w[0]
    w, s = flag_draft(draft("What type of monitoring?",
                            "[190] Aldrich, Springer, 2013."), PAGES)
    assert s == "drop"


def test_context_dependent_question_is_flagged_but_not_dropped():
    w, s = flag_draft(draft("What does the table show for column three?",
                            "TabNet is a single architecture and its size is "
                            "26k for Syn1-Syn3 and 31k for Syn4-Syn6"), PAGES)
    assert any("stand alone" in x for x in w) and s == "keep?"


def test_unfound_evidence_is_flagged():
    w, _ = flag_draft(draft("A normal question?", "text that is not in any page of the pdf"), PAGES)
    assert any("not found verbatim" in x for x in w)


def test_json_roundtrip_and_default(tmp_path):
    p = str(tmp_path / "a.json")
    assert load_json(p, []) == []
    save_json(p, [{"k": "é"}])
    assert load_json(p, []) == [{"k": "é"}]


def test_tags_and_hyphenation_do_not_cause_false_warnings():
    pages = {3: "for Syn2 only X3 X6 are used and highly nonlinear processing"}
    assert locate_page("for Syn2, only X<sub>3</sub>-X<sub>6</sub> are used", pages) == 3
    assert locate_page("highly-nonlinear processing", pages) == 3
