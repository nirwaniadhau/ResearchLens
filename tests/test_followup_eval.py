from types import SimpleNamespace as D

from app.evaluation.followup_eval import STRATEGIES, run

EVIDENCE = "unified_score = 0.50 x regex_score + 0.35 x nlp_score + 0.15 x ocr_score"


class FakeRetriever:
    """Returns the gold chunk only if the query mentions 'unified score'."""

    def invoke(self, query):
        if "unified score" in query.lower():
            return [D(page_content="intro " + EVIDENCE, metadata={"page": 6})]
        return [D(page_content="unrelated", metadata={"page": 1})]


class FakeClient:
    def __init__(self):
        from types import SimpleNamespace as NS
        self.chat = NS(completions=NS(create=lambda **k: NS(
            choices=[NS(message=NS(content="What are the weights in the unified score?"))])))


def test_rewrite_beats_question_only_on_ambiguous_followup():
    item = {"id": "t1", "paper": "p.pdf", "question": "What are the weights?",
            "history": [{"role": "user", "content": "How is the unified score computed?"},
                        {"role": "assistant", "content": "A weighted mix."}],
            "evidence": [EVIDENCE], "followup_kind": "follow_up"}
    per, detail = run([item], {"p.pdf": FakeRetriever()}, FakeClient(),
                      {}, "m", [1, 3], 0.7)
    assert per["question_only"][0]["hit"][1] == 0
    assert per["rewritten"][0]["hit"][1] == 1
    assert per["concat_history"][0]["hit"][1] == 1   # history mentions it too
    assert set(per) == set(STRATEGIES) and detail[0]["rewritten"].endswith("score?")
