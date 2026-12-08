from types import SimpleNamespace as NS

from app.generation.query_rewriter import (
    build_concat_query, condense_question
)

HISTORY = [
    {"role": "user", "content": "How is the unified score computed?"},
    {"role": "assistant", "content": "A weighted mix. " * 100},
]


class FakeClient:
    """Mimics groq_client.chat.completions.create."""

    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.calls = reply, error, []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return NS(choices=[NS(message=NS(content=self.reply))])


def test_no_history_skips_llm_call():
    client = FakeClient("should not be used")
    assert condense_question("What is X?", [], client) == "What is X?"
    assert client.calls == []


def test_rewrite_returned_and_cleaned():
    client = FakeClient('Standalone question: "What are the weights in the unified score?"')
    out = condense_question("What are the weights?", HISTORY, client)
    assert out == "What are the weights in the unified score?"


def test_long_assistant_turns_are_truncated_in_prompt():
    client = FakeClient("ok question")
    condense_question("and that?", HISTORY, client)
    prompt = client.calls[0]["messages"][0]["content"]
    assert len(prompt) < 1500 and "..." in prompt


def test_llm_error_falls_back_to_original():
    client = FakeClient(error=RuntimeError("rate limited"))
    assert condense_question("What are the weights?", HISTORY, client) \
        == "What are the weights?"


def test_empty_multiline_or_runaway_output_is_rejected():
    for bad in ("", "line one\nline two", "x" * 500):
        client = FakeClient(bad)
        assert condense_question("Q?", HISTORY, client) == "Q?"


def test_concat_baseline_matches_legacy_format():
    out = build_concat_query("Q?", HISTORY)
    assert out.startswith("\nPrevious conversation:") and "Current question:\n\nQ?" in out
    assert build_concat_query("Q?", []) == "Q?"
