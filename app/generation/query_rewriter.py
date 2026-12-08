"""
Turn a conversational follow-up into a standalone search query.

"What are the weights?" retrieves nothing useful on its own. Pasting the
whole chat history into the query (the old behaviour, kept as
build_concat_query for benchmarking) fixes the missing context but dilutes
the embedding and BM25 query with the assistant's earlier answers.
Rewriting keeps just the information needed to resolve the reference.
"""

import logging
import os

logger = logging.getLogger(__name__)

REWRITE_MODEL = os.getenv("REWRITE_MODEL", "openai/gpt-oss-120b")
MAX_ASSISTANT_CHARS = 300
MAX_REWRITE_CHARS = 400

PROMPT = """Rewrite the user's LATEST question as a standalone search query \
for a research paper.

Rules:
- Resolve pronouns and references ("it", "that", "the last two", "those \
results") using the conversation.
- Keep technical terms, names and numbers.
- Do NOT answer the question.
- If the latest question is already self-contained, or changes topic, \
return it unchanged.
- Output only the rewritten question, nothing else.

CONVERSATION:
{history}

LATEST QUESTION:
{question}

STANDALONE QUESTION:"""


def build_concat_query(question, chat_history, n=6):
    """Legacy behaviour: history pasted in front of the question."""
    if not chat_history:
        return question
    history_text = "\n".join(
        f"{m['role']}: {m['content']}" for m in chat_history[-n:]
    )
    return (
        f"\nPrevious conversation:\n\n{history_text}\n\n"
        f"Current question:\n\n{question}\n"
    )


def _format_history(chat_history, max_turns):
    lines = []
    for m in chat_history[-max_turns:]:
        content = m["content"].strip()
        if m["role"] == "assistant" and len(content) > MAX_ASSISTANT_CHARS:
            content = content[:MAX_ASSISTANT_CHARS].rstrip() + " ..."
        lines.append(f"{m['role'].upper()}: {content}")
    return "\n".join(lines)


def _clean(text):
    text = (text or "").strip()
    for prefix in ("Standalone question:", "Rewritten question:"):
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].strip()
    return text.strip().strip('"').strip("'").strip()


def condense_question(question, chat_history, groq_client,
                      model=None, max_turns=4):
    """
    Return a standalone version of `question`.
    Falls back to the original question on any failure, so retrieval
    never breaks because the rewrite step did.
    """
    if not chat_history:
        return question  # nothing to resolve; skip the LLM call

    try:
        response = groq_client.chat.completions.create(
            model=model or REWRITE_MODEL,
            messages=[{
                "role": "user",
                "content": PROMPT.format(
                    history=_format_history(chat_history, max_turns),
                    question=question,
                ),
            }],
            temperature=0,
        )
        rewritten = _clean(response.choices[0].message.content)
    except Exception as error:  # network, quota, malformed response
        logger.warning("Query rewrite failed, using original: %s", error)
        return question

    if not rewritten or "\n" in rewritten or len(rewritten) > MAX_REWRITE_CHARS:
        logger.warning("Query rewrite rejected, using original")
        return question

    return rewritten
