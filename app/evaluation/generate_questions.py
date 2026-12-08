"""
Draft evaluation questions from a paper with an LLM, then review by hand.

    python -m app.evaluation.generate_questions \
        --paper data/papers/attention.pdf --n 12 --out eval/draft_attention.json

For each sampled passage the LLM writes a question, a short reference
answer and a VERBATIM evidence quote. Drafts whose quote is not actually
in the passage are discarded automatically. You then review the file:
fix or delete weak questions, add 2-3 unanswerable ones, and merge into
eval/dataset.json. Drafts are never used for results until reviewed.
"""

import argparse
import json
import os
import random
import re

from app.evaluation.passage_match import coverage

TYPES = ("conceptual", "numerical", "method", "comparison")

PROMPT = """You are building an evaluation set for a research-paper QA system.

From the PASSAGE below write ONE question that can be answered only from this
passage (no outside knowledge, no 'according to the passage' wording).

Return ONLY JSON:
{{"question": "...",
  "ground_truth": "short correct answer",
  "evidence": "ONE sentence copied word-for-word from the passage that answers it",
  "question_type": "one of: conceptual, numerical, method, comparison"}}

Prefer a {qtype} question.

PASSAGE:
{passage}
"""


def parse_json(text):
    match = re.search(r"\{.*\}", text, re.S)
    return json.loads(match.group(0)) if match else None


def draft_for_chunk(client, chunk_text, qtype, model):
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user",
                   "content": PROMPT.format(passage=chunk_text, qtype=qtype)}],
        temperature=0.3,
    )
    try:
        data = parse_json(resp.choices[0].message.content)
    except (ValueError, TypeError):
        return None
    if not data or not all(k in data for k in
                           ("question", "ground_truth", "evidence")):
        return None
    # Reject paraphrased evidence: the quote must really be in the passage.
    if coverage(chunk_text, data["evidence"]) < 0.9:
        return None
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv()
    from app.generation.llm import create_groq_client
    from app.pipeline import build_index
    from app.retrieval.embeddings import create_embedding_model

    store = build_index(args.paper, embeddings=create_embedding_model(),
                        use_visuals=False)
    chunks = [d for d in store.docstore._dict.values()
              if len(d.page_content) > 400]
    random.Random(args.seed).shuffle(chunks)

    client = create_groq_client()
    paper = os.path.basename(args.paper)
    stem = os.path.splitext(paper)[0]
    drafts = []

    for chunk in chunks:
        if len(drafts) >= args.n:
            break
        qtype = TYPES[len(drafts) % len(TYPES)]
        data = draft_for_chunk(client, chunk.page_content, qtype, args.model)
        if data is None:
            continue
        drafts.append({
            "id": f"{stem}-{len(drafts)+1:02d}",
            "paper": paper,
            "question": data["question"],
            "ground_truth": data["ground_truth"],
            "evidence": [data["evidence"]],
            "question_type": data.get("question_type", qtype),
            "answerable": True,
            "reviewed": False,
        })

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(drafts, f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(drafts)} drafts to {args.out}. Review before use.")


if __name__ == "__main__":
    main()
