"""
Review LLM-drafted evaluation questions and merge the good ones.

    python -m app.evaluation.review_drafts eval/draft_nlp.json eval/draft_vision.json

For every draft you see the question, the reference answer, the evidence
quote, the PDF page where the evidence was found, and automatic warnings
(table markup, reference-list entries, questions that cannot stand alone,
evidence not found in the PDF). Then choose:

  k  keep as is        e  edit question/answer      d  drop
  s  skip for now      u  add an UNANSWERABLE question for this paper
  q  quit (progress is saved after every decision)

Kept questions are appended to eval/dataset.json with "reviewed": true.
Decisions are logged in eval/review_log.json, so you can stop and resume.
"""

import argparse
import json
import os
import re

from app.evaluation.passage_match import coverage

CONTEXT_WORDS = re.compile(
    r"\b(the|this) (passage|text|table|figure|column|caption|excerpt|paragraph)\b"
    r"|according to the|in the described|shown in the",
    re.I,
)
REFERENCE_ENTRY = re.compile(
    r"^\s*\[\d+\]|\b(Springer|Proceedings|arXiv preprint|Journal of|Conference on)\b"
)


def load_json(path, default):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _loose(text):
    """Ignore markdown/HTML tags and hyphenation when comparing to PDF text."""
    text = re.sub(r"<[^>]+>", "", text)
    return text.replace("-", " ").replace("\u2011", " ")


def locate_page(evidence, page_texts, threshold=0.85):
    """1-based page whose text best contains the evidence, or None."""
    evidence = _loose(evidence)
    best_page, best = None, 0.0
    for number, text in page_texts.items():
        score = coverage(_loose(text), evidence)
        if score > best:
            best_page, best = number, score
    return best_page if best >= threshold else None


def flag_draft(item, page_texts):
    """Return (warnings, suggestion) for one draft."""
    evidence = item["evidence"][0] if item.get("evidence") else ""
    warnings, drop = [], False

    if "<td" in evidence or "<tr" in evidence:
        warnings.append("evidence is raw table markup")
        drop = True
    if REFERENCE_ENTRY.search(evidence):
        warnings.append("evidence looks like a reference-list entry")
        drop = True
    if CONTEXT_WORDS.search(item["question"]):
        warnings.append("question may not stand alone (mentions 'the "
                        "passage/table/figure...')")
    if not drop and locate_page(evidence, page_texts) is None:
        warnings.append("evidence not found verbatim in the PDF text - "
                        "check the wording")
    return warnings, ("drop" if drop else "keep?")


def paper_page_texts(pdf_path):
    import pymupdf
    doc = pymupdf.open(pdf_path)
    return {i + 1: re.sub(r"\s+", " ", p.get_text())
            for i, p in enumerate(doc)}


def ask(prompt, allowed):
    while True:
        answer = input(prompt).strip().lower()
        if answer in allowed:
            return answer
        print(f"  choose one of: {', '.join(allowed)}")


def review(draft_paths, dataset_path, log_path, papers_dir):
    dataset = load_json(dataset_path, [])
    log = load_json(log_path, {})
    cache = {}

    for draft_path in draft_paths:
        drafts = load_json(draft_path, [])
        todo = [d for d in drafts if d["id"] not in log]
        print(f"\n##### {draft_path}: {len(todo)} to review "
              f"({len(drafts) - len(todo)} already done)")

        for n, item in enumerate(todo, 1):
            pdf = os.path.join(papers_dir, item["paper"])
            if pdf not in cache:
                cache[pdf] = paper_page_texts(pdf)
            pages = cache[pdf]
            evidence = item["evidence"][0]
            warnings, suggestion = flag_draft(item, pages)
            page = locate_page(evidence, pages)

            print(f"\n--- [{n}/{len(todo)}] {item['id']} "
                  f"({item.get('question_type')}) ---")
            print(f"Q: {item['question']}")
            print(f"A: {item['ground_truth']}")
            print(f"Evidence (page {page or '?'}): {evidence[:400]}")
            for w in warnings:
                print(f"  ! {w}")
            print(f"  suggestion: {suggestion}")

            choice = ask("[k]eep [e]dit [d]rop [s]kip [u]nanswerable [q]uit > ",
                         {"k", "e", "d", "s", "u", "q"})

            if choice == "u":
                q = input("Unanswerable question (about this paper but NOT "
                          "answered in it): ").strip()
                if q:
                    stem = os.path.splitext(item["paper"])[0]
                    count = sum(1 for x in dataset
                                if str(x["id"]).startswith(f"{stem}-u"))
                    dataset.append({
                        "id": f"{stem}-u{count + 1:02d}",
                        "paper": item["paper"], "question": q,
                        "ground_truth": "NOT ANSWERABLE FROM THE PAPER",
                        "evidence": [], "question_type": "unanswerable",
                        "answerable": False, "reviewed": True})
                    save_json(dataset_path, dataset)
                    print("  added.")
                choice = ask("Now [k]eep/[e]dit/[d]rop/[s]kip this draft > ",
                             {"k", "e", "d", "s"})
            if choice == "q":
                print("Saved. Run again to resume.")
                return
            if choice == "s":
                continue
            if choice == "d":
                log[item["id"]] = "dropped"
            else:
                if choice == "e":
                    q = input("New question (blank = keep): ").strip()
                    a = input("New answer   (blank = keep): ").strip()
                    item["question"] = q or item["question"]
                    item["ground_truth"] = a or item["ground_truth"]
                kept = dict(item)
                kept["reviewed"] = True
                dataset.append(kept)
                log[item["id"]] = "kept"
                save_json(dataset_path, dataset)
            save_json(log_path, log)

    print("\nAll drafts reviewed.")


def summary(dataset_path):
    data = load_json(dataset_path, [])
    counts = {}
    for x in data:
        key = (x["paper"], "answerable" if x.get("answerable", True)
               else "unanswerable")
        counts[key] = counts.get(key, 0) + 1
    for (paper, kind), n in sorted(counts.items()):
        print(f"  {paper}: {n} {kind}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("drafts", nargs="+")
    ap.add_argument("--dataset", default="eval/dataset.json")
    ap.add_argument("--log", default="eval/review_log.json")
    ap.add_argument("--papers-dir", default="data/papers")
    args = ap.parse_args()
    review(args.drafts, args.dataset, args.log, args.papers_dir)
    print("\nDataset now contains:")
    summary(args.dataset)


if __name__ == "__main__":
    main()
