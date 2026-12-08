"""
Passage-level relevance.

A retrieved chunk is "relevant" to a question if it contains the
question's evidence quote. Matching uses word shingles after
normalisation, so it survives line breaks, markdown formatting and
small OCR differences, and it does not depend on chunk size.
"""

import re


def normalize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9%.\s-]", " ", text)
    # keep decimals (0.435) but drop sentence-final / dangling punctuation
    words = [w.strip(".-") for w in text.split()]
    return " ".join(w for w in words if w)


def _shingles(words, n):
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def coverage(chunk_text, evidence, n=3):
    """Fraction of the evidence's word n-grams that appear in the chunk."""
    ev = _shingles(normalize(evidence).split(), n)
    if not ev:
        return 0.0
    ch = _shingles(normalize(chunk_text).split(), n)
    return len(ev & ch) / len(ev)


def is_relevant(chunk_text, evidence_list, threshold=0.7):
    """True if the chunk contains any of the evidence passages."""
    return any(
        coverage(chunk_text, ev) >= threshold for ev in evidence_list
    )


def covered_evidence(chunk_text, evidence_list, threshold=0.7):
    """Indices of evidence passages found in this chunk."""
    return {
        i for i, ev in enumerate(evidence_list)
        if coverage(chunk_text, ev) >= threshold
    }


def contains_terms(chunk_text, terms):
    """
    Fact-level relevance: every term must appear in the chunk.
    A term may list alternatives separated by '|' ("ireland|irish|irl").
    Matching is on whole words after the same normalisation as above.
    """
    text = " " + normalize(chunk_text) + " "
    for term in terms:
        alternatives = [normalize(a) for a in term.split("|") if a.strip()]
        if not any(" " + a + " " in text or re.search(
                r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", text)
                   for a in alternatives):
            return False
    return True
