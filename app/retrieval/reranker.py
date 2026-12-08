"""
Cross-encoder reranking.

First-stage retrievers (FAISS, BM25, hybrid) score the query and each
chunk separately. A cross-encoder reads the query and chunk TOGETHER, which
is slower but much better at ordering a small candidate pool.
"""

import os

DEFAULT_RERANKER = os.getenv(
    "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


def create_cross_encoder(model_name=None):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name or DEFAULT_RERANKER)


class RerankingRetriever:
    """
    Wraps any retriever that has .invoke(query) -> list of documents.
    Fetches its candidates, reorders them with the cross-encoder, and
    returns the best top_n (all of them, ordered, if top_n is None).
    """

    def __init__(self, base_retriever, model, top_n=None):
        self.base_retriever = base_retriever
        self.model = model
        self.top_n = top_n

    def invoke(self, query):
        docs = list(self.base_retriever.invoke(query))
        if len(docs) < 2:
            return docs
        scores = self.model.predict([(query, d.page_content) for d in docs])
        ranked = [d for _, d in sorted(
            zip(scores, docs), key=lambda pair: -float(pair[0]))]
        return ranked[: self.top_n] if self.top_n else ranked


class LazyCrossEncoder:
    """Loads the cross-encoder on first use, so the app starts (and runs
    with reranking off) without paying for the model download/load."""

    def __init__(self, model_name=None):
        self.model_name = model_name
        self._model = None

    def predict(self, pairs):
        if self._model is None:
            self._model = create_cross_encoder(self.model_name)
        return self._model.predict(pairs)


class SwitchableRetriever:
    """
    Plain hybrid retrieval by default; with use_rerank=True the wider
    candidate pool is reordered by the cross-encoder instead.

    Reranking is opt-in because held-out evidence for it is mixed (see the
    README) and it costs roughly one second per query.
    """

    def __init__(self, plain, reranked, use_rerank=False):
        self.plain = plain
        self.reranked = reranked
        self.use_rerank = use_rerank

    def invoke(self, query):
        active = self.reranked if self.use_rerank else self.plain
        return active.invoke(query)
