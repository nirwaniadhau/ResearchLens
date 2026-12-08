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
