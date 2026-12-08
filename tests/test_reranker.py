import sys
import types
from types import SimpleNamespace as D

import pytest

from app.retrieval.reranker import RerankingRetriever


class FakeBase:
    def __init__(self, docs):
        self.docs = docs

    def invoke(self, query):
        return list(self.docs)


class FakeModel:
    """Scores a chunk by how many query words it contains."""

    def predict(self, pairs):
        return [sum(w in text.lower() for w in q.lower().split())
                for q, text in pairs]


def docs(*texts):
    return [D(page_content=t, metadata={}) for t in texts]


def test_reranker_reorders_by_cross_encoder_score():
    base = FakeBase(docs("unrelated text", "the orange slice", "orange pie slice"))
    out = RerankingRetriever(base, FakeModel()).invoke("orange pie slice")
    assert [d.page_content for d in out][0] == "orange pie slice"
    assert len(out) == 3


def test_top_n_truncates_and_single_doc_passes_through():
    base = FakeBase(docs("a b", "b c", "c d"))
    assert len(RerankingRetriever(base, FakeModel(), top_n=2).invoke("b")) == 2
    one = FakeBase(docs("only"))
    assert RerankingRetriever(one, FakeModel()).invoke("x") == one.docs


@pytest.fixture
def fake_hybrid(monkeypatch):
    calls = {}
    mod = types.ModuleType("app.retrieval.hybrid")

    def create_hybrid_retriever(store, bm25, k=3, weights=(0.5, 0.5)):
        calls["weights"] = tuple(weights)
        return FakeBase([])
    mod.create_hybrid_retriever = create_hybrid_retriever
    monkeypatch.setitem(sys.modules, "app.retrieval.hybrid", mod)
    return calls


def test_strategy_name_parsing(fake_hybrid):
    from app.evaluation.run_eval import build_strategy
    store = D(as_retriever=lambda search_kwargs: FakeBase([]))

    build_strategy("hybrid", store, FakeBase([]), None)
    assert fake_hybrid["weights"] == (0.5, 0.5)

    build_strategy("hybrid@0.3", store, FakeBase([]), None)
    assert fake_hybrid["weights"] == (0.7, 0.3)      # (faiss, bm25)

    r = build_strategy("hybrid@0.2+rerank", store, FakeBase([]), FakeModel())
    assert isinstance(r, RerankingRetriever) and fake_hybrid["weights"] == (0.8, 0.2)

    assert isinstance(build_strategy("faiss+rerank", store, FakeBase([]),
                                     FakeModel()), RerankingRetriever)
    with pytest.raises(ValueError):
        build_strategy("magic", store, FakeBase([]), None)
