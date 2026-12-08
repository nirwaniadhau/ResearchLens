from types import SimpleNamespace

from app.retrieval.reranker import (
    LazyCrossEncoder, RerankingRetriever, SwitchableRetriever
)


class Fake:
    def __init__(self, docs):
        self.docs, self.calls = docs, 0

    def invoke(self, query):
        self.calls += 1
        return self.docs


def doc(text):
    return SimpleNamespace(page_content=text, metadata={})


class KeywordModel:
    def predict(self, pairs):
        return [1.0 if "answer" in d else 0.0 for _, d in pairs]


def test_plain_by_default_and_reranked_when_switched():
    docs = [doc("filler"), doc("the answer"), doc("more")]
    plain = Fake(docs)
    reranked = RerankingRetriever(Fake(docs), KeywordModel(), top_n=2)
    r = SwitchableRetriever(plain, reranked)

    assert [d.page_content for d in r.invoke("q")] == [
        "filler", "the answer", "more"]
    assert plain.calls == 1

    r.use_rerank = True
    out = r.invoke("q")
    assert [d.page_content for d in out] == ["the answer", "filler"]
    assert plain.calls == 1


def test_lazy_encoder_not_loaded_until_used(monkeypatch):
    loaded = []
    import app.retrieval.reranker as mod
    monkeypatch.setattr(
        mod, "create_cross_encoder",
        lambda name=None: loaded.append(1) or KeywordModel())
    enc = LazyCrossEncoder()
    assert loaded == []
    enc.predict([("q", "answer")])
    enc.predict([("q", "x")])
    assert loaded == [1]
