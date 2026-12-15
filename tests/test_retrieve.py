import pytest

from qa_agent.retrieve import bm25, hybrid


class FakeCollection:
    def __init__(self, texts):
        self.texts = texts

    def get(self, include):
        return {
            "ids": [f"id{i}" for i in range(len(self.texts))],
            "documents": self.texts,
            "metadatas": [{"n": i} for i in range(len(self.texts))],
        }


@pytest.fixture
def corpus(monkeypatch):
    def use(texts):
        monkeypatch.setattr(bm25, "get_collection", lambda: FakeCollection(texts))
        bm25._index.cache_clear()

    yield use
    bm25._index.cache_clear()


def test_tokenize_keeps_names_and_their_parts():
    assert bm25.tokenize("def _guess_format(path):") == ["def", "_guess_format", "guess", "format", "path"]
    assert bm25.tokenize("LayoutPostprocessor, CSV!") == ["layoutpostprocessor", "csv"]


def test_bm25_ranks_exact_word_matches_first(corpus):
    corpus([
        "slides are rendered to images",
        "def _guess_format(path): detect the input format",
        "the csv backend reads sep= lines",
        "pdf pages and tables",
    ])

    results = bm25.search("Where is `_guess_format` defined?", k=2)

    assert results[0]["id"] == "id1"
    assert results[0]["metadata"] == {"n": 1}
    assert len(results) == 2


def chunk(chunk_id):
    return {"id": chunk_id, "text": chunk_id, "metadata": {}}


def test_rrf_prefers_chunks_found_by_both_methods():
    vector = [chunk("a"), chunk("b"), chunk("c")]
    keyword = [chunk("d"), chunk("c"), chunk("e")]

    fused = hybrid.reciprocal_rank_fusion([vector, keyword], k=3)

    # c is 3rd and 2nd, which beats being 1st in only one list.
    assert [c["id"] for c in fused] == ["c", "a", "d"]
    assert fused[0]["score"] == pytest.approx(1 / 63 + 1 / 62)


def test_hybrid_search_merges_both_methods(monkeypatch):
    monkeypatch.setattr(hybrid, "vector_search", lambda query, k, source_types: [chunk("v1"), chunk("both")])
    monkeypatch.setattr(hybrid, "bm25_search", lambda query, k, source_types: [chunk("both"), chunk("k1")])

    assert [c["id"] for c in hybrid.search("query", k=2)] == ["both", "v1"]
