import logging
from types import SimpleNamespace

import pytest

from backend.db.models import KnowledgeBaseEntry
from backend.retrieval.bm25_index import BM25Index
from backend.retrieval.hybrid_retriever import HybridRetriever
from backend.retrieval.types import SearchResult


class MockVectorIndex:
    def __init__(self, results=None, error=None):
        self.results = results or []
        self.error = error
        self.client = SimpleNamespace(collection_exists=lambda collection_name: True)
        self.collection_name = "test_collection"

    def search(self, query, limit):
        if self.error:
            raise self.error
        return self.results[:limit]


def make_bm25_index() -> BM25Index:
    index = BM25Index()
    index.rebuild([
        KnowledgeBaseEntry(id=1, content="admissions deadlines and documents"),
        KnowledgeBaseEntry(id=2, content="university degree programs"),
        KnowledgeBaseEntry(id=3, content="campus accommodation information"),
    ])
    return index


def test_hybrid_search_with_empty_vector_results_matches_bm25_order():
    bm25_results = make_bm25_index().search("admissions", limit=3)
    retriever = HybridRetriever(make_bm25_index(), MockVectorIndex())

    results = retriever.search("admissions", limit=3, candidate_limit=3)

    assert [item.entry_id for item in results] == [
        item.entry_id for item in bm25_results
    ]
    assert len(results) == 1


def test_hybrid_search_falls_back_to_bm25_when_vector_search_fails(caplog):
    bm25 = make_bm25_index()
    bm25_results = bm25.search("admissions", limit=3)
    retriever = HybridRetriever(
        bm25,
        MockVectorIndex(error=ConnectionError("Qdrant unavailable")),
    )

    with caplog.at_level(logging.WARNING):
        results = retriever.search("admissions", limit=3, candidate_limit=3)

    assert [item.entry_id for item in results] == [
        item.entry_id for item in bm25_results
    ]
    assert "using BM25-only results" in caplog.text


def test_hybrid_search_fuses_bm25_and_vector_results():
    bm25 = make_bm25_index()
    vector = MockVectorIndex([
        SearchResult(2, "university degree programs", 0.9),
        SearchResult(3, "campus accommodation information", 0.8),
    ])
    retriever = HybridRetriever(bm25, vector)

    results = retriever.search("admissions", limit=3, candidate_limit=3)

    assert results[0].entry_id == 1
    assert {item.entry_id for item in results} == {1, 2, 3}
    assert results[1].score == pytest.approx(1 / 61)
    assert results[2].score == pytest.approx(1 / 62)
