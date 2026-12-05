import pytest

from backend.db.models import KnowledgeBaseEntry
from backend.retrieval.bm25_index import BM25Index


def make_entry(entry_id: int, content: str) -> KnowledgeBaseEntry:
    return KnowledgeBaseEntry(id=entry_id, content=content)


def test_search_on_empty_index_returns_empty_list():
    index = BM25Index()
    index.rebuild([])

    assert index.search("hello") == []


def test_search_returns_matching_entries_with_positive_scores():
    index = BM25Index()
    index.rebuild([
        make_entry(1, "hello admissions information"),
        make_entry(2, "hello university programs"),
        make_entry(3, "campus accommodation information"),
        make_entry(4, "admissions deadlines and documents"),
        make_entry(5, "university campus locations"),
    ])

    results = index.search("hello", limit=3)

    assert 1 <= len(results) <= 3
    assert all(result.score > 0 for result in results)
    assert all(result.entry_id in {1, 2} for result in results)


def test_search_for_missing_query_terms_returns_empty_list():
    index = BM25Index()
    index.rebuild([
        make_entry(1, "admissions information"),
        make_entry(2, "university programs"),
        make_entry(3, "campus accommodation"),
        make_entry(4, "application deadlines"),
        make_entry(5, "student services"),
    ])

    assert index.search("missingtoken") == []


def test_search_results_have_entry_data_and_score():
    index = BM25Index()
    index.rebuild([make_entry(7, "hello admissions information")])

    result = index.search("hello")[0]

    assert result.entry_id == 7
    assert result.content == "hello admissions information"
    assert isinstance(result.score, float)


@pytest.mark.parametrize("query", ["", "  "])
def test_search_for_empty_or_whitespace_query_returns_empty_list(query):
    index = BM25Index()
    index.rebuild([make_entry(1, "hello admissions information")])

    assert index.search(query) == []
