import pytest

from backend.retrieval.hybrid_retriever import reciprocal_rank_fusion
from backend.retrieval.types import SearchResult


def result(entry_id: int, content: str | None = None) -> SearchResult:
    return SearchResult(
        entry_id=entry_id,
        content=content or f"chunk-{entry_id}",
        score=1.0,
    )


def test_reciprocal_rank_fusion_of_empty_rankings_is_empty():
    assert reciprocal_rank_fusion([], []) == []


@pytest.mark.parametrize(
    "bm25_results,vector_results,entry_id",
    [
        ([result(1)], [], 1),
        ([], [result(2)], 2),
    ],
)
def test_reciprocal_rank_fusion_handles_a_single_ranking(
    bm25_results,
    vector_results,
    entry_id,
):
    fused = reciprocal_rank_fusion(bm25_results, vector_results)

    assert [item.entry_id for item in fused] == [entry_id]
    assert fused[0].score == pytest.approx(1 / 61)


def test_reciprocal_rank_fusion_combines_duplicate_entries():
    fused = reciprocal_rank_fusion([result(1)], [result(1)])

    assert [item.entry_id for item in fused] == [1]
    assert fused[0].score == pytest.approx(2 / 61)


def test_reciprocal_rank_fusion_ranks_shared_entry_first():
    fused = reciprocal_rank_fusion(
        [result(1), result(2)],
        [result(2), result(3)],
    )

    assert [item.entry_id for item in fused] == [2, 1, 3]


def test_reciprocal_rank_fusion_prefers_bm25_content_on_id_conflict():
    fused = reciprocal_rank_fusion(
        [result(1, "bm25 content")],
        [result(1, "vector content")],
    )

    assert fused[0].content == "bm25 content"


def test_reciprocal_rank_fusion_uses_k_60_by_default():
    fused = reciprocal_rank_fusion([result(1)], [])

    assert fused[0].score == pytest.approx(1 / 61)


@pytest.mark.parametrize("k", [0, -1])
def test_reciprocal_rank_fusion_rejects_non_positive_k(k):
    with pytest.raises(ValueError, match="k"):
        reciprocal_rank_fusion([], [], k=k)
