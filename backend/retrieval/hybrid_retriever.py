import logging

from qdrant_client.http.exceptions import ResponseHandlingException

from backend.retrieval.bm25_index import BM25Index
from backend.retrieval.types import SearchResult
from backend.retrieval.vector_index import VectorIndex

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    bm25_results: list[SearchResult],
    vector_results: list[SearchResult],
    k: int = 60,
    limit: int | None = None,
) -> list[SearchResult]:
    """Fuse BM25 and vector rankings, preferring BM25 content on ID conflicts."""
    if k < 1:
        raise ValueError("k must be a positive integer")
    if limit is not None and limit < 1:
        raise ValueError("limit must be a positive integer")

    fused: dict[int, tuple[str, str, float]] = {}
    for ranking in (bm25_results, vector_results):
        for rank, result in enumerate(ranking, start=1):
            previous_content, previous_url, previous_score = fused.get(
                result.entry_id,
                (result.content, result.source_url, 0.0),
            )
            fused[result.entry_id] = (
                previous_content,
                previous_url or result.source_url,
                previous_score + 1.0 / (k + rank),
            )

    ranked_results = sorted(
        (
            SearchResult(
                entry_id=entry_id,
                content=content,
                score=score,
                source_url=source_url,
            )
            for entry_id, (content, source_url, score) in fused.items()
        ),
        key=lambda result: (-result.score, result.entry_id),
    )
    return ranked_results[:limit]


class HybridRetriever:
    """Combine lexical and semantic rankings using Reciprocal Rank Fusion."""

    def __init__(
        self,
        bm25_index: BM25Index,
        vector_index: VectorIndex,
        rrf_k: int = 60,
    ) -> None:
        if rrf_k < 1:
            raise ValueError("rrf_k must be a positive integer")
        self.bm25_index = bm25_index
        self.vector_index = vector_index
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        limit: int = 5,
        candidate_limit: int | None = None,
    ) -> list[SearchResult]:
        """Return deduplicated results fused from BM25 and Qdrant rankings."""
        if limit < 1:
            raise ValueError("limit must be a positive integer")
        candidates = candidate_limit if candidate_limit is not None else max(limit * 3, limit)
        if candidates < limit:
            raise ValueError("candidate_limit must be at least limit")

        bm25_results = self.bm25_index.search(query, limit=candidates)
        try:
            if not self.vector_index.client.collection_exists(
                self.vector_index.collection_name
            ):
                logger.info("Qdrant collection is not initialized; using BM25 only")
                vector_results = []
            else:
                vector_results = self.vector_index.search(query, limit=candidates)
        except (ConnectionError, ResponseHandlingException) as error:
            logger.warning(
                "Vector search failed; using BM25-only results: %s",
                error,
            )
            vector_results = []

        return reciprocal_rank_fusion(
            bm25_results,
            vector_results,
            k=self.rrf_k,
            limit=limit,
        )
