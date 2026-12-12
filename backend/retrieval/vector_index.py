from collections.abc import Iterable
from typing import Any, Protocol

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointIdsList, PointStruct, VectorParams

from backend.core.config import get_settings
from backend.data.embeddings import embedding_model
from backend.db.models import KnowledgeBaseEntry
from backend.retrieval.types import SearchResult


class EmbeddingEncoder(Protocol):
    def encode(self, texts: list[str]) -> Any: ...


class VectorIndex:
    """Qdrant-backed dense-vector index for knowledge-base chunks."""

    def __init__(
        self,
        collection_name: str | None = None,
        client: QdrantClient | None = None,
        encoder: EmbeddingEncoder | None = None,
    ) -> None:
        settings = get_settings()
        self.collection_name = collection_name or settings.QDRANT_COLLECTION_NAME
        self.client = client or QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.QDRANT_API_KEY,
            check_compatibility=False,
        )
        self.encoder = encoder or embedding_model

    def upsert_entries(
        self,
        entries: Iterable[KnowledgeBaseEntry],
        batch_size: int = 64,
    ) -> int:
        """Embed and upsert database entries in bounded batches."""
        if batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

        inserted = 0
        batch = []
        for entry in entries:
            batch.append(entry)
            if len(batch) == batch_size:
                inserted += self._upsert_batch(batch)
                batch.clear()
        if batch:
            inserted += self._upsert_batch(batch)
        return inserted

    def sync_entries(
        self,
        entries: Iterable[KnowledgeBaseEntry],
        batch_size: int = 64,
    ) -> int:
        """Upsert current chunks and remove points no longer in the database."""
        current_entries = list(entries)
        if not current_entries:
            raise ValueError("Cannot synchronize an empty knowledge base")

        self.upsert_entries(current_entries, batch_size=batch_size)
        current_ids = {entry.id for entry in current_entries}
        stale_ids = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=512,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            stale_ids.extend(
                point.id for point in points if point.id not in current_ids
            )
            if offset is None:
                break

        if stale_ids:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=PointIdsList(points=stale_ids),
                wait=True,
            )
        return len(current_entries)

    def has_expected_count(self, expected_count: int) -> bool:
        if not self.client.collection_exists(self.collection_name):
            return False
        return (
            self.client.count(
                collection_name=self.collection_name,
                exact=True,
            ).count
            == expected_count
        )

    def _upsert_batch(self, entries: list[KnowledgeBaseEntry]) -> int:
        for entry in entries:
            if entry.id is None:
                raise ValueError("KnowledgeBaseEntry.id must be set before indexing")
            if not isinstance(entry.content, str) or not entry.content.strip():
                raise ValueError(
                    f"Knowledge-base entry {entry.id} has empty or invalid content"
                )

        vectors = self.encoder.encode([entry.content for entry in entries])
        if len(vectors) != len(entries):
            raise RuntimeError(
                "Embedding model returned a different number of vectors "
                "than input chunks"
            )
        if len(vectors) == 0 or len(vectors[0]) == 0:
            raise RuntimeError("Embedding model returned an empty vector")

        vector_size = len(vectors[0])
        self._ensure_collection(vector_size)
        points = []
        for entry, vector in zip(entries, vectors, strict=True):
            if len(vector) != vector_size:
                raise RuntimeError("Embedding model returned inconsistent vector sizes")
            payload = {"entry_id": entry.id, "content": entry.content}
            source_url = getattr(entry, "source_url", None)
            if source_url:
                payload["source_url"] = source_url
            points.append(PointStruct(
                id=entry.id,
                vector=[float(value) for value in vector],
                payload=payload,
            ))
        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )
        return len(points)

    def _ensure_collection(self, vector_size: int) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE,
                ),
            )
            return

        collection = self.client.get_collection(self.collection_name)
        vectors = collection.config.params.vectors
        if isinstance(vectors, dict):
            raise TypeError(
                f"Collection {self.collection_name!r} uses named vectors; "
                "VectorIndex expects one unnamed vector"
            )
        if vectors.size != vector_size:
            raise ValueError(
                f"Collection {self.collection_name!r} has vector size "
                f"{vectors.size}; embedding model returned {vector_size}"
            )

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        """Return the nearest chunks from Qdrant."""
        if limit < 1:
            raise ValueError("limit must be a positive integer")
        if not query or not query.strip():
            return []
        if not self.client.collection_exists(self.collection_name):
            raise RuntimeError(
                f"Qdrant collection {self.collection_name!r} does not exist; "
                "index the knowledge base before searching"
            )

        vectors = self.encoder.encode([query])
        if len(vectors) != 1 or not len(vectors[0]):
            raise RuntimeError("Embedding model did not return a query vector")
        query_vector = [float(value) for value in vectors[0]]
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )

        results = []
        for point in response.points:
            payload = point.payload
            if not isinstance(payload, dict):
                raise TypeError("Qdrant result is missing its payload")
            entry_id = payload.get("entry_id")
            content = payload.get("content")
            if not isinstance(entry_id, int) or not isinstance(content, str):
                raise TypeError("Qdrant result payload has an invalid chunk shape")
            results.append(SearchResult(
                entry_id=entry_id,
                content=content,
                score=float(point.score),
                source_url=str(payload.get("source_url") or ""),
            ))
        return results

    def close(self) -> None:
        self.client.close()
