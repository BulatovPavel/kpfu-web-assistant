from types import SimpleNamespace

import numpy as np
import pytest

from backend.db.models import KnowledgeBaseEntry
from backend.retrieval.vector_index import VectorIndex


class FakeEncoder:
    def encode(self, texts):
        return [[float(len(text)), 1.0] for text in texts]


class FakeQdrant:
    def __init__(self):
        self.collections = {}
        self.points = {}
        self.closed = False

    def collection_exists(self, collection_name):
        return collection_name in self.collections

    def create_collection(self, collection_name, vectors_config):
        self.collections[collection_name] = vectors_config
        self.points[collection_name] = {}

    def get_collection(self, collection_name):
        return SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(vectors=self.collections[collection_name])
            )
        )

    def upsert(self, collection_name, points, wait):
        self.points[collection_name].update({point.id: point for point in points})

    def query_points(self, collection_name, query, limit, with_payload):
        point = next(iter(self.points[collection_name].values()))
        return SimpleNamespace(
            points=[SimpleNamespace(payload=point.payload, score=0.9)]
        )

    def scroll(
        self,
        collection_name,
        limit,
        offset,
        with_payload,
        with_vectors,
    ):
        return list(self.points[collection_name].values()), None

    def delete(self, collection_name, points_selector, wait):
        for point_id in points_selector.points:
            self.points[collection_name].pop(point_id, None)

    def close(self):
        self.closed = True


def make_entry(
    entry_id: int,
    content: str,
    source_url: str | None = None,
) -> KnowledgeBaseEntry:
    return KnowledgeBaseEntry(id=entry_id, content=content, source_url=source_url)


def test_vector_index_creates_collection_and_upserts_chunks():
    client = FakeQdrant()
    index = VectorIndex(
        collection_name="test_chunks",
        client=client,
        encoder=FakeEncoder(),
    )

    count = index.upsert_entries([
        make_entry(4, "Страница о поступлении"),
        make_entry(5, "Страница о расписании"),
    ])

    assert count == 2
    assert set(client.points["test_chunks"]) == {4, 5}
    assert client.points["test_chunks"][4].payload == {
        "entry_id": 4,
        "content": "Страница о поступлении",
    }


def test_vector_index_accepts_numpy_embedding_output():
    class NumpyEncoder:
        def encode(self, texts):
            return np.array([[float(len(text)), 1.0] for text in texts])

    client = FakeQdrant()
    index = VectorIndex(
        collection_name="test_chunks",
        client=client,
        encoder=NumpyEncoder(),
    )

    assert index.upsert_entries([make_entry(4, "Chunk")]) == 1
    assert client.points["test_chunks"][4].vector == [5.0, 1.0]


def test_vector_index_search_returns_chunk_payload():
    client = FakeQdrant()
    index = VectorIndex(
        collection_name="test_chunks",
        client=client,
        encoder=FakeEncoder(),
    )
    index.upsert_entries([make_entry(4, "Страница о поступлении")])

    result = index.search("Как поступить?")

    assert len(result) == 1
    assert result[0].entry_id == 4
    assert result[0].content == "Страница о поступлении"
    assert result[0].score == pytest.approx(0.9)


def test_vector_index_preserves_source_url():
    client = FakeQdrant()
    index = VectorIndex(
        collection_name="test_chunks",
        client=client,
        encoder=FakeEncoder(),
    )
    index.upsert_entries([
        make_entry(4, "Library information", "https://kpfu.ru/library")
    ])

    result = index.search("library")[0]

    assert result.source_url == "https://kpfu.ru/library"


def test_vector_index_is_idempotent_for_same_point_ids():
    client = FakeQdrant()
    index = VectorIndex(
        collection_name="test_chunks",
        client=client,
        encoder=FakeEncoder(),
    )
    index.upsert_entries([make_entry(4, "Старая версия")])

    index.upsert_entries([make_entry(4, "Обновлённая версия")])

    assert len(client.points["test_chunks"]) == 1
    assert client.points["test_chunks"][4].payload["content"] == "Обновлённая версия"


def test_vector_index_sync_removes_chunks_absent_from_database():
    client = FakeQdrant()
    index = VectorIndex(
        collection_name="test_chunks",
        client=client,
        encoder=FakeEncoder(),
    )
    index.upsert_entries([
        make_entry(4, "Чанк останется"),
        make_entry(5, "Устаревший чанк"),
    ])

    count = index.sync_entries([make_entry(4, "Чанк останется")])

    assert count == 1
    assert set(client.points["test_chunks"]) == {4}


def test_vector_index_requires_collection_before_search():
    index = VectorIndex(
        collection_name="missing",
        client=FakeQdrant(),
        encoder=FakeEncoder(),
    )

    with pytest.raises(RuntimeError, match="does not exist"):
        index.search("question")


def test_vector_index_rejects_embedding_dimension_mismatch():
    client = FakeQdrant()
    index = VectorIndex(
        collection_name="test_chunks",
        client=client,
        encoder=FakeEncoder(),
    )
    index.upsert_entries([make_entry(4, "one")])

    class DifferentSizeEncoder:
        def encode(self, texts):
            return [[1.0, 2.0, 3.0] for _ in texts]

    index.encoder = DifferentSizeEncoder()
    with pytest.raises(ValueError, match="vector size"):
        index.upsert_entries([make_entry(5, "two")])
