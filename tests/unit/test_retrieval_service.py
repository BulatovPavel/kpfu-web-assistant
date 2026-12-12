from types import SimpleNamespace

import pytest

import backend.services.retrieval as retrieval_module


class FakeSession:
    def __init__(self, entries):
        self.entries = entries

    async def execute(self, _query):
        return SimpleNamespace(
            scalars=lambda: SimpleNamespace(all=lambda: self.entries)
        )


class FakeBM25Index:
    def rebuild(self, entries):
        return len(entries)


class FakeVectorIndex:
    def __init__(self, is_current):
        self.is_current = is_current
        self.expected_counts = []
        self.synced_entries = []
        self.encoder = FakeEncoder()

    def has_expected_count(self, expected_count):
        self.expected_counts.append(expected_count)
        return self.is_current

    def sync_entries(self, entries):
        self.synced_entries.append(list(entries))


class FakeEncoder:
    def __init__(self):
        self.encoded = []

    def encode(self, texts):
        self.encoded.append(texts)


class FakeHybridRetriever:
    def search(self, _query, _limit):
        return []


def make_retriever(monkeypatch, vector_index):
    monkeypatch.setattr(retrieval_module, "BM25Index", FakeBM25Index)
    monkeypatch.setattr(
        retrieval_module,
        "VectorIndex",
        lambda: vector_index,
    )
    monkeypatch.setattr(
        retrieval_module,
        "HybridRetriever",
        lambda _bm25, _vector: FakeHybridRetriever(),
    )
    return retrieval_module.KnowledgeRetriever()


@pytest.mark.asyncio
async def test_first_search_skips_vector_sync_when_qdrant_count_matches(monkeypatch):
    entries = [object(), object()]
    vector_index = FakeVectorIndex(is_current=True)
    retriever = make_retriever(monkeypatch, vector_index)

    results = await retriever.search(FakeSession(entries), "question")

    assert results == []
    assert vector_index.expected_counts == [2]
    assert vector_index.synced_entries == []


@pytest.mark.asyncio
async def test_first_search_syncs_vectors_when_qdrant_is_stale(monkeypatch):
    entries = [object(), object()]
    vector_index = FakeVectorIndex(is_current=False)
    retriever = make_retriever(monkeypatch, vector_index)

    await retriever.search(FakeSession(entries), "question")

    assert vector_index.synced_entries == [entries]


@pytest.mark.asyncio
async def test_explicit_rebuild_forces_vector_sync(monkeypatch):
    entries = [object(), object()]
    vector_index = FakeVectorIndex(is_current=True)
    retriever = make_retriever(monkeypatch, vector_index)

    await retriever.rebuild(FakeSession(entries))

    assert vector_index.expected_counts == []
    assert vector_index.synced_entries == [entries]


@pytest.mark.asyncio
async def test_warm_up_loads_embeddings_when_knowledge_base_is_nonempty(monkeypatch):
    entries = [object()]
    vector_index = FakeVectorIndex(is_current=True)
    retriever = make_retriever(monkeypatch, vector_index)

    await retriever.warm_up(FakeSession(entries))

    assert vector_index.expected_counts == [1]
    assert vector_index.synced_entries == []
    assert vector_index.encoder.encoded == [["warmup"]]
