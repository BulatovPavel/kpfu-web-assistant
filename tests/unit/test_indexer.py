from types import SimpleNamespace

import pytest

from backend.retrieval.indexer import index_knowledge_base


@pytest.mark.asyncio
async def test_indexer_loads_database_entries_into_both_indexes():
    entries = [object(), object()]
    result = SimpleNamespace(all=lambda: entries)

    class FakeSession:
        async def scalars(self, statement):
            return result

    class FakeBM25:
        def __init__(self):
            self.indexed = None

        def rebuild(self, indexed_entries):
            self.indexed = indexed_entries

    class FakeVector:
        def __init__(self):
            self.indexed = None

        def sync_entries(self, indexed_entries):
            self.indexed = indexed_entries

    bm25 = FakeBM25()
    vector = FakeVector()

    count = await index_knowledge_base(FakeSession(), bm25, vector)

    assert count == 2
    assert bm25.indexed == entries
    assert vector.indexed == entries
