import asyncio

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.db.models import KnowledgeBaseEntry
from backend.retrieval.bm25_index import BM25Index
from backend.retrieval.vector_index import VectorIndex


async def index_knowledge_base(
    session: AsyncSession,
    bm25_index: BM25Index,
    vector_index: VectorIndex,
) -> int:
    """Load current database chunks into BM25 and Qdrant indexes."""
    result = await session.scalars(
        select(KnowledgeBaseEntry).order_by(KnowledgeBaseEntry.id)
    )
    entries = list(result.all())
    if not entries:
        raise ValueError("Cannot index an empty knowledge base")

    await asyncio.to_thread(vector_index.sync_entries, entries)
    bm25_index.rebuild(entries)
    return len(entries)
