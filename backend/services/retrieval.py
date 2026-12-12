import asyncio
import logging

from qdrant_client.http.exceptions import ResponseHandlingException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.db.models import KnowledgeBaseEntry
from backend.retrieval.bm25_index import BM25Index
from backend.retrieval.hybrid_retriever import HybridRetriever
from backend.retrieval.vector_index import VectorIndex

logger = logging.getLogger(__name__)


class KnowledgeRetriever:
    def __init__(self) -> None:
        self.bm25_index = BM25Index()
        self.vector_index = VectorIndex()
        self.hybrid_retriever = HybridRetriever(
            self.bm25_index,
            self.vector_index,
        )
        self._lock = asyncio.Lock()
        self._initialized = False
        self._entry_count = 0

    async def warm_up(self, session: AsyncSession) -> None:
        if not self._initialized:
            await self.rebuild(session, force_vector_sync=False)
        if self._entry_count:
            await asyncio.to_thread(
                self.vector_index.encoder.encode,
                ["warmup"],
            )

    async def rebuild(
        self,
        session: AsyncSession,
        *,
        force_vector_sync: bool = True,
    ) -> int:
        result = await session.execute(
            select(KnowledgeBaseEntry).order_by(KnowledgeBaseEntry.id)
        )
        entries = list(result.scalars().all())
        async with self._lock:
            indexed = self.bm25_index.rebuild(entries)
            self._entry_count = indexed
            if entries:
                try:
                    is_current = (
                        not force_vector_sync
                        and await asyncio.to_thread(
                            self.vector_index.has_expected_count,
                            len(entries),
                        )
                    )
                    if not is_current:
                        await asyncio.to_thread(
                            self.vector_index.sync_entries,
                            entries,
                        )
                except (ConnectionError, ResponseHandlingException) as error:
                    logger.warning(
                        "Could not synchronize Qdrant; BM25 remains available: %s",
                        error,
                    )
            self._initialized = True
        return indexed

    async def search(
        self,
        session: AsyncSession,
        query: str,
        limit: int = 5,
    ):
        if not self._initialized:
            await self.rebuild(session, force_vector_sync=False)
        async with self._lock:
            if not self._entry_count:
                return []
            return await asyncio.to_thread(
                self.hybrid_retriever.search,
                query,
                limit,
            )

    def close(self) -> None:
        self.vector_index.close()


knowledge_retriever = KnowledgeRetriever()
