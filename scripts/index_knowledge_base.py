#!/usr/bin/env python3
"""Build the in-memory BM25 and persistent Qdrant indexes from the database."""

import asyncio
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.db.session import AsyncSessionLocal, dispose_engine
from backend.retrieval.bm25_index import BM25Index
from backend.retrieval.indexer import index_knowledge_base
from backend.retrieval.vector_index import VectorIndex

logger = logging.getLogger("index_knowledge_base")


async def main() -> None:
    bm25_index = BM25Index()
    vector_index = VectorIndex()
    try:
        async with AsyncSessionLocal() as session:
            indexed = await index_knowledge_base(
                session,
                bm25_index,
                vector_index,
            )
        logger.info("Indexed %d knowledge-base chunks", indexed)
    finally:
        vector_index.close()
        await dispose_engine()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    asyncio.run(main())
