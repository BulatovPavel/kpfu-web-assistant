#!/usr/bin/env python3
"""Clean and import knowledge chunks from JSONL into the application database."""

import argparse
import asyncio
import html
import json
import logging
import re
import sys
import unicodedata
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.db.models import KnowledgeBaseEntry
from backend.db.session import AsyncSessionLocal, create_tables, dispose_engine

logger = logging.getLogger("load_knowledge_base")

_KPFU_HEADER_PREFIX = re.compile(
    r"^Вход\b.{0,500}?\bИнституты и факультеты\b\s*",
    re.IGNORECASE,
)
_EDUCATION_BREADCRUMB_PREFIX = re.compile(
    r"^Главная\s*[\\/›»]\s*Образование\s*[\\/›»]\s*",
    re.IGNORECASE,
)


def clean_chunk(content: str) -> str:
    """Normalize a chunk and remove the known KFU header and breadcrumb prefix."""
    cleaned = html.unescape(content)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = _KPFU_HEADER_PREFIX.sub("", cleaned, count=1)
    cleaned = _EDUCATION_BREADCRUMB_PREFIX.sub("", cleaned, count=1)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    return cleaned.strip()


def read_clean_chunks(path: Path):
    """Yield unique non-empty cleaned chunks from a JSONL file."""
    seen = set()

    with path.open(encoding="utf-8") as input_file:
        for line_number, raw_line in enumerate(input_file, start=1):
            if not raw_line.strip():
                continue

            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path}:{line_number}: invalid JSON: {error.msg}"
                ) from error

            if not isinstance(record, dict) or not isinstance(
                record.get("content"), str
            ):
                raise ValueError(
                    f"{path}:{line_number}: expected an object with string 'content'"
                )

            content = clean_chunk(record["content"])
            if not content or content in seen:
                continue

            seen.add(content)
            yield content


async def insert_batch(
    session: AsyncSession,
    content_batch: list[str],
) -> tuple[int, int]:
    """Insert chunks absent from the database; return inserted and existing counts."""
    async with session.begin():
        result = await session.scalars(
            select(KnowledgeBaseEntry.content).where(
                KnowledgeBaseEntry.content.in_(content_batch)
            )
        )
        existing = set(result.all())
        new_contents = [
            content for content in content_batch if content not in existing
        ]
        session.add_all(
            KnowledgeBaseEntry(content=content) for content in new_contents
        )

    return len(new_contents), len(content_batch) - len(new_contents)


async def import_chunks(path: Path, batch_size: int) -> tuple[int, int]:
    await create_tables()
    inserted_total = 0
    existing_total = 0
    batch = []

    try:
        async with AsyncSessionLocal() as session:
            for content in read_clean_chunks(path):
                batch.append(content)
                if len(batch) == batch_size:
                    inserted, existing = await insert_batch(session, batch)
                    inserted_total += inserted
                    existing_total += existing
                    batch.clear()

            if batch:
                inserted, existing = await insert_batch(session, batch)
                inserted_total += inserted
                existing_total += existing
    finally:
        await dispose_engine()

    return inserted_total, existing_total


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Clean JSONL knowledge chunks and import them into the database."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "import" / "knowledge_chunks.jsonl",
        help="Input JSONL file",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="Number of chunks to check and insert per batch",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    inserted, existing = asyncio.run(import_chunks(args.input, args.batch_size))
    logger.info(
        "Import complete: inserted %d chunks; skipped %d already in the database",
        inserted,
        existing,
    )


if __name__ == "__main__":
    main()