import csv
import io

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.deps import require_admin
from backend.core.models import (
    KnowledgeBaseEntryCreate,
    KnowledgeBaseEntryResponse,
    KnowledgeBaseImportResponse,
)
from backend.data.cache import answer_cache
from backend.db.models import KnowledgeBaseEntry, User
from backend.db.session import get_db
from backend.services.retrieval import knowledge_retriever

router = APIRouter(prefix="/admin", tags=["admin"])
_MAX_IMPORT_BYTES = 10 * 1024 * 1024


@router.get("/knowledge-base", response_model=list[KnowledgeBaseEntryResponse])
async def list_knowledge_base(
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
    _: User = Depends(require_admin),
    session: AsyncSession = Depends(get_db),
) -> list[KnowledgeBaseEntry]:
    result = await session.execute(
        select(KnowledgeBaseEntry)
        .order_by(KnowledgeBaseEntry.id)
        .offset(offset)
        .limit(limit)
    )
    return list(result.scalars().all())


@router.post(
    "/knowledge-base",
    response_model=KnowledgeBaseEntryResponse,
    status_code=status.HTTP_201_CREATED,
)
async def add_knowledge_entry(
    request: KnowledgeBaseEntryCreate,
    _: User = Depends(require_admin),
    session: AsyncSession = Depends(get_db),
) -> KnowledgeBaseEntry:
    entry = KnowledgeBaseEntry(
        content=request.content,
        source_url=request.source_url,
    )
    session.add(entry)
    await session.commit()
    await session.refresh(entry)
    await knowledge_retriever.rebuild(session)
    return entry


@router.put(
    "/knowledge-base/{entry_id}",
    response_model=KnowledgeBaseEntryResponse,
)
async def update_knowledge_entry(
    entry_id: int,
    request: KnowledgeBaseEntryCreate,
    _: User = Depends(require_admin),
    session: AsyncSession = Depends(get_db),
) -> KnowledgeBaseEntry:
    entry = await session.get(KnowledgeBaseEntry, entry_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Knowledge-base entry not found")
    entry.content = request.content
    entry.source_url = request.source_url
    await session.commit()
    await session.refresh(entry)
    await knowledge_retriever.rebuild(session)
    return entry


@router.delete(
    "/knowledge-base/{entry_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_knowledge_entry(
    entry_id: int,
    _: User = Depends(require_admin),
    session: AsyncSession = Depends(get_db),
) -> None:
    entry = await session.get(KnowledgeBaseEntry, entry_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Knowledge-base entry not found")
    await session.delete(entry)
    await session.commit()
    await knowledge_retriever.rebuild(session)


@router.post(
    "/knowledge-base/import",
    response_model=KnowledgeBaseImportResponse,
)
async def import_knowledge_base(
    request: Request,
    _: User = Depends(require_admin),
    session: AsyncSession = Depends(get_db),
) -> KnowledgeBaseImportResponse:
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > _MAX_IMPORT_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"CSV import must not exceed {_MAX_IMPORT_BYTES} bytes",
            )
        body.extend(chunk)
    try:
        text = bytes(body).decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames or "content" not in reader.fieldnames:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="CSV must include a 'content' column",
            )
        existing_result = await session.execute(select(KnowledgeBaseEntry.content))
        existing = set(existing_result.scalars().all())
        entries = []
        errors = []
        skipped = 0
        for line_number, row in enumerate(reader, start=2):
            try:
                data = KnowledgeBaseEntryCreate(
                    content=row.get("content") or "",
                    source_url=row.get("source_url") or None,
                )
            except ValidationError as error:
                errors.append(f"Row {line_number}: {error.errors()[0]['msg']}")
                continue
            if data.content in existing:
                skipped += 1
                continue
            existing.add(data.content)
            entries.append(
                KnowledgeBaseEntry(
                    content=data.content,
                    source_url=data.source_url,
                )
            )
    except UnicodeDecodeError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV must use UTF-8 encoding",
        ) from error
    except csv.Error as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid CSV: {error}",
        ) from error

    if entries:
        session.add_all(entries)
        await session.commit()
        await knowledge_retriever.rebuild(session)
    return KnowledgeBaseImportResponse(
        added=len(entries),
        skipped=skipped,
        errors=errors,
    )


@router.get("/cache")
async def get_cache_stats(
    _: User = Depends(require_admin),
    session: AsyncSession = Depends(get_db),
) -> dict[str, int]:
    return await answer_cache.stats(session)


@router.delete("/cache")
async def clear_answer_cache(
    _: User = Depends(require_admin),
    session: AsyncSession = Depends(get_db),
) -> dict[str, int]:
    return {"deleted": await answer_cache.clear(session)}
