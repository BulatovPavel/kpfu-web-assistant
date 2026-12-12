import hashlib
import json

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.db.models import AnswerCache


class AnswerCacheManager:
    """Persistent cache for answers, separated by model and evaluation mode."""

    @staticmethod
    def _key(
        question: str,
        engine: str,
        eval_mode: str,
        model: str,
        cache_key_extra: str,
    ) -> str:
        payload = json.dumps(
            [
                question.strip().casefold(),
                engine,
                eval_mode,
                model,
                cache_key_extra,
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    async def get(
        self,
        session: AsyncSession,
        question: str,
        engine: str,
        eval_mode: str,
        model: str,
        cache_key_extra: str = "",
    ) -> AnswerCache | None:
        cache_id = self._key(
            question,
            engine,
            eval_mode,
            model,
            cache_key_extra,
        )
        result = await session.execute(
            select(AnswerCache).where(AnswerCache.id == cache_id)
        )
        entry = result.scalar_one_or_none()
        if entry is not None:
            entry.hits += 1
            await session.commit()
        return entry

    async def set(
        self,
        session: AsyncSession,
        question: str,
        answer: str,
        engine: str,
        eval_mode: str,
        model: str,
        cache_key_extra: str = "",
    ) -> AnswerCache:
        cache_id = self._key(
            question,
            engine,
            eval_mode,
            model,
            cache_key_extra,
        )
        entry = AnswerCache(
            id=cache_id,
            question=question,
            answer=answer,
            engine_used=engine,
            eval_mode=eval_mode,
            model_used=model,
            hits=0,
        )
        await session.merge(entry)
        await session.commit()
        return entry

    async def clear(self, session: AsyncSession) -> int:
        result = await session.execute(delete(AnswerCache))
        await session.commit()
        return result.rowcount or 0

    async def stats(self, session: AsyncSession) -> dict[str, int]:
        total, hits = (
            await session.execute(
                select(
                    func.count(AnswerCache.id),
                    func.coalesce(func.sum(AnswerCache.hits), 0),
                )
            )
        ).one()
        return {"entries": int(total), "hits": int(hits)}


answer_cache = AnswerCacheManager()
