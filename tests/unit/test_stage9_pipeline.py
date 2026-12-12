import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from backend.core.models import (
    AskRequest,
    KnowledgeBaseEntryCreate,
    KnowledgeBaseEntryResponse,
)
from backend.data.cache import AnswerCacheManager
from backend.db.models import AnswerCache, KnowledgeBaseEntry
from backend.db.session import _ensure_knowledge_base_source_url
from backend.retrieval.types import SearchResult
from backend.services.pipeline import AssistantPipeline, _AnswerGenerator


def test_existing_knowledge_base_schema_gets_optional_source_url():
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        connection.exec_driver_sql(
            "CREATE TABLE knowledge_base (id INTEGER PRIMARY KEY, content TEXT NOT NULL)"
        )
        _ensure_knowledge_base_source_url(connection)

    column_names = {
        column["name"]
        for column in inspect(engine).get_columns("knowledge_base")
    }
    assert "source_url" in column_names
    engine.dispose()


def test_knowledge_base_api_models_validate_sources_and_serialize_orm_entries():
    request = KnowledgeBaseEntryCreate(
        content="  Admissions guidance  ",
        source_url=" https://kpfu.ru/admission ",
    )
    entry = KnowledgeBaseEntry(
        id=3,
        content=request.content,
        source_url=request.source_url,
    )

    response = KnowledgeBaseEntryResponse.model_validate(entry)

    assert response.content == "Admissions guidance"
    assert response.source_url == "https://kpfu.ru/admission"


@pytest.mark.asyncio
async def test_answer_cache_is_separated_by_model_and_eval_mode():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(AnswerCache.__table__.create)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    manager = AnswerCacheManager()

    async with session_factory() as session:
        await manager.set(
            session,
            "  Where is the library? ",
            "At the campus.",
            "ollama",
            "rag_only",
            "model-a",
            "sources-v1",
        )
        cached = await manager.get(
            session,
            "where is the library?",
            "ollama",
            "rag_only",
            "model-a",
            "sources-v1",
        )
        assert cached is not None
        assert cached.answer == "At the campus."
        assert cached.hits == 1
        assert await manager.get(
            session,
            "where is the library?",
            "ollama",
            "full",
            "model-a",
        ) is None
        assert await manager.get(
            session,
            "where is the library?",
            "ollama",
            "rag_only",
            "model-a",
            "sources-v2",
        ) is None
        assert await manager.stats(session) == {"entries": 1, "hits": 1}

    await engine.dispose()


@pytest.mark.asyncio
async def test_pipeline_returns_sources_and_uses_answer_cache(monkeypatch):
    class Retriever:
        async def search(self, session, query):
            return [
                SearchResult(
                    entry_id=7,
                    content="The library is in the main building.",
                    score=0.8,
                    source_url="https://kpfu.ru/library",
                )
            ]

    calls = 0

    async def generate(self, prompt):
        nonlocal calls
        calls += 1
        assert "[7] The library is in the main building." in prompt
        return "The library is in the main building [7]."

    monkeypatch.setattr(_AnswerGenerator, "_call_llm", generate)
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(AnswerCache.__table__.create)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    pipeline = AssistantPipeline(retriever=Retriever())
    request = AskRequest(
        question="Where is the library?",
        engine="ollama",
        eval_mode="rag_only",
    )

    async with session_factory() as session:
        first = await pipeline.answer(request, session)
        second = await pipeline.answer(request, session)

    assert first.sources[0].source_id == "7"
    assert first.sources[0].url == "https://kpfu.ru/library"
    assert first.validation_passed is True
    assert second.cached is True
    assert second.answer == first.answer
    assert calls == 1
    await engine.dispose()
