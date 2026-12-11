import asyncio
import logging

from fastapi import APIRouter, Response, status
from sqlalchemy import text

from backend.core.config import get_settings
from backend.db.session import async_engine
from backend.utils.http_client import get_ollama_client

logger = logging.getLogger(__name__)
router = APIRouter(tags=["health"])


@router.get("/health")
async def health(response: Response):
    settings = get_settings()

    database, redis, qdrant, ollama = await asyncio.gather(
        check_database(),
        check_redis(settings.REDIS_URL),
        check_qdrant(settings.qdrant_url),
        check_ollama(settings.ollama_url, settings.LLM_MODEL),
    )
    db_ok, db_error = database
    redis_ok, redis_error = redis
    qdrant_ok, qdrant_error = qdrant
    ollama_ok, ollama_error = ollama

    all_healthy = all((db_ok, redis_ok, qdrant_ok, ollama_ok))
    response.status_code = (
        status.HTTP_200_OK
        if all_healthy
        else status.HTTP_503_SERVICE_UNAVAILABLE
    )

    return {
        "status": "healthy" if all_healthy else "unhealthy",
        "project": settings.PROJECT_NAME,
        "model": settings.LLM_MODEL,
        "debug": settings.DEBUG,
        "services": {
            "database": {"healthy": db_ok, "error": db_error},
            "redis": {"healthy": redis_ok, "error": redis_error},
            "qdrant": {"healthy": qdrant_ok, "error": qdrant_error},
            "ollama": {"healthy": ollama_ok, "error": ollama_error},
        },
    }


async def check_database():
    try:
        async with async_engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True, None
    except Exception as e:
        logger.error("Database health check failed: %s", e)
        return False, str(e)


async def check_redis(redis_url: str):
    try:
        import redis.asyncio as redis

        client = redis.from_url(
            redis_url,
            socket_connect_timeout=3,
            socket_timeout=3,
        )
        try:
            await client.ping()
        finally:
            await client.aclose()
        return True, None
    except Exception as e:
        logger.error("Redis health check failed: %s", e)
        return False, str(e)


async def check_qdrant(qdrant_url: str):
    settings = get_settings()

    def _check() -> None:
        from qdrant_client import QdrantClient

        client_kwargs = {"url": qdrant_url, "timeout": 3}
        if settings.QDRANT_API_KEY:
            client_kwargs["api_key"] = settings.QDRANT_API_KEY

        client = QdrantClient(**client_kwargs)
        try:
            client.get_collections()
        finally:
            client.close()

    try:
        await asyncio.to_thread(_check)
        return True, None
    except Exception as e:
        logger.error("Qdrant health check failed: %s", e)
        return False, str(e)


def _ollama_name_matches(requested: str, available: str) -> bool:
    return (
        requested == available
        or ":" not in requested
        and available == f"{requested}:latest"
        or ":" not in available
        and requested == f"{available}:latest"
    )


async def check_ollama(ollama_url: str, model_name: str):
    normalised_model = model_name.removeprefix("ollama/")
    tags_url = ollama_url.removesuffix("/api/generate") + "/api/tags"

    try:
        client = get_ollama_client()
        response = await client.get(tags_url, timeout=5.0)
        response.raise_for_status()
        models = [
            model.get("name")
            for model in response.json().get("models", [])
            if isinstance(model, dict)
        ]
        if not any(
            isinstance(available, str)
            and _ollama_name_matches(normalised_model, available)
            for available in models
        ):
            return False, f"Model '{normalised_model}' not found"
        return True, None
    except Exception as e:
        logger.error("Ollama health check failed: %s", e)
        return False, str(e)
