from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import Response

import backend.api.routes.health as health_module


@pytest.mark.parametrize(
    ("requested", "available", "expected"),
    [
        ("qwen3.5:4b", "qwen3.5:4b", True),
        ("qwen3.5:4b", "qwen3.5:4b-instruct", False),
        ("qwen3.5", "qwen3.5:latest", True),
        ("qwen3.5:latest", "qwen3.5", True),
        ("qwen", "qwen3.5:4b", False),
    ],
)
def test_ollama_name_matches(requested, available, expected):
    assert health_module._ollama_name_matches(requested, available) is expected


@pytest.mark.asyncio
async def test_check_ollama_requires_exact_model_name(monkeypatch):
    response = Mock()
    response.json.return_value = {"models": [{"name": "qwen3.5:4b-instruct"}]}
    response.raise_for_status.return_value = None
    client = Mock(get=AsyncMock(return_value=response))
    monkeypatch.setattr(health_module, "get_ollama_client", lambda: client)

    healthy, error = await health_module.check_ollama(
        "http://ollama:11434/api/generate",
        "qwen3.5:4b",
    )

    assert healthy is False
    assert error == "Model 'qwen3.5:4b' not found"
    client.get.assert_awaited_once_with(
        "http://ollama:11434/api/tags",
        timeout=5.0,
    )


@pytest.mark.asyncio
async def test_check_ollama_strips_provider_prefix(monkeypatch):
    response = Mock()
    response.json.return_value = {"models": [{"name": "qwen3.5:4b"}]}
    response.raise_for_status.return_value = None
    client = Mock(get=AsyncMock(return_value=response))
    monkeypatch.setattr(health_module, "get_ollama_client", lambda: client)

    healthy, error = await health_module.check_ollama(
        "http://ollama:11434/api/generate",
        "ollama/qwen3.5:4b",
    )

    assert (healthy, error) == (True, None)


@pytest.mark.asyncio
async def test_check_ollama_reports_connection_errors(monkeypatch):
    client = Mock(get=AsyncMock(side_effect=httpx.ConnectError("offline")))
    monkeypatch.setattr(health_module, "get_ollama_client", lambda: client)

    healthy, error = await health_module.check_ollama(
        "http://ollama:11434/api/generate",
        "qwen3.5:4b",
    )

    assert healthy is False
    assert error == "offline"


@pytest.mark.asyncio
async def test_health_returns_503_when_any_service_is_unhealthy(monkeypatch):
    async def healthy(*_args):
        return True, None

    async def unhealthy(*_args):
        return False, "offline"

    monkeypatch.setattr(health_module, "check_database", healthy)
    monkeypatch.setattr(health_module, "check_redis", healthy)
    monkeypatch.setattr(health_module, "check_qdrant", unhealthy)
    monkeypatch.setattr(health_module, "check_ollama", healthy)
    response = Response()

    result = await health_module.health(response)

    assert response.status_code == 503
    assert result["status"] == "unhealthy"
    assert result["services"]["qdrant"] == {
        "healthy": False,
        "error": "offline",
    }


@pytest.mark.asyncio
async def test_health_returns_200_when_all_services_are_healthy(monkeypatch):
    async def healthy(*_args):
        return True, None

    monkeypatch.setattr(health_module, "check_database", healthy)
    monkeypatch.setattr(health_module, "check_redis", healthy)
    monkeypatch.setattr(health_module, "check_qdrant", healthy)
    monkeypatch.setattr(health_module, "check_ollama", healthy)
    response = Response()

    result = await health_module.health(response)

    assert response.status_code == 200
    assert result["status"] == "healthy"
    assert all(
        service["healthy"] for service in result["services"].values()
    )
