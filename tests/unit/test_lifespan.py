import pytest

import backend.api.main as main_module


@pytest.mark.asyncio
async def test_lifespan_closes_ollama_clients_and_database(monkeypatch):
    events = []

    monkeypatch.setattr(
        main_module,
        "configure_logging",
        lambda _settings: events.append("logging"),
    )

    async def create_tables():
        events.append("create_tables")

    async def close_ollama_clients():
        events.append("close_ollama")

    async def dispose_engine():
        events.append("dispose_database")

    monkeypatch.setattr(main_module, "create_tables", create_tables)
    monkeypatch.setattr(main_module, "close_ollama_clients", close_ollama_clients)
    monkeypatch.setattr(main_module, "dispose_engine", dispose_engine)

    async with main_module.lifespan(main_module.app):
        events.append("application")

    assert events == [
        "logging",
        "create_tables",
        "application",
        "close_ollama",
        "dispose_database",
    ]
