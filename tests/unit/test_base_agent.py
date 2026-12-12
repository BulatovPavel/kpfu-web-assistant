from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

import backend.agents.base as base_module
from backend.agents.base import Agent, BaseAgent
from backend.core.exceptions import ModelNotLoadedError


class ConcreteAgent(Agent):
    hf_model_setting = "HF_CRITIC_MODEL"
    ollama_model_setting = "CRITIC_MODEL"

    async def process(self, state):
        return state


def configure_settings(monkeypatch, **overrides):
    values = {
        "AGENT_ENGINE": "ollama",
        "HF_CRITIC_MODEL": "test/hf-model",
        "CRITIC_MODEL": "test-ollama-model",
        "LLM_MODEL": "test-default-model",
        "FALLBACK_TO_HF_ON_ERROR": True,
        "ollama_url": "http://ollama.test/api/generate",
    }
    values.update(overrides)
    settings = SimpleNamespace(**values)
    monkeypatch.setattr(base_module, "get_settings", lambda: settings)
    return settings


def make_agent(monkeypatch, **settings):
    configure_settings(monkeypatch, **settings)
    return ConcreteAgent(engine="ollama")


def test_base_agent_process_is_abstract():
    assert "process" in BaseAgent.__abstractmethods__


@pytest.mark.parametrize(
    "hf_model",
    [
        "test/hf-model",
        "",
        None,
    ],
)
def test_auto_engine_tries_ollama_before_fallback(monkeypatch, hf_model):
    configure_settings(monkeypatch, HF_CRITIC_MODEL=hf_model)
    agent = ConcreteAgent(engine="auto")

    assert agent.engine == "ollama"


def test_huggingface_engine_falls_back_to_ollama_without_model(monkeypatch, caplog):
    configure_settings(monkeypatch, HF_CRITIC_MODEL="")

    agent = ConcreteAgent(engine="huggingface")

    assert agent.engine == "ollama"
    assert "falling back to ollama" in caplog.text


def test_ollama_engine_is_preserved(monkeypatch):
    configure_settings(monkeypatch)

    agent = ConcreteAgent(engine="ollama")

    assert agent.engine == "ollama"


def test_unknown_engine_falls_back_to_ollama_with_warning(monkeypatch, caplog):
    configure_settings(monkeypatch)

    agent = ConcreteAgent(engine="google")

    assert agent.engine == "ollama"
    assert "unknown engine='google'" in caplog.text


@pytest.mark.asyncio
async def test_call_llm_pins_ollama_seed_to_42(monkeypatch):
    agent = make_agent(monkeypatch)
    response = Mock()
    response.json.return_value = {"response": " generated text "}
    response.raise_for_status.return_value = None
    client = Mock()
    client.post = AsyncMock(return_value=response)
    get_client = Mock(return_value=client)
    monkeypatch.setattr(base_module, "get_ollama_client", get_client)
    agent.model_name = "test-ollama-model"
    agent.max_new_tokens = 128

    result = await agent._call_llm("test prompt")

    assert result == "generated text"
    get_client.assert_called_once_with()
    client.post.assert_awaited_once_with(
        "http://ollama.test/api/generate",
        json={
            "model": "test-ollama-model",
            "prompt": "test prompt",
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0.0,
                "seed": 42,
                "num_predict": 128,
            },
        },
    )


@pytest.mark.asyncio
async def test_call_llm_falls_back_to_configured_huggingface_model(monkeypatch):
    configure_settings(monkeypatch, AGENT_ENGINE="auto")
    agent = ConcreteAgent()
    assert agent.engine == "ollama"
    agent.model_name = "test-ollama-model"
    response = Mock(generate=AsyncMock(return_value="HF response"))
    monkeypatch.setattr(base_module, "get_hf_llm", lambda _model: response)

    client = Mock()
    client.post = AsyncMock(side_effect=httpx.ConnectError("offline"))
    monkeypatch.setattr(base_module, "get_ollama_client", lambda: client)
    sleep = AsyncMock()
    monkeypatch.setattr("backend.utils.async_utils.asyncio.sleep", sleep)

    result = await agent._call_llm("test prompt")

    assert result == "HF response"
    assert client.post.await_count == 3
    response.generate.assert_awaited_once_with(
        "test prompt",
        max_new_tokens=512,
        temperature=0.0,
        seed=42,
    )
    assert sleep.await_count == 2


@pytest.mark.asyncio
async def test_call_llm_does_not_fallback_when_disabled(monkeypatch):
    agent = make_agent(monkeypatch, FALLBACK_TO_HF_ON_ERROR=False)
    agent.model_name = "test-ollama-model"
    client = Mock()
    client.post = AsyncMock(side_effect=httpx.ConnectError("offline"))
    monkeypatch.setattr(base_module, "get_ollama_client", lambda: client)
    sleep = AsyncMock()
    monkeypatch.setattr("backend.utils.async_utils.asyncio.sleep", sleep)
    hf_factory = Mock()
    monkeypatch.setattr(base_module, "get_hf_llm", hf_factory)

    with pytest.raises(httpx.ConnectError):
        await agent._call_llm("test prompt")

    assert client.post.await_count == 3
    hf_factory.assert_not_called()


@pytest.mark.asyncio
async def test_call_llm_raises_model_not_loaded_without_hf_instance(
    monkeypatch,
):
    configure_settings(monkeypatch, HF_CRITIC_MODEL="test/hf-model")
    agent = ConcreteAgent(engine="huggingface")
    assert agent.engine == "huggingface"
    agent.hf_llm = None
    sleep = AsyncMock()
    monkeypatch.setattr("backend.utils.async_utils.asyncio.sleep", sleep)

    with pytest.raises(ModelNotLoadedError):
        await agent._call_llm("test prompt")

    assert sleep.await_count == 2
