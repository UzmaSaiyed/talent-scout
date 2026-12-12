from unittest.mock import Mock

import pytest
from langchain_core.language_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from src import llm


@pytest.fixture(autouse=True)
def fake_env(monkeypatch):
    """Use fake settings, and never read the real .env."""
    monkeypatch.setattr(llm, "load_dotenv", Mock())
    monkeypatch.setenv("LLM_MODEL", "main-model")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "backup-model")


def test_load_model_settings(monkeypatch):
    init = Mock()
    monkeypatch.setattr(llm, "init_chat_model", init)
    llm.load_model("LLM_MODEL")
    init.assert_called_once_with(
        "main-model", model_provider="google_genai", timeout=60, max_retries=2
    )


@pytest.mark.parametrize("name", ["LLM_MODEL", "LLM_FALLBACK_MODEL"])
def test_get_llm_names_missing_variable(monkeypatch, name):
    monkeypatch.setattr(llm, "init_chat_model", Mock())
    monkeypatch.setenv(name, "")
    with pytest.raises(RuntimeError, match=f"{name} is not set"):
        llm.get_llm()


def test_get_models_returns_main_then_fallback(monkeypatch):
    monkeypatch.setattr(llm, "init_chat_model", lambda name, **kwargs: name)
    assert llm.get_models() == ("main-model", "backup-model")


def test_get_llm_uses_fallback_when_main_model_fails(monkeypatch):
    def fail(_):
        raise RuntimeError("main model down")

    models = {
        "main-model": RunnableLambda(fail),
        "backup-model": FakeListChatModel(responses=["from backup"]),
    }
    monkeypatch.setattr(llm, "init_chat_model", lambda name, **kwargs: models[name])
    assert llm.get_llm().invoke("hi").content == "from backup"
