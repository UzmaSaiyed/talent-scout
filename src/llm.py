"""The chat model used by every LLM node."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableWithFallbacks

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def load_model(env_name: str) -> BaseChatModel:
    """Create the chat model named by an environment variable."""
    model = os.getenv(env_name, "").strip()
    if not model:
        raise RuntimeError(f"{env_name} is not set (add it to .env)")
    return init_chat_model(
        model,
        # Without this, LangChain sends Gemini names to Vertex AI, which we don't use.
        model_provider="google_genai",
        timeout=60,
        # For Google this counts total attempts, so it means one retry.
        max_retries=2,
    )


def get_models() -> tuple[BaseChatModel, BaseChatModel]:
    """Return the main and the fallback model, for callers that decide when to switch."""
    load_dotenv(ENV_PATH)
    return load_model("LLM_MODEL"), load_model("LLM_FALLBACK_MODEL")


def get_llm() -> RunnableWithFallbacks:
    """Return the main model, with the fallback used if a call to it fails."""
    main, fallback = get_models()
    return main.with_fallbacks([fallback])
