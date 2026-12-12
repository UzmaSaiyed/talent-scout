"""The chat model used by every LLM node, with its rate-limit handling and run notes."""

import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google.genai.errors import APIError
from google.genai.types import HttpOptions, HttpRetryOptions
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.outputs import ChatResult
from langchain_core.runnables import RunnableWithFallbacks
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import GoogleRateLimitError

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"

# One wait per retry, so this also sets the limit of 3 retries. Gemini's limits are per
# minute, so shorter waits would only use up the retries.
RATE_LIMIT_DELAYS_SECONDS = (10, 20, 40)
# A longer wait than this usually means the daily quota is used up, so switch model instead.
MAX_RETRY_AFTER_SECONDS = 120
# The client's own quick retry, for errors that often clear at once. Without 429, because
# the client would repeat the call after about a second and use up more of the limit.
CLIENT_RETRIES = HttpRetryOptions(attempts=2, http_status_codes=[408, 500, 502, 503, 504, 529])
# Google's messages can list every quota. Long enough for a quota error, which names the
# limit that was hit and the waiting time only at the end.
MAX_ERROR_LENGTH = 700

logger = logging.getLogger(__name__)


def google_error(error: BaseException | None) -> APIError | None:
    """Return Google's own error: this one, or the one that caused it."""
    # LangChain's client errors (such as 429) only wrap it; its server errors are one.
    while error is not None and not isinstance(error, APIError):
        error = error.__cause__
    return error


def describe_error(error: BaseException) -> str:
    """Return the error's type, plus Google's code and message if it came from Google."""
    name = type(error).__name__
    source = google_error(error)
    # Other messages are left out: a parser error, for example, repeats the whole answer.
    if source is None:
        return name
    # On one line, because run notes are printed as a list.
    message = " ".join(str(source.message or source.status or "no message").split())
    if len(message) > MAX_ERROR_LENGTH:
        message = message[:MAX_ERROR_LENGTH] + "…"
    return f"{name}: {source.code} {message}"


def retry_after(error: BaseException) -> float | None:
    """Return how many seconds Google asks us to wait, or None if it does not say."""
    source = google_error(error)
    if source is None:
        return None
    headers = getattr(source.response, "headers", None) or {}
    values = [headers.get("retry-after")]
    # Gemini usually puts the wait in the body instead, as a RetryInfo entry: "37s".
    body = source.details if isinstance(source.details, dict) else {}
    values += [
        item.get("retryDelay")
        for item in (body.get("error") or {}).get("details") or []
        if isinstance(item, dict)
    ]
    # Anything else, such as a date in the header, is ignored: the normal delays still apply.
    matches = [re.fullmatch(r"(\d+(?:\.\d+)?)s?", str(value)) for value in values]
    return max((float(match[1]) for match in matches if match), default=None)


class RateLimitedGemini(ChatGoogleGenerativeAI):
    """Gemini model that waits and tries again when it hits the rate limit.

    Done in the model itself, so it also applies after bind_tools and with_structured_output.
    """

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        """Make one call, with up to 3 more after rate-limit errors."""
        kwargs.setdefault("http_options", HttpOptions(retry_options=CLIENT_RETRIES))
        retries = len(RATE_LIMIT_DELAYS_SECONDS)
        # The final None marks the last attempt, which has no retry after it.
        for retry, delay in enumerate((*RATE_LIMIT_DELAYS_SECONDS, None), start=1):
            try:
                return super()._generate(*args, **kwargs)
            except GoogleRateLimitError as error:
                asked = retry_after(error) or 0
                if delay is None or asked > MAX_RETRY_AFTER_SECONDS:
                    raise
                wait = max(delay, asked)
                # Shown in the terminal, so that a long wait does not look like a crash.
                logger.warning(
                    "%s: rate limited, waiting %.0fs (retry %d of %d)",
                    self.model,
                    wait,
                    retry,
                    retries,
                )
                time.sleep(wait)


class CallNotes(BaseCallbackHandler):
    """Adds to the run notes when the main model fails and the fallback takes over.

    with_fallbacks switches silently, and structured output drops the model's name.
    """

    def __init__(self, notes: list[str], fallback_name: str | None = None) -> None:
        """Set fallback_name for the fallback model only."""
        self.notes = notes
        self.fallback_name = fallback_name

    def on_chat_model_start(self, *args: Any, **kwargs: Any) -> None:
        """Name the fallback model when it is called."""
        if self.fallback_name:
            self.notes.append(f"using fallback model {self.fallback_name}")

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        """Record why a model failed."""
        model = "fallback model" if self.fallback_name else "main model"
        self.notes.append(f"{model} failed ({describe_error(error)})")


def load_model(env_name: str) -> RateLimitedGemini:
    """Create the chat model named by an environment variable."""
    model = os.getenv(env_name, "").strip()
    if not model:
        raise RuntimeError(f"{env_name} is not set (add it to .env)")
    return RateLimitedGemini(model=model, timeout=60)


def get_models() -> tuple[BaseChatModel, BaseChatModel]:
    """Return the main and the fallback model, for callers that decide when to switch."""
    load_dotenv(ENV_PATH)
    return load_model("LLM_MODEL"), load_model("LLM_FALLBACK_MODEL")


def get_llm(notes: list[str]) -> RunnableWithFallbacks:
    """Return the main model, with the fallback used if a call to it fails.

    Failures and the fallback's name are added to notes during the calls.
    """
    main, fallback = get_models()
    main.callbacks = [CallNotes(notes)]
    fallback.callbacks = [CallNotes(notes, fallback.model)]
    return main.with_fallbacks([fallback])
