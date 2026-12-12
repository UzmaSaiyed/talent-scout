"""The chat model used by every LLM node, with its rate limits, cache and run notes."""

import logging
import os
import re
import threading
import time
import warnings
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google.genai.errors import APIError
from google.genai.types import HttpOptions, HttpRetryOptions
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.globals import get_llm_cache, set_llm_cache
from langchain_core.language_models import BaseChatModel
from langchain_core.outputs import ChatResult
from langchain_core.runnables import RunnableWithFallbacks
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import GoogleRateLimitError

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"
LLM_CACHE_PATH = ROOT / "cache" / "llm.sqlite"

# One wait per retry, so this also sets the limit of 3 retries. Gemini's limits are per
# minute, so shorter waits would only use up the retries.
RATE_LIMIT_DELAYS_SECONDS = (10, 20, 40)
# A longer wait than this means the daily quota is used up, so switch model instead.
MAX_RETRY_AFTER_SECONDS = 60
# The client's own quick retry, for errors that often clear at once. Without 429, because
# the client would repeat the call after about a second and use up more of the limit.
CLIENT_RETRIES = HttpRetryOptions(attempts=2, http_status_codes=[408, 500, 502, 503, 504, 529])
# Messages can list every quota or repeat a whole answer, which would fill the run notes.
MAX_ERROR_LENGTH = 100

logger = logging.getLogger(__name__)

# Names of the models whose daily quota ran out in this run. Shared by the whole module,
# because every node creates its own model objects. The lock is for the parallel batches.
_exhausted_models: set[str] = set()
_exhausted_lock = threading.Lock()


class DailyQuotaError(Exception):
    """A model's daily quota is used up, so it is not called again in this run."""

    def __init__(self, model: str, first: bool) -> None:
        """Set first for the error that discovered it, so that it is noted only once."""
        super().__init__(f"daily quota of {model} exceeded")
        self.first = first


def start_run() -> None:
    """Let every model be tried again. Called at the start of each request."""
    with _exhausted_lock:
        _exhausted_models.clear()


def is_exhausted(model: str) -> bool:
    """Tell whether the model's daily quota ran out earlier in this run."""
    with _exhausted_lock:
        return model in _exhausted_models


def mark_exhausted(model: str) -> bool:
    """Remember that the model's daily quota ran out. Returns False if that was known."""
    with _exhausted_lock:
        first = model not in _exhausted_models
        _exhausted_models.add(model)
    return first


def google_error(error: BaseException | None) -> APIError | None:
    """Return Google's own error: this one, or the one that caused it."""
    # LangChain's client errors (such as 429) only wrap it; its server errors are one.
    while error is not None and not isinstance(error, APIError):
        error = error.__cause__
    return error


def shorten(text: str) -> str:
    """Put a message on one line and cut it off after 100 characters."""
    text = " ".join(text.split())
    return text if len(text) <= MAX_ERROR_LENGTH else text[:MAX_ERROR_LENGTH] + "…"


def describe_error(error: BaseException) -> str:
    """Return the error on one line: its type and the start of its message.

    If it came from Google, this is Google's own code and message.
    """
    name = type(error).__name__
    source = google_error(error)
    if source is None:
        message = shorten(str(error))
        return f"{name}: {message}" if message else name
    message = str(source.message or source.status or "no message")
    return f"{name}: {source.code} {shorten(message)}"


def error_details(source: APIError) -> list[dict[str, Any]]:
    """Return the entries that explain a Google error, such as RetryInfo."""
    body = source.details if isinstance(source.details, dict) else {}
    details = (body.get("error") or {}).get("details") or []
    return [item for item in details if isinstance(item, dict)]


def retry_after(error: BaseException) -> float | None:
    """Return how many seconds Google asks us to wait, or None if it does not say."""
    source = google_error(error)
    if source is None:
        return None
    headers = getattr(source.response, "headers", None) or {}
    values = [headers.get("retry-after")]
    # Gemini usually puts the wait in the body instead, as a RetryInfo entry: "37s".
    values += [item.get("retryDelay") for item in error_details(source)]
    # Anything else, such as a date in the header, is ignored: the normal delays still apply.
    matches = [re.fullmatch(r"(\d+(?:\.\d+)?)s?", str(value)) for value in values]
    return max((float(match[1]) for match in matches if match), default=None)


def is_daily_quota(error: BaseException) -> bool:
    """Tell whether a rate-limit error is about the daily quota, which waiting cannot fix."""
    if (retry_after(error) or 0) > MAX_RETRY_AFTER_SECONDS:
        return True
    source = google_error(error)
    # The requested wait can be short even then, but the quota's ID names the period.
    return source is not None and any(
        "PerDay" in str(violation.get("quotaId"))
        for item in error_details(source)
        for violation in item.get("violations") or []
        if isinstance(violation, dict)
    )


class RateLimitedGemini(ChatGoogleGenerativeAI):
    """Gemini model that waits and tries again when it hits the rate limit.

    Once its daily quota is used up, it fails at once with DailyQuotaError for the rest of
    the run, so that the caller goes straight to the fallback model.
    Done in the model itself, so it also applies after bind_tools and with_structured_output.
    """

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        """Make one call, with up to 3 more after rate-limit errors."""
        if is_exhausted(self.model):
            raise DailyQuotaError(self.model, first=False)
        kwargs.setdefault("http_options", HttpOptions(retry_options=CLIENT_RETRIES))
        retries = len(RATE_LIMIT_DELAYS_SECONDS)
        # The final None marks the last attempt, which has no retry after it.
        for retry, delay in enumerate((*RATE_LIMIT_DELAYS_SECONDS, None), start=1):
            try:
                return super()._generate(*args, **kwargs)
            except GoogleRateLimitError as error:
                if is_daily_quota(error):
                    first = mark_exhausted(self.model)
                    raise DailyQuotaError(self.model, first) from error
                if delay is None:
                    raise
                wait = max(delay, retry_after(error) or 0)
                # Shown in the terminal, so that a long wait does not look like a crash.
                logger.warning(
                    "%s: rate limited, waiting %.0fs (retry %d of %d)",
                    self.model,
                    wait,
                    retry,
                    retries,
                )
                time.sleep(wait)


def quota_notes(error: DailyQuotaError, fallback_name: str) -> list[str]:
    """Return the note about the switch, or nothing if it was already made."""
    if not error.first:
        return []
    return [f"main model daily quota exceeded; using {fallback_name} for this run"]


class CallNotes(BaseCallbackHandler):
    """Adds to the run notes when the main model fails and the fallback takes over.

    with_fallbacks switches silently, and structured output drops the model's name.
    """

    def __init__(
        self, notes: list[str], main_name: str, fallback_name: str, is_fallback: bool
    ) -> None:
        """Set is_fallback if this handler belongs to the fallback model."""
        self.notes = notes
        self.main_name = main_name
        self.fallback_name = fallback_name
        self.is_fallback = is_fallback

    def on_chat_model_start(self, *args: Any, **kwargs: Any) -> None:
        """Name the fallback model when it is called."""
        # After a daily-quota switch this is expected, and was noted once already.
        if self.is_fallback and not is_exhausted(self.main_name):
            self.notes.append(f"using fallback model {self.fallback_name}")

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        """Record why a model failed."""
        if isinstance(error, DailyQuotaError) and not self.is_fallback:
            self.notes.extend(quota_notes(error, self.fallback_name))
            return
        model = "fallback model" if self.is_fallback else "main model"
        self.notes.append(f"{model} failed ({describe_error(error)})")


def load_model(env_name: str) -> RateLimitedGemini:
    """Create the chat model named by an environment variable."""
    model = os.getenv(env_name, "").strip()
    if not model:
        raise RuntimeError(f"{env_name} is not set (add it to .env)")
    return RateLimitedGemini(model=model, timeout=60)


def enable_cache() -> None:
    """Save LLM answers on disk if LLM_CACHE=1, so that repeated runs cost no calls."""
    if os.getenv("LLM_CACHE", "").strip() != "1" or get_llm_cache() is not None:
        return
    # Imported only when needed: the package is large, and most runs do without it.
    from langchain_community.cache import SQLiteCache

    # SQLiteCache gives no way to pass allowed_objects, so each cached answer would print
    # this. Set after the imports, because LangChain adds its own filters when it is imported.
    warnings.filterwarnings(
        "ignore",
        message="The default value of `allowed_objects`",
        category=PendingDeprecationWarning,
    )

    LLM_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    set_llm_cache(SQLiteCache(str(LLM_CACHE_PATH)))


def get_models() -> tuple[BaseChatModel, BaseChatModel]:
    """Return the main and the fallback model, for callers that decide when to switch."""
    load_dotenv(ENV_PATH)
    enable_cache()
    return load_model("LLM_MODEL"), load_model("LLM_FALLBACK_MODEL")


def get_llm(notes: list[str]) -> RunnableWithFallbacks:
    """Return the main model, with the fallback used if a call to it fails.

    Failures and the fallback's name are added to notes during the calls.
    """
    main, fallback = get_models()
    names = (main.model, fallback.model)
    main.callbacks = [CallNotes(notes, *names, is_fallback=False)]
    fallback.callbacks = [CallNotes(notes, *names, is_fallback=True)]
    return main.with_fallbacks([fallback])
