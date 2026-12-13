"""Protect the public demo with a daily limit on new runs."""

import logging
import os
import threading
from datetime import date

from dotenv import dotenv_values

from src.llm import ENV_PATH

DEFAULT_MAX_RUNS_PER_DAY = 15

DAILY_LIMIT_REACHED = (
    "The demo has used all of its runs for today. Please come back tomorrow (the day ends at "
    "midnight UTC)."
)

logger = logging.getLogger(__name__)


def read_setting(name: str) -> str:
    """Return a setting from the environment or else from .env, or "" if it is not set."""
    # Read without load_dotenv, so that importing the API does not change the environment.
    return (os.getenv(name) or dotenv_values(ENV_PATH).get(name) or "").strip()


def max_runs_per_day() -> int:
    """Return how many runs may start per day. 0 allows none."""
    text = read_setting("DEMO_MAX_RUNS_PER_DAY")
    if not text:
        return DEFAULT_MAX_RUNS_PER_DAY
    try:
        limit = int(text)
    except ValueError:
        limit = -1
    if limit < 0:
        # A typo should neither stop the demo nor remove its limit.
        logger.warning(
            "DEMO_MAX_RUNS_PER_DAY=%r is not a whole number from 0; using %d",
            text,
            DEFAULT_MAX_RUNS_PER_DAY,
        )
        return DEFAULT_MAX_RUNS_PER_DAY
    return limit


class DailyLimit:
    """Counts the runs started per day. In memory, so a restart sets it back to zero."""

    def __init__(self) -> None:
        """Start without any runs."""
        self.day: date | None = None
        self.count = 0
        # Requests are handled in parallel threads, which could otherwise exceed the limit.
        self.lock = threading.Lock()

    def take(self, day: date, limit: int) -> bool:
        """Count one more run on this day. Returns False if the limit is already reached."""
        with self.lock:
            if day != self.day:
                self.day, self.count = day, 0
            if self.count >= limit:
                return False
            self.count += 1
            return True
