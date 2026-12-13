from datetime import date

import pytest
from fastapi import HTTPException

from src import access

TODAY, TOMORROW = date(2026, 12, 13), date(2026, 12, 14)


@pytest.fixture(autouse=True)
def no_dotenv(monkeypatch):
    """Ignore the developer's own .env."""
    monkeypatch.setattr(access, "dotenv_values", lambda path: {})


@pytest.mark.parametrize(
    "environment, dotenv, expected",
    [
        ("", {}, ""),
        ("", {"NAME": None}, ""),
        ("", {"NAME": " file "}, "file"),
        (" shell ", {"NAME": "file"}, "shell"),
    ],
)
def test_read_setting(monkeypatch, environment, dotenv, expected):
    monkeypatch.setenv("NAME", environment)
    monkeypatch.setattr(access, "dotenv_values", lambda path: dotenv)
    assert access.read_setting("NAME") == expected


@pytest.mark.parametrize(
    "configured, sent, status",
    [
        ("code", "code", None),
        ("code", " code ", None),
        ("code", "Code", 401),
        ("code", "", 401),
        # Must not crash on characters outside ASCII.
        ("code", "cödé", 401),
        ("", "", 503),
        ("  ", "code", 503),
    ],
)
def test_require_access_code(monkeypatch, configured, sent, status):
    monkeypatch.setenv("DEMO_ACCESS_CODE", configured)
    if status is None:
        access.require_access_code(sent)
        return
    with pytest.raises(HTTPException) as caught:
        access.require_access_code(sent)
    assert caught.value.status_code == status


@pytest.mark.parametrize(
    "text, expected, warned",
    [("", 15, False), ("3", 3, False), ("0", 0, False), ("-1", 15, True), ("many", 15, True)],
)
def test_max_runs_per_day(monkeypatch, caplog, text, expected, warned):
    monkeypatch.setenv("DEMO_MAX_RUNS_PER_DAY", text)
    assert access.max_runs_per_day() == expected
    assert ("DEMO_MAX_RUNS_PER_DAY" in caplog.text) is warned


def test_daily_limit_starts_again_the_next_day():
    limit = access.DailyLimit()
    assert [limit.take(TODAY, 2) for _ in range(3)] == [True, True, False]
    assert limit.take(TOMORROW, 2)
    assert limit.count == 1


def test_daily_limit_of_zero_allows_nothing():
    assert not access.DailyLimit().take(TODAY, 0)
