import json
from itertools import count
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage

from src import tools
from src.clarity import ClarityCheck
from src.planning import BroadenDraft, PlanDraft

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "adzuna_in_data_analyst.json"
# These arguments match the saved fixture, so the call works offline.
FIXTURE_ARGS = {"what": "Data Analyst", "where": "Bangalore", "country": "in", "max_days_old": 30}
DEFAULT_PLAN = PlanDraft(
    title_variants=["data analyst", "bi analyst"], where="Bangalore", country="in"
)
DEFAULT_BROADER = BroadenDraft(extra_titles=["reporting analyst"], where="Karnataka")


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """Keep every test away from the real .env, cache and API."""
    monkeypatch.setattr(tools, "load_dotenv", Mock())
    monkeypatch.setattr(tools, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(tools.time, "sleep", Mock())
    monkeypatch.setenv("ADZUNA_OFFLINE", "1")
    blocked = Mock(side_effect=AssertionError("a test tried to call a real API"))
    monkeypatch.setattr(tools.httpx, "get", blocked)


@pytest.fixture
def adzuna_response():
    """Return a fresh copy of the saved Adzuna response."""
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def search_reply(*searches):
    """Build a model reply that asks for one search_jobs call per set of arguments."""
    ids = count(1)
    calls = [{"name": "search_jobs", "args": args, "id": f"call-{next(ids)}"} for args in searches]
    return AIMessage("", tool_calls=calls)


def tool_llm(*replies):
    """Return an LLM whose tool-calling replies are given in order, then no more calls."""
    llm = Mock()
    llm.bind_tools.return_value.invoke.side_effect = [*replies, *[AIMessage("done")] * 10]
    return llm


@pytest.fixture
def mock_llm(monkeypatch):
    """Replace the LLM with one that returns the given clarity checks in order.

    Planning, broadening and searching have defaults; by default no search is made.
    """

    def install(*checks, plan=DEFAULT_PLAN, broader=DEFAULT_BROADER, searches=()):
        clarity = Mock()
        clarity.invoke.side_effect = list(checks)
        by_schema = {ClarityCheck: clarity, PlanDraft: Mock(), BroadenDraft: Mock()}
        by_schema[PlanDraft].invoke.side_effect = lambda _: plan
        # An exception here stands for a failing LLM call.
        failed = isinstance(broader, Exception)
        by_schema[BroadenDraft].invoke.side_effect = broader if failed else lambda _: broader
        llm = tool_llm(*searches)
        llm.with_structured_output.side_effect = by_schema.__getitem__
        monkeypatch.setattr("src.graph.get_llm", lambda: llm)
        return clarity

    return install
