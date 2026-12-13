import json
from datetime import datetime, timedelta, timezone
from functools import partial
from itertools import chain, count, repeat
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.globals import set_llm_cache
from langchain_core.messages import AIMessage

from src import llm, tools
from src.brief import HiringOutlook, Insight, MarketBrief, Recommendations, SalaryBand
from src.clarity import ClarityCheck
from src.extract import BatchSkills, PostingSkills
from src.planning import BroadenDraft, PlanDraft, PlanEdit
from src.tools import cache_path, normalise_params, write_cache

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "adzuna_in_data_analyst.json"
# Shortly after the fixture was saved, so its postings keep the same age in every run.
NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)
# These arguments match the saved fixture, so the call works offline.
FIXTURE_ARGS = {"what": "Data Analyst", "where": "Bangalore", "country": "in", "max_days_old": 30}
DEFAULT_PLAN = PlanDraft(
    title_variants=["data analyst", "bi analyst"], where="Bangalore", country="in"
)
DEFAULT_BROADER = BroadenDraft(extra_titles=["reporting analyst"], where="Karnataka")

# The texts are valid, but every number, tag and label is wrong, so that a test notices if
# one of them reaches the brief.
DEFAULT_DRAFT = MarketBrief(
    summary="We found {sample_size} for {role} in {place} from {window}. It is {outlook}.",
    insights=[
        Insight(text=f"LLM: {text}.", confidence="High", n_postings=999, evidence=name)
        for name, text in {
            "salary": "{salary_median} from {salary_base}",
            "demand": "demand",
            "recency": "{recent_postings} in {recent_window}",
            "employers": "{top_employer}",
            "skills": "{skill_1}",
        }.items()
    ],
    recommendations=Recommendations(
        job_title="Wizard",
        salary_band=SalaryBand(min=1, max=2, currency="XXX", period="hour"),
        top_skills=["cobol"],
    ),
    hiring_outlook=HiringOutlook(
        label="Hard to fill",
        confidence="High",
        reason="Rivals: {market_total}, {recent_postings} in {recent_window}, {pay_evidence}.",
    ),
)


@pytest.fixture(autouse=True)
def output_dir(monkeypatch, tmp_path):
    """Save briefs in a temporary folder instead of the repo."""
    folder = tmp_path / "output"
    monkeypatch.setattr("src.render.OUTPUT_DIR", folder)
    return folder


@pytest.fixture(autouse=True)
def samples_dir(monkeypatch, tmp_path):
    """Save samples in a temporary folder instead of the repo."""
    folder = tmp_path / "samples"
    monkeypatch.setattr("src.render.SAMPLES_DIR", folder)
    return folder


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """Keep every test away from the real .env, cache and API."""
    monkeypatch.setattr(tools, "load_dotenv", Mock())
    monkeypatch.setattr(tools, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(tools.time, "sleep", Mock())
    monkeypatch.setenv("ADZUNA_OFFLINE", "1")
    blocked = Mock(side_effect=AssertionError("a test tried to call a real API"))
    monkeypatch.setattr(tools.httpx, "get", blocked)


@pytest.fixture(autouse=True)
def fresh_llm_state(monkeypatch, tmp_path):
    """Start without an LLM cache and without models marked as out of quota."""
    monkeypatch.setenv("LLM_CACHE", "0")
    monkeypatch.setattr(llm, "LLM_CACHE_PATH", tmp_path / "cache" / "llm.sqlite")
    llm.start_run()
    yield
    # Global in LangChain, so it would otherwise answer the calls of later tests.
    set_llm_cache(None)


@pytest.fixture(autouse=True)
def store_path(monkeypatch, tmp_path):
    """Save preferences in a temporary file instead of the repo's cache folder."""
    path = tmp_path / "store.sqlite"
    monkeypatch.setattr("src.store.STORE_PATH", path)
    return path


@pytest.fixture(autouse=True)
def fixed_date(monkeypatch):
    """Make the graph see NOW as the current time."""
    monkeypatch.setattr("src.graph.utc_now", lambda: NOW)


@pytest.fixture
def adzuna_response():
    """Return a fresh copy of the saved Adzuna response."""
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def make_recent(jobs):
    """Return copies of the jobs dated within the 30 days before NOW."""
    return [
        job | {"created": (NOW - timedelta(days=index % 30)).isoformat()}
        for index, job in enumerate(jobs)
    ]


def cache_jobs(args, jobs, total=None):
    """Save a small result for a search, so the offline tool can find it."""
    params = normalise_params(**({"page": 1} | args))
    write_cache(params, {"count": len(jobs) if total is None else total, "results": jobs})
    assert cache_path(params).exists()


def search_reply(*searches):
    """Build a model reply that asks for one search_jobs call per set of arguments."""
    ids = count(1)
    calls = [{"name": "search_jobs", "args": args, "id": f"call-{next(ids)}"} for args in searches]
    return AIMessage("", tool_calls=calls)


def tool_llm(*replies):
    """Return an LLM whose tool-calling replies are given in order, then no more calls."""
    llm = Mock()
    llm.bind_tools.return_value.invoke.side_effect = chain(
        replies, repeat(AIMessage("done"))
    )
    return llm


def name_sql(posting):
    """Return the skills of a posting in the prompt: the same for every one."""
    # Three, because fewer are reported as a problem in the brief.
    return ["SQL", "Tableau", "Zoho"]


def skills_llm(skills=name_sql):
    """Return an LLM that extracts skills(posting) from each posting in its prompt.

    It answers from the prompt, because parallel batches arrive in no fixed order.
    """

    def answer(messages):
        items = [
            PostingSkills(
                posting_id=posting["posting_id"], skills=skills(posting), seniority="unspecified"
            )
            for posting in json.loads(messages[1].content)
        ]
        return BatchSkills(postings=items)

    llm = Mock(model="fake-model")
    llm.with_structured_output.return_value.invoke.side_effect = answer
    return llm


def install_llm(
    monkeypatch,
    *checks,
    plan=DEFAULT_PLAN,
    broader=DEFAULT_BROADER,
    searches=(),
    extractor=None,
    draft=DEFAULT_DRAFT,
    edits=(),
):
    """Replace the LLM with one that returns the given clarity checks in order.

    Planning, broadening, searching and extracting have defaults; by default no search is
    made. extractor stands for both the main and the fallback model. edits are the replies to
    the user's changes to the plan, in order; an exception stands for a failing call.
    """
    clarity = Mock()
    clarity.invoke.side_effect = list(checks)
    by_schema = {ClarityCheck: clarity, PlanDraft: Mock(), BroadenDraft: Mock()}
    by_schema[MarketBrief] = Mock()
    by_schema[PlanEdit] = Mock()
    by_schema[PlanEdit].invoke.side_effect = list(edits)
    by_schema[PlanDraft].invoke.side_effect = lambda _: plan
    # An exception here stands for a failing LLM call.
    failed = isinstance(broader, Exception)
    by_schema[BroadenDraft].invoke.side_effect = broader if failed else lambda _: broader
    failed = isinstance(draft, Exception)
    by_schema[MarketBrief].invoke.side_effect = draft if failed else lambda _: draft
    llm = tool_llm(*searches)
    llm.with_structured_output.side_effect = by_schema.__getitem__
    monkeypatch.setattr("src.graph.get_llm", lambda notes: llm)
    models = (extractor or skills_llm(),) * 2
    monkeypatch.setattr("src.graph.get_models", lambda: models)
    return clarity


@pytest.fixture
def mock_llm(monkeypatch):
    """Return install_llm for this test only."""
    return partial(install_llm, monkeypatch)
