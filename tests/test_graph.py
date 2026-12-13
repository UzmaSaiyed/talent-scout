import json
import sqlite3
import threading
from datetime import timedelta
from itertools import groupby
from unittest.mock import Mock
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from src import graph as graph_module
from src import llm
from src.clarity import ClarityCheck
from src.extract import Extraction
from src.graph import (
    add_usable,
    analyse,
    analyse_batch,
    build_graph,
    intake,
    largest_search,
    merge_skills,
    print_mermaid,
    route_after_approval,
    route_after_clarity,
    route_after_fetch,
    send_batches,
    try_preferences,
    utc_now,
)
from src.planning import BroadenDraft, PlanDraft, PlanEdit
from src.state import HiringRequest, Posting, SearchPlan
from src.store import open_store
from tests.conftest import (
    FIXTURE_ARGS,
    NOW,
    cache_jobs,
    make_recent,
    search_reply,
    skills_llm,
)

# Most tests are not about the plan approval, so they skip it.
CONFIG = {"configurable": {"thread_id": "test", "require_plan_approval": False}}
# No setting here, so these tests also check that approval is on by default.
APPROVAL_CONFIG = {"configurable": {"thread_id": "test"}}
PLAN = SearchPlan(title_variants=["data analyst"], country="in", target_count=3)
POSTING = Posting(
    id="1",
    title="Data Analyst",
    created="2026-11-06T08:53:55Z",
    description="SQL",
    redirect_url="https://example.com/1",
)


# Replies that end an attempt: the model is asked to go on until its third mistake.
STOPPED = [AIMessage("done")] * 3
CLEAR = ClarityCheck(
    is_clear=True,
    reasons=["Specific role and city"],
    request=HiringRequest(role="Data Analyst", location="Bangalore"),
)
UNCLEAR = ClarityCheck(
    is_clear=False,
    questions=["Which discipline?", "Whole state or a city?"],
    reasons=["Discipline unknown"],
    request=HiringRequest(role="Engineer", location="Texas"),
)


def visited(state):
    """Return the node names from the run notes, in order."""
    return [note.split(":")[0] for note in state["run_notes"]]


def test_clear_request_never_pauses_and_reaches_end(mock_llm):
    mock_llm(CLEAR)
    graph = build_graph()
    state = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)
    assert "__interrupt__" not in state
    assert graph.get_state(CONFIG).next == ()
    assert state["request"] == HiringRequest(role="Data Analyst", location="Bangalore")
    # A node may leave several notes in a row, so repeats are collapsed.
    assert [node for node, _ in groupby(visited(state))] == [
        "intake",
        "assess_clarity",
        "plan_search",
        "approve_plan",
        "fetch_postings",
        "broaden",
        "fetch_postings",
        "broaden",
        "fetch_postings",
        "analyse",
        "merge_skills",
        "compute_stats",
        "write_brief",
    ]
    assert state["fetch_attempts"] == 3
    # Widened twice: from the city to the state, then to the whole country.
    assert state["search_plan"].where is None
    assert state["brief"]


def test_enough_postings_skip_broadening(mock_llm, adzuna_response):
    cache_jobs(FIXTURE_ARGS, make_recent(adzuna_response["results"]))
    mock_llm(CLEAR, searches=[search_reply(FIXTURE_ARGS)])
    state = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)
    assert len(state["postings"]) == 44
    assert state["fetch_attempts"] == 1
    assert "broaden" not in visited(state)
    assert state["search_plan"].max_days_old == 30
    assert state["errors"] == []


def test_old_postings_are_dropped_before_counting(mock_llm):
    mock_llm(CLEAR, searches=[search_reply(FIXTURE_ARGS)])
    state = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)
    # The fixture holds 44 unique postings, above the target of 40, but most are too old.
    assert len(state["postings"]) == 9
    assert min(posting.created for posting in state["postings"]) >= NOW - timedelta(days=30)
    assert any("40 too old (over 30 days), 0 irrelevant" in note for note in state["run_notes"])
    assert any(note.startswith("broaden: only 9 of 40") for note in state["run_notes"])
    assert state["stats"]["demand"]["sample_size"] == 9
    assert state["stats"]["top_employers"] == "no_dominant_employer"


def test_age_limit_comes_from_the_plan(mock_llm, adzuna_response):
    recent, older = make_recent(adzuna_response["results"][:2])
    older["created"] = (NOW - timedelta(days=45)).isoformat()
    # The model asks for more than the plan's 30 days.
    args = FIXTURE_ARGS | {"max_days_old": 90}
    cache_jobs(args, [recent, older])
    mock_llm(CLEAR, searches=[search_reply(args), *STOPPED, search_reply(args)])
    state = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)
    notes = [note for note in state["run_notes"] if "too old" in note]
    assert "1 too old (over 30 days), 0 irrelevant, 1 unique" in notes[0]
    # Broadening raises the limit to 60 days.
    assert "0 too old (over 60 days), 0 irrelevant, 2 unique" in notes[1]


def test_utc_now_has_a_timezone():
    # Posting dates have one, and Python cannot compare dates with and without.
    assert utc_now().utcoffset() == timedelta(0)


def test_too_few_postings_broaden_and_merge(mock_llm, adzuna_response):
    jobs = make_recent(adzuna_response["results"])
    nurse = jobs[5] | {"title": "Senior Nurse"}
    cache_jobs(FIXTURE_ARGS, jobs[:3])
    wider_args = FIXTURE_ARGS | {"where": "Karnataka", "max_days_old": 60}
    # One posting repeats the first search, and one is irrelevant.
    cache_jobs(wider_args, [jobs[2], jobs[3], nurse])
    mock_llm(
        CLEAR,
        searches=[
            search_reply(FIXTURE_ARGS, FIXTURE_ARGS | {"what": "bi analyst"}),
            search_reply(wider_args),
        ],
    )
    state = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)

    assert [posting.id for posting in state["postings"]] == [str(job["id"]) for job in jobs[:4]]
    assert state["fetch_attempts"] == 3
    assert state["raw_posting_count"] == 6
    calls = [(call["attempt"], call["source"]) for call in state["tool_calls"]]
    assert calls == [(1, "cache"), (1, None), (2, "cache")]
    plan = state["search_plan"]
    assert plan.title_variants == ["data analyst", "bi analyst", "reporting analyst"]
    assert (plan.where, plan.max_days_old) == (None, 60)

    notes = state["run_notes"]
    assert sum("search_jobs(" in note for note in notes) == 3
    assert any(note.startswith("broaden: only 3 of 40 postings") for note in notes)
    assert any("1 irrelevant, 4 unique" in note for note in notes)
    # Errors appear in the notes as well as in their own list. The second is from the last
    # attempt, in which the model asks for no search.
    assert len([error for error in state["errors"] if "fetch_postings" in error]) == 2
    assert set(state["errors"]) <= set(notes)


@pytest.mark.parametrize("totals", [(90, 20, 50), (20, 90, 50), (20, 50, 90)])
def test_market_total_is_max_across_searches_and_attempts(mock_llm, adzuna_response, totals):
    second_args = FIXTURE_ARGS | {"what": "bi analyst"}
    wider_args = FIXTURE_ARGS | {"where": "Karnataka"}
    searches = [FIXTURE_ARGS, second_args, wider_args]
    for args, total in zip(searches, totals):
        cache_jobs(args, adzuna_response["results"][:1], total)
    mock_llm(CLEAR, searches=[search_reply(FIXTURE_ARGS, second_args), search_reply(wider_args)])
    state = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)
    assert state["fetch_attempts"] == 3
    assert state["market_total_count"] == 90
    demand = {"market_total_count": 90, "search": searches[totals.index(90)], "sample_size": 1}
    assert state["stats"]["demand"] == demand


def api_notes(state):
    """Return the run notes about API use, without the node name."""
    return [note.split(": ", 1)[1] for note in state["run_notes"] if "API calls: " in note]


def test_api_calls_are_limited_and_totalled_per_run(mock_llm, monkeypatch):
    monkeypatch.setattr("src.tools.find_jobs", lambda _: ({"count": 0, "results": []}, "API"))
    titles = ["data analyst", "bi analyst", "reporting analyst"]
    reply = search_reply(*(FIXTURE_ARGS | {"what": title} for title in titles))
    mock_llm(CLEAR, searches=[reply] * 3)
    state = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)
    assert api_notes(state) == [
        "API calls: 2 in attempt 1, 2 in this run (retries not counted)",
        "API calls: 2 in attempt 2, 4 in this run (retries not counted)",
        "API calls: 2 in attempt 3, 6 in this run (retries not counted)",
    ]
    assert sum(call["used_api"] for call in state["tool_calls"]) == 6


def test_saved_searches_count_as_no_api_calls(mock_llm, adzuna_response):
    cache_jobs(FIXTURE_ARGS, make_recent(adzuna_response["results"]))
    mock_llm(CLEAR, searches=[search_reply(FIXTURE_ARGS)])
    state = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)
    assert api_notes(state) == ["API calls: 0 in attempt 1, 0 in this run (retries not counted)"]


def test_usable_postings_decide_whether_to_search_another_title(mock_llm):
    # The fixture has 50 results, above the target of 40, but only 9 are usable.
    mock_llm(CLEAR, searches=[search_reply(FIXTURE_ARGS, FIXTURE_ARGS | {"what": "bi analyst"})])
    state = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)
    assert [call["args"]["what"] for call in state["tool_calls"]] == ["Data Analyst", "bi analyst"]


def test_add_usable_keeps_earlier_postings(adzuna_response):
    state = {
        "postings": [POSTING], "search_plan": PLAN, "request": HiringRequest(), "dropped": {}
    }
    postings, dropped, summary = add_usable(state, [*make_recent(adzuna_response["results"][:2]), None])
    assert len(postings) == 3 and postings[0] == POSTING
    assert summary == (
        "3 results, 1 malformed, 0 too old (over 30 days), 0 irrelevant, "
        "3 unique postings in total"
    )
    assert dropped == {"None": "malformed"}


def test_add_usable_counts_each_posting_once_and_by_its_last_outcome(adzuna_response):
    old, nurse, good = make_recent(adzuna_response["results"][:3])
    old["created"] = (NOW - timedelta(days=45)).isoformat()
    nurse["title"] = "Senior Nurse"
    copy = good | {"id": "copy"}
    state = {"postings": [], "search_plan": PLAN, "request": HiringRequest(), "dropped": {}}
    # The nurse comes back in a second search.
    postings, dropped, _ = add_usable(state, [old, nurse, good, copy, nurse])
    assert [posting.id for posting in postings] == [str(good["id"])]
    assert dropped == {
        str(old["id"]): "older than 30 days",
        str(nurse["id"]): "irrelevant title",
        "copy": "duplicate",
    }
    # With a longer period the old posting is usable, and the other reasons are kept.
    wider = PLAN.model_copy(update={"max_days_old": 60})
    state |= {"postings": postings, "dropped": dropped, "search_plan": wider}
    postings, later, _ = add_usable(state, [old])
    assert len(postings) == 2
    assert later == {key: dropped[key] for key in (str(nurse["id"]), "copy")}


def test_brief_says_why_every_posting_was_dropped(mock_llm, adzuna_response):
    old, nurse = make_recent(adzuna_response["results"][:2])
    old["created"] = (NOW - timedelta(days=90)).isoformat()
    nurse["title"] = "Senior Nurse"
    wider_args = FIXTURE_ARGS | {"where": "", "max_days_old": 60}
    cache_jobs(wider_args, [old, nurse])
    # The first two attempts end without a search.
    mock_llm(CLEAR, CLEAR, searches=[*STOPPED, *STOPPED, search_reply(wider_args)])
    graph = build_graph()
    state = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)
    reasons = ["1 irrelevant title", "1 older than 60 days"]
    assert state["brief"]["summary"] == (
        "No usable postings found for Data Analyst in Bangalore, even after widening to the "
        "whole country (IN) over 60 days. Adzuna returned 2 postings; both were dropped "
        f"({', '.join(reasons)})."
    )
    assert state["brief"]["run_notes"]["postings_dropped"] == reasons
    assert f"fetch_postings: dropped so far: {', '.join(reasons)}" in state["run_notes"]
    # A second request on the same thread must not inherit them.
    state = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)
    assert state["dropped"] == {}
    assert state["brief"]["summary"].startswith("No postings found for")


@pytest.mark.parametrize("counts, expected", [([], None), ([None], None), ([None, 0], 0)])
def test_largest_search_ignores_unknown_counts(counts, expected):
    largest = largest_search([{"total_count": count, "args": {}} for count in counts], 30)
    assert (largest and largest["total_count"]) == expected


@pytest.mark.parametrize(
    "calls, expected",
    [
        ([(500, 30), (90, 60), (80, 60)], 1),  # the final window wins over a larger count
        ([(0, 30), (0, 60), (0, 60)], 2),  # of equal counts, the latest search
        ([(5, 30), (None, 60)], 0),  # no count for the final window
    ],
)
def test_largest_search_prefers_the_final_window(calls, expected):
    calls = [{"total_count": count, "args": {"max_days_old": days}} for count, days in calls]
    assert largest_search(calls, 60) is calls[expected]


def test_each_broader_attempt_searches_a_new_title(mock_llm):
    def args(what, where, days):
        return {"what": what, "where": where, "country": "in", "max_days_old": days}

    attempts = [
        [args("data analyst", "Bangalore", 30), args("bi analyst", "Bangalore", 30)],
        [args("data analyst", "Karnataka", 60), args("mis analyst", "Karnataka", 60)],
        [args("data analyst", "", 60), args("insights analyst", "", 60)],
    ]
    for search in [search for attempt in attempts for search in attempt]:
        cache_jobs(search, [])
    mock_llm(
        CLEAR,
        broader=BroadenDraft(extra_titles=["mis analyst", "insights analyst"], where="Karnataka"),
        searches=[search_reply(*attempt) for attempt in attempts],
    )
    state = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)

    assert [call["args"] for call in state["tool_calls"]] == sum(attempts, [])
    assert [note for note in state["run_notes"] if "new titles" in note] == [
        "fetch_postings: attempt 2: repeating 'data analyst' in the wider search; "
        "new titles: mis analyst",
        "fetch_postings: attempt 3: repeating 'data analyst' in the wider search; "
        "new titles: insights analyst",
    ]
    brief = state["brief"]
    assert brief["summary"] == (
        "No postings found for Data Analyst in Bangalore, even after widening to "
        "the whole country (IN) over 60 days."
    )
    assert brief["hiring_outlook"]["confidence"] == "Low"
    # The first attempt's 30 days must not show up anywhere.
    assert brief["insights"][0]["text"] == (
        "Adzuna lists 0 postings in the last 60 days; this brief analyses 0 of them."
    )
    assert brief["run_notes"]["time_window"] == "last 60 days"
    assert "30 days" not in json.dumps(brief)


def test_stats_are_computed_from_the_postings(mock_llm, adzuna_response):
    cache_jobs(FIXTURE_ARGS, make_recent(adzuna_response["results"]), total=632)
    mock_llm(CLEAR, searches=[search_reply(FIXTURE_ARGS)])
    state = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)
    stats = state["stats"]
    assert stats["demand"]["market_total_count"] == 632
    assert stats["demand"]["sample_size"] == 44
    assert stats["salary"]["currency"] == "INR"
    assert stats["salary"]["confidence"] == "Medium"
    # After removing duplicates, every employer in the fixture has one posting.
    assert stats["top_employers"] == "no_dominant_employer"
    assert stats["recency"]["oldest"] == "2026-11-13"


def run_on_fixture(mock_llm, adzuna_response, **options):
    """Run the graph on the 44 fixture postings."""
    cache_jobs(FIXTURE_ARGS, make_recent(adzuna_response["results"]), total=632)
    mock_llm(CLEAR, searches=[search_reply(FIXTURE_ARGS)], **options)
    return build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)


def test_brief_has_python_numbers_and_is_saved(mock_llm, adzuna_response, output_dir):
    state = run_on_fixture(mock_llm, adzuna_response)
    brief = state["brief"]
    assert brief["summary"] == (
        "We found 44 postings for Data Analyst in Bangalore from the last 30 days. "
        "It is Competitive."
    )
    assert brief["recommendations"] == {
        "job_title": "Data Analyst",
        "salary_band": {"min": 612500, "max": 1300000, "currency": "INR", "period": "year"},
        "top_skills": ["SQL", "Tableau", "Zoho"],
    }
    assert brief["hiring_outlook"]["label"] == "Competitive"
    reason = brief["hiring_outlook"]["reason"]
    assert reason.startswith("Rivals: 632 postings for 'Data Analyst' in Bangalore, ")
    assert "23 of 44 postings (52%) give pay" in reason
    texts = {item["evidence"]: item["text"] for item in brief["insights"]}
    assert texts["demand"] == (
        "Adzuna lists 632 postings in the last 30 days; this brief analyses 44 of them."
    )
    assert texts["employers"] == (
        "No employer dominates: none has more than 1 of 44 postings (2%)."
    )
    assert brief["run_notes"]["postings_analysed"] == 44
    assert brief["run_notes"]["served_from_cache"] is True
    assert brief["run_notes"]["time_window"] == (
        "last 30 days (postings dated 2026-11-13 to 2026-12-12)"
    )
    assert brief["run_notes"]["problems"] == state["errors"] == []

    folder = output_dir / "data-analyst-bangalore"
    assert state["brief_path"] == str(folder)
    assert json.loads((folder / "brief.json").read_text(encoding="utf-8")) == brief
    assert "# Market brief: Data Analyst" in (folder / "brief.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "draft, problem",
    [
        (RuntimeError("down"), "the LLM call failed (RuntimeError: down); standard text used"),
        (None, "the LLM gave no answer; standard text used"),
    ],
)
def test_brief_is_written_without_the_llm(mock_llm, adzuna_response, draft, problem):
    state = run_on_fixture(mock_llm, adzuna_response, draft=draft)
    assert state["errors"] == [f"write_brief: {problem}"]
    assert state["brief"]["run_notes"]["problems"] == [problem]
    assert "INR 612,500 to 1,300,000" in state["brief"]["summary"]
    assert state["brief_path"]


def test_brief_survives_a_failed_save(mock_llm, adzuna_response, monkeypatch):
    monkeypatch.setattr(graph_module, "save_brief", Mock(side_effect=PermissionError("locked")))
    state = run_on_fixture(mock_llm, adzuna_response)
    problem = "the brief could not be saved (PermissionError: locked)"
    assert state["brief_path"] is None
    assert state["brief"]["run_notes"]["problems"] == [problem]
    assert state["errors"] == [f"write_brief: {problem}"]


def many_jobs(job, count):
    """Return copies of a job that the graph keeps as separate postings."""
    return make_recent(
        [job | {"id": str(i), "company": {"display_name": f"Company {i}"}} for i in range(count)]
    )


def sent_batches(extractor):
    """Return the posting IDs of every extraction call."""
    calls = extractor.with_structured_output.return_value.invoke.call_args_list
    return [
        [posting["posting_id"] for posting in json.loads(call.args[0][1].content)]
        for call in calls
    ]


def run_with_250_postings(mock_llm, job, skills):
    """Run the graph on 250 postings and return the state and the extraction model."""
    cache_jobs(FIXTURE_ARGS, many_jobs(job, 250))
    extractor = skills_llm(skills)
    mock_llm(CLEAR, searches=[search_reply(FIXTURE_ARGS)], extractor=extractor)
    state = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)
    return state, extractor


def test_250_postings_are_analysed_in_5_batches(mock_llm, adzuna_response):
    def skills(posting):
        return ["Postgres", "postgresql"] if int(posting["posting_id"]) < 100 else ["MS Excel"]

    state, extractor = run_with_250_postings(mock_llm, adzuna_response["results"][0], skills)
    batches = sent_batches(extractor)
    assert [len(batch) for batch in batches] == [50] * 5
    # Every posting is sent, and only once.
    assert sorted(int(i) for batch in batches for i in batch) == list(range(250))

    analysis = state["analysis"]
    assert (analysis["posting_count"], analysis["analysed_count"]) == (250, 250)
    assert analysis["failed_batches"] == []
    found = [(item["skill"], item["count"], item["share"]) for item in analysis["top_skills"]]
    assert found == [("excel", 150, 0.6), ("postgresql", 100, 0.4)]
    assert state["errors"] == ["write_brief: skills found: 2, fewer than the 3 wanted"]
    # The step after the batches must run once, not once per batch.
    assert visited(state).count("merge_skills") == 1


def test_two_batches_run_at_once_and_never_more(mock_llm, monkeypatch, adzuna_response):
    # Ten batches. The number must be even, so that each one finds a partner below.
    cache_jobs(FIXTURE_ARGS, many_jobs(adzuna_response["results"][0], 500))
    mock_llm(CLEAR, searches=[search_reply(FIXTURE_ARGS)])
    lock, running, seen = threading.Lock(), [], []
    # Each batch waits here for a second one, so this fails if they run one by one.
    pair = threading.Barrier(2, timeout=5)
    third_started = threading.Event()

    def extract(main, fallback, postings):
        with lock:
            running.append(1)
            seen.append(len(running))
            if len(running) > 2:
                third_started.set()
        pair.wait()
        # Give a third batch time to start, if it were allowed to.
        third_started.wait(timeout=0.2)
        with lock:
            running.pop()
        return Extraction([], [])

    monkeypatch.setattr(graph_module, "extract_batch", extract)
    build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)
    assert len(seen) == 10
    assert max(seen) == 2


def test_every_llm_node_notes_the_fallback(mock_llm, monkeypatch):
    mock_llm(CLEAR)
    fake_get_llm = graph_module.get_llm

    def get_llm(notes):
        notes.append("using fallback model backup-model")
        return fake_get_llm(notes)

    monkeypatch.setattr(graph_module, "get_llm", get_llm)
    state = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)
    for node in ("assess_clarity", "plan_search", "fetch_postings", "broaden", "write_brief"):
        assert f"{node}: using fallback model backup-model" in state["run_notes"]


def test_one_failing_batch_is_skipped_and_noted(mock_llm, adzuna_response):
    def skills(posting):
        if posting["posting_id"] == "60":
            raise RuntimeError("down")
        return ["SQL"]

    state, _ = run_with_250_postings(mock_llm, adzuna_response["results"][0], skills)
    analysis = state["analysis"]
    assert (analysis["posting_count"], analysis["analysed_count"]) == (250, 200)
    assert analysis["failed_batches"] == [2]
    # The share is of the postings that were read, so it stays at 100%.
    assert (analysis["top_skills"][0]["count"], analysis["top_skills"][0]["share"]) == (200, 1.0)
    note = (
        "analyse_batch: batch 2: main model failed (RuntimeError: down), "
        "using fallback model fake-model, fallback failed (RuntimeError: down); "
        "skipped 50 postings"
    )
    assert note in state["run_notes"]
    assert state["errors"][0] == note
    assert state["brief"]["run_notes"]["problems"][0] == note
    assert "merge_skills: 200 of 250 postings analysed, 1 of 5 batches skipped" in (
        state["run_notes"]
    )
    assert state["brief"]


def test_no_postings_make_no_extraction_call(mock_llm):
    extractor = skills_llm()
    mock_llm(CLEAR, extractor=extractor)
    state = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)
    assert sent_batches(extractor) == []
    assert state["analysis"] == {
        "posting_count": 0,
        "analysed_count": 0,
        "failed_batches": [],
        "top_skills": [],
        "skill_share_caveat": "descriptions are truncated, so shares are a lower bound.",
    }


def test_second_request_does_not_inherit_skills(mock_llm):
    mock_llm(CLEAR, CLEAR, searches=[search_reply(FIXTURE_ARGS)])
    graph = build_graph()
    first = graph.invoke({"raw_request": "Data Analyst"}, CONFIG)
    assert first["analysis"]["analysed_count"] == 9
    second = graph.invoke({"raw_request": "Data Analyst"}, CONFIG)
    assert second["batch_results"] == []
    assert second["analysis"]["top_skills"] == []


@pytest.mark.parametrize("count, sizes", [(1, [1]), (50, [50]), (51, [50, 1])])
def test_send_batches_splits_postings(count, sizes):
    sends = send_batches({"postings": [POSTING] * count})
    assert {send.node for send in sends} == {"analyse_batch"}
    assert [len(send.arg["batch_postings"]) for send in sends] == sizes
    assert [send.arg["batch_number"] for send in sends] == list(range(1, len(sizes) + 1))


def test_send_batches_without_postings_goes_to_merge():
    assert send_batches({"postings": []}) == "merge_skills"


def test_analyse_notes_the_number_of_batches():
    state = analyse({"postings": [POSTING] * 51})
    assert state["run_notes"] == ["analyse: 51 postings in 2 batches"]


def test_analyse_batch_notes_a_recovered_failure(monkeypatch):
    failing = skills_llm(lambda posting: 1 / 0)
    monkeypatch.setattr("src.graph.get_models", lambda: (failing, skills_llm()))
    update = analyse_batch({"batch_number": 3, "batch_postings": [POSTING]})
    skills = ["SQL", "Tableau", "Zoho"]
    item = {"posting_id": "1", "skills": skills, "seniority": "unspecified"}
    assert update == {
        "batch_results": [{"batch_number": 3, "items": [item]}],
        "run_notes": [
            "analyse_batch: batch 3: main model failed (ZeroDivisionError: division by zero), "
            "using fallback model fake-model; then succeeded"
        ],
    }


def test_merge_skills_when_every_batch_failed():
    results = [{"batch_number": 1, "items": None}]
    analysis = merge_skills({"postings": [POSTING], "batch_results": results})["analysis"]
    assert (analysis["analysed_count"], analysis["top_skills"]) == (0, [])


def test_country_without_adzuna_data_does_not_end_the_run(mock_llm):
    plan = PlanDraft(title_variants=["data analyst", "bi analyst"], country="ae")
    mock_llm(CLEAR, plan=plan)
    state = build_graph().invoke({"raw_request": "Data Analyst, Dubai"}, CONFIG)
    assert state["stats"]["demand"]["market_total_count"] is None
    assert state["stats"]["salary"]["currency"] is None
    assert state["stats"]["salary"]["confidence"] == "Low"


def test_broaden_works_without_the_llm(mock_llm):
    mock_llm(CLEAR, broader=RuntimeError("down"))
    state = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)
    assert (state["search_plan"].where, state["search_plan"].max_days_old) == (None, 60)
    assert "broaden: the LLM call failed (RuntimeError: down)" in state["errors"]
    assert state["brief"]


def test_unknown_country_is_noted_as_assumption(mock_llm):
    mock_llm(CLEAR, plan=PlanDraft(title_variants=["data analyst", "bi analyst"]))
    state = build_graph().invoke({"raw_request": "Data Analyst"}, CONFIG)
    assert "assumption: country unknown; searching 'in'" in state["run_notes"]


def test_second_request_does_not_inherit_postings(mock_llm):
    mock_llm(CLEAR, CLEAR, searches=[search_reply(FIXTURE_ARGS)])
    graph = build_graph()
    assert graph.invoke({"raw_request": "Data Analyst"}, CONFIG)["postings"]
    second = graph.invoke({"raw_request": "Data Analyst"}, CONFIG)
    assert (second["postings"], second["tool_calls"], second["raw_posting_count"]) == ([], [], 0)
    assert second["market_total_count"] is None


def test_unclear_request_pauses_then_resumes_with_answers(mock_llm):
    resolved = ClarityCheck(
        is_clear=True, reasons=["specific"], request=HiringRequest(role="Civil Engineer")
    )
    llm = mock_llm(UNCLEAR, resolved)
    graph = build_graph()

    paused = graph.invoke({"raw_request": "Engineer, Texas"}, CONFIG)
    assert paused["__interrupt__"][0].value == UNCLEAR.questions
    assert graph.get_state(CONFIG).next == ("clarify",)

    answers = ["Civil", "Whole state"]
    state = graph.invoke(Command(resume=answers), CONFIG)
    assert graph.get_state(CONFIG).next == ()
    assert state["clarification_answers"] == answers
    assert state["clarification_rounds"] == 1
    # The location comes from the first check and must survive the second.
    assert state["request"] == HiringRequest(role="Civil Engineer", location="Texas")
    # The node ran twice, but must leave only one note.
    assert visited(state).count("clarify") == 1
    second_prompt = llm.invoke.call_args_list[1].args[0][-1].content
    assert all(answer in second_prompt for answer in answers)
    assert not any(note.startswith("assumption") for note in state["run_notes"])


@pytest.mark.parametrize("vague_answer", ["texas city", "any"])
def test_vague_answer_gets_one_sharper_follow_up(mock_llm, vague_answer):
    follow_up = "Which city: Houston, Dallas, Austin, or all of Texas?"
    still_unclear = ClarityCheck(
        is_clear=False,
        questions=[follow_up],
        reasons=["No city named"],
        request=HiringRequest(role="Civil Engineer", country="us"),
    )
    resolved = ClarityCheck(
        is_clear=True, reasons=["City named"], request=HiringRequest(location="Houston")
    )
    llm = mock_llm(UNCLEAR, still_unclear, resolved)
    graph = build_graph()
    graph.invoke({"raw_request": "Engineer, Texas"}, CONFIG)

    paused = graph.invoke(Command(resume=["Civil", vague_answer]), CONFIG)
    assert f"Answer: {vague_answer}" in llm.invoke.call_args.args[0][-1].content
    assert paused["__interrupt__"][0].value == [follow_up]
    assert paused["request"].location == "Texas"

    state = graph.invoke(Command(resume=["Houston"]), CONFIG)
    assert graph.get_state(CONFIG).next == ()
    assert state["request"] == HiringRequest(
        role="Civil Engineer", location="Houston", country="us"
    )
    assert state["search_plan"].country == "us"
    assert not any(note.startswith("assumption") for note in state["run_notes"])


def test_vague_answers_twice_continue_with_assumption(mock_llm):
    llm = mock_llm(UNCLEAR, UNCLEAR, UNCLEAR)
    graph = build_graph()
    state = graph.invoke({"raw_request": "Engineer, Texas"}, CONFIG)
    for _ in range(2):
        assert "__interrupt__" in state
        state = graph.invoke(Command(resume=["not sure", "anywhere"]), CONFIG)
    assert "__interrupt__" not in state
    assert graph.get_state(CONFIG).next == ()
    assert llm.invoke.call_count == 3
    assert state["clarification_rounds"] == 2
    # Both rounds are in the brief, although the state's own lists hold only the last one.
    run_notes = state["brief"]["run_notes"]
    assert run_notes["questions_asked"] == UNCLEAR.questions * 2
    assert run_notes["answers_given"] == ["not sure", "anywhere"] * 2
    assert "still unclear after 2 rounds" in run_notes["assumptions"][0]
    assumptions = [note for note in state["run_notes"] if note.startswith("assumption")]
    assert len(assumptions) == 1
    assert "Texas" in assumptions[0]


def test_second_request_on_same_thread_starts_clean(mock_llm):
    resolved = ClarityCheck(is_clear=True, reasons=["ok"], request=HiringRequest(remote=True))
    other = ClarityCheck(is_clear=True, reasons=["ok"], request=HiringRequest(role="Nurse"))
    mock_llm(UNCLEAR, resolved, other)
    graph = build_graph()
    graph.invoke({"raw_request": "Engineer, Texas"}, CONFIG)
    graph.invoke(Command(resume=["Civil", "All"]), CONFIG)
    state = graph.invoke({"raw_request": "Nurse"}, CONFIG)
    assert state["request"] == HiringRequest(role="Nurse")
    assert visited(state).count("intake") == 1
    assert state["brief"]["run_notes"]["questions_asked"] == []
    assert state["brief"]["run_notes"]["answers_given"] == []
    # One per fetch attempt and three from write_brief, with none left from the first request.
    assert len(state["errors"]) == 6
    assert state["clarification_rounds"] == 0
    assert state["clarification_answers"] == []
    assert state["fetch_attempts"] == 3


@pytest.mark.parametrize(
    "unclear, rounds, expected",
    [
        (False, 0, "plan_search"),
        (True, 0, "clarify"),
        (True, 1, "clarify"),
        (True, 2, "plan_search"),  # still unclear, but no rounds left
        (False, 2, "plan_search"),
    ],
)
def test_route_after_clarity(unclear, rounds, expected):
    state = {"needs_clarification": unclear, "clarification_rounds": rounds}
    assert route_after_clarity(state) == expected


@pytest.mark.parametrize(
    "count, attempts, expected",
    [
        (0, 1, "broaden"),
        (2, 1, "broaden"),
        (2, 2, "broaden"),
        (2, 3, "analyse"),  # too few, but no attempts left
        (3, 1, "analyse"),  # exactly the target
        (4, 1, "analyse"),
        (3, 2, "analyse"),
    ],
)
def test_route_after_fetch(count, attempts, expected):
    state = {"postings": [POSTING] * count, "fetch_attempts": attempts, "search_plan": PLAN}
    assert route_after_fetch(state) == expected


@pytest.mark.parametrize("model", [HiringRequest(role="data analyst"), PLAN, POSTING])
def test_checkpoints_restore_models(model):
    # An unregistered model would come back as something other than itself.
    serializer = build_graph().checkpointer.serde
    assert serializer.loads_typed(serializer.dumps_typed(model)) == model


def test_print_mermaid_shows_every_node(capsys):
    print_mermaid()
    diagram = capsys.readouterr().out
    for node in build_graph().get_graph().nodes:
        assert node in diagram


def test_posting_accepts_adzuna_value_types():
    data = POSTING.model_dump() | {"id": 123, "salary_is_predicted": "1"}
    posting = Posting(**data)
    assert posting.id == "123"
    assert posting.salary_is_predicted is True
    assert posting.salary_min is None


# The plan that plan_search makes from the mocked LLM's draft.
FIRST_PLAN = SearchPlan(
    title_variants=["data analyst", "bi analyst"], country="in", where="Bangalore"
)
EDIT_TEXT = "add MIS analyst, use 60 days"


def plan_edit(**changes):
    """Return the LLM's reply to an edit: the first plan with these changes."""
    return PlanEdit(**(FIRST_PLAN.model_dump() | changes))


GOOD_EDIT = plan_edit(title_variants=["data analyst", "mis analyst", "bi analyst"], max_days_old=60)
GOOD_OUTCOME = (
    "applied (title_variants: data analyst, bi analyst → data analyst, mis analyst, bi analyst; "
    "max_days_old: 30 → 60)"
)


def start_for_approval(mock_llm, *edits):
    """Run until the plan needs approval. Return the graph and the paused state."""
    mock_llm(CLEAR, edits=edits)
    graph = build_graph()
    return graph, graph.invoke({"raw_request": "Data Analyst, Bangalore"}, APPROVAL_CONFIG)


def reply_to(graph, text):
    """Answer the plan approval."""
    return graph.invoke(Command(resume=text), APPROVAL_CONFIG)


def first_search(state):
    """Return the plan as first used, which broadening replaces in the state."""
    return next(note for note in state["run_notes"] if note.startswith("broaden: only"))


def approval_notes(state):
    """Return the approval notes without the node name, after checking the brief has them."""
    prefix = "approve_plan: "
    notes = [note.removeprefix(prefix) for note in state["run_notes"] if note.startswith(prefix)]
    assert state["brief"]["run_notes"]["plan_review"] == notes
    return notes


@pytest.mark.parametrize("reply", ["approve", " YES ", "", "  "])
def test_approved_plan_is_searched_unchanged(mock_llm, reply):
    graph, paused = start_for_approval(mock_llm)
    assert paused["__interrupt__"][0].value == {
        "plan": FIRST_PLAN.model_dump(),
        "message": "Approve, or describe changes",
    }
    # Nothing may be searched before the user agrees.
    assert graph.get_state(APPROVAL_CONFIG).next == ("approve_plan",)
    assert paused["fetch_attempts"] == 0

    state = reply_to(graph, reply)
    assert graph.get_state(APPROVAL_CONFIG).next == ()
    assert approval_notes(state) == ["plan approved by the user"]
    assert state["plan_edit_rounds"] == 0
    assert "only 0 of 40 postings" in first_search(state)


def test_one_edit_is_shown_again_and_then_approved(mock_llm):
    graph, _ = start_for_approval(mock_llm, GOOD_EDIT)
    paused = reply_to(graph, EDIT_TEXT)
    payload = paused["__interrupt__"][0].value
    assert payload["plan"]["title_variants"] == ["data analyst", "mis analyst", "bi analyst"]
    assert payload["plan"]["max_days_old"] == 60
    outcome = f"edit 1 '{EDIT_TEXT}': {GOOD_OUTCOME}"
    assert payload["message"] == f"{outcome}. Approve, or describe changes"
    assert paused["fetch_attempts"] == 0

    state = reply_to(graph, "yes")
    assert approval_notes(state) == [outcome, "plan approved by the user"]
    assert state["search_plan"].title_variants[:3] == ["data analyst", "mis analyst", "bi analyst"]


def test_edited_plan_reaches_the_search(mock_llm, adzuna_response):
    args = FIXTURE_ARGS | {"max_days_old": 60}
    cache_jobs(args, make_recent(adzuna_response["results"]))
    mock_llm(CLEAR, edits=[plan_edit(max_days_old=60)], searches=[search_reply(args)])
    graph = build_graph()
    graph.invoke({"raw_request": "Data Analyst, Bangalore"}, APPROVAL_CONFIG)
    reply_to(graph, "use 60 days")
    state = reply_to(graph, "approve")
    assert (state["fetch_attempts"], len(state["postings"])) == (1, 44)
    assert state["brief"]["run_notes"]["time_window"].startswith("last 60 days")


def test_invalid_edit_keeps_the_plan_and_says_why(mock_llm):
    graph, _ = start_for_approval(mock_llm, plan_edit(max_days_old=365))
    paused = reply_to(graph, "use a whole year")
    payload = paused["__interrupt__"][0].value
    outcome = (
        "edit 1 'use a whole year': not applied, because max_days_old must be 1 to 90, not 365"
    )
    assert payload["plan"] == FIRST_PLAN.model_dump()
    assert payload["message"] == f"{outcome}. Approve, or describe changes"
    state = reply_to(graph, "approve")
    assert approval_notes(state) == [outcome, "plan approved by the user"]


def test_two_edits_then_continue_without_asking(mock_llm):
    second = GOOD_EDIT.model_copy(update={"target_count": 100})
    graph, _ = start_for_approval(mock_llm, GOOD_EDIT, second)
    reply_to(graph, EDIT_TEXT)
    state = reply_to(graph, "get 100 postings")
    assert "__interrupt__" not in state
    assert graph.get_state(APPROVAL_CONFIG).next == ()
    assert approval_notes(state) == [
        f"edit 1 '{EDIT_TEXT}': {GOOD_OUTCOME}",
        "edit 2 'get 100 postings': applied (target_count: 40 → 100)",
        "limit of 2 edit rounds reached; continued with this plan without asking again",
    ]
    assert "only 0 of 100 postings" in first_search(state)


def test_each_edit_is_sent_to_the_llm_once(mock_llm, monkeypatch):
    graph, _ = start_for_approval(mock_llm, GOOD_EDIT, GOOD_EDIT)
    edited = Mock(wraps=graph_module.apply_edit)
    monkeypatch.setattr(graph_module, "apply_edit", edited)
    reply_to(graph, EDIT_TEXT)
    # The whole node runs again on resume, which must not repeat the first edit.
    reply_to(graph, "again")
    assert [call.args[2] for call in edited.call_args_list] == [EDIT_TEXT, "again"]


def test_auto_approve_never_pauses(mock_llm):
    mock_llm(CLEAR)
    state = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)
    assert "__interrupt__" not in state
    assert approval_notes(state) == ["auto-approved: plan approval is switched off"]


@pytest.mark.parametrize(
    "edit, problem",
    [
        (RuntimeError("down"), "the LLM call failed (RuntimeError: down)"),
        (None, "the LLM gave no answer"),
    ],
)
def test_failed_edit_keeps_the_plan(mock_llm, edit, problem):
    graph, _ = start_for_approval(mock_llm, edit)
    paused = reply_to(graph, EDIT_TEXT)
    assert paused["__interrupt__"][0].value["plan"] == FIRST_PLAN.model_dump()
    state = reply_to(graph, "approve")
    assert approval_notes(state)[0] == f"edit 1 '{EDIT_TEXT}': not applied, because {problem}"
    assert f"approve_plan: {problem}" in state["errors"]


def test_edit_without_effect_is_noted(mock_llm):
    graph, _ = start_for_approval(mock_llm, plan_edit())
    paused = reply_to(graph, "looks\nfine")
    message = paused["__interrupt__"][0].value["message"]
    assert message.startswith("edit 1 'looks fine': changed nothing. ")


def test_edited_place_reaches_the_brief(mock_llm, output_dir):
    moved = plan_edit(where="London", country="gb", country_quote="London")
    graph, _ = start_for_approval(mock_llm, moved)
    reply_to(graph, "search London instead")
    state = reply_to(graph, "approve")
    assert (state["request"].location, state["request"].country) == ("London", "gb")
    assert "in London" in state["brief"]["summary"]
    assert "Bangalore" not in state["brief"]["summary"]
    assert state["brief_path"] == str(output_dir / "data-analyst-london")


def test_broadening_does_not_ask_for_approval_again(mock_llm):
    graph, _ = start_for_approval(mock_llm)
    state = reply_to(graph, "approve")
    assert state["fetch_attempts"] == 3
    assert state["run_notes"].count("broaden: the wider plan was not sent for approval") == 2


def test_second_request_needs_its_own_approval(mock_llm):
    mock_llm(CLEAR, CLEAR, edits=[GOOD_EDIT, GOOD_EDIT])
    graph = build_graph()
    graph.invoke({"raw_request": "Data Analyst"}, APPROVAL_CONFIG)
    reply_to(graph, EDIT_TEXT)
    reply_to(graph, EDIT_TEXT)
    paused = graph.invoke({"raw_request": "Data Analyst"}, APPROVAL_CONFIG)
    assert paused["__interrupt__"][0].value["message"] == "Approve, or describe changes"
    assert (paused["plan_edit_rounds"], paused["plan_review"]) == (0, [])
    assert approval_notes(reply_to(graph, "approve")) == ["plan approved by the user"]


@pytest.mark.parametrize(
    "approved, rounds, expected",
    [
        (True, 0, "fetch_postings"),
        (True, 1, "fetch_postings"),
        (False, 1, "approve_plan"),
        (False, 2, "fetch_postings"),  # not approved, but no rounds left
    ],
)
def test_route_after_approval(approved, rounds, expected):
    state = {"plan_approved": approved, "plan_edit_rounds": rounds}
    assert route_after_approval(state) == expected


def test_intake_lets_the_main_model_be_tried_again():
    llm.mark_exhausted("main-model")
    intake({"raw_request": "nurse"}, CONFIG, store=InMemoryStore())
    assert not llm.is_exhausted("main-model")


def stated(default_country=None, **details):
    """Return the check of "Data Analyst, Bangalore" in which the user also states details."""
    request = HiringRequest(role="Data Analyst", location="Bangalore", country="in", **details)
    return ClarityCheck(
        is_clear=True, reasons=["ok"], request=request, default_country=default_country
    )


def run_as(graph, user_id, text="Data Analyst, Bangalore"):
    """Make a run on a new thread, so that only the store can connect it to the others."""
    config = {
        "configurable": {
            "thread_id": str(uuid4()), "require_plan_approval": False, "user_id": user_id
        }
    }
    return graph.invoke({"raw_request": text}, config)


def preference_notes(state):
    return [note for note in state["run_notes"] if "saved preference: " in note]


def test_stated_currency_is_used_in_the_same_users_next_run(mock_llm):
    mock_llm(stated(currency="USD"), stated())
    graph = build_graph()
    first = run_as(graph, "ana", "Data Analyst, Bangalore, in USD")
    assert preference_notes(first) == ["saved preference: currency=USD"]
    assert first["brief"]["run_notes"]["preferences_saved"] == ["currency=USD"]
    assert first["brief"]["run_notes"]["preferences_used"] == []

    second = run_as(graph, "ana")
    assert second["request"].currency == "USD"
    assert preference_notes(second) == ["used saved preference: currency=USD"]
    assert second["brief"]["run_notes"]["preferences_saved"] == []
    assert second["brief"]["run_notes"]["preferences_used"] == ["currency=USD"]


@pytest.mark.parametrize("other_user", ["ben", None])
def test_preferences_do_not_reach_another_user(mock_llm, other_user):
    mock_llm(stated(currency="USD"), stated())
    graph = build_graph()
    run_as(graph, "ana")
    state = run_as(graph, other_user)
    assert state["request"].currency is None
    assert preference_notes(state) == []
    assert state["brief"]["run_notes"]["preferences_used"] == []


def test_without_a_user_nothing_is_saved(mock_llm):
    mock_llm(stated(currency="USD"))
    store = InMemoryStore()
    state = run_as(build_graph(store), None)
    assert state["request"].currency == "USD"
    assert preference_notes(state) == []
    assert store.search(("preferences",)) == []


def test_stated_currency_replaces_the_saved_one(mock_llm):
    mock_llm(stated(currency="USD"), stated(currency="EUR"), stated())
    graph = build_graph()
    run_as(graph, "ana")
    second = run_as(graph, "ana")
    assert second["request"].currency == "EUR"
    assert preference_notes(second) == ["saved preference: currency=EUR"]
    assert run_as(graph, "ana")["request"].currency == "EUR"


def test_saved_age_limit_reaches_the_plan(mock_llm):
    mock_llm(stated(max_days_old=45), stated())
    graph = build_graph()
    for _ in range(2):
        state = run_as(graph, "ana")
        plan = next(n for n in state["run_notes"] if n.startswith("plan_search: {"))
        assert '"max_days_old":45' in plan
    assert preference_notes(state) == ["used saved preference: max_days_old=45"]


def test_only_a_stated_default_country_is_saved(mock_llm):
    nowhere = ClarityCheck(
        is_clear=True, reasons=["ok"], request=HiringRequest(role="Nurse", remote=True)
    )
    remote_uk = nowhere.model_copy(update={"default_country": "UK"})
    mock_llm(stated(), nowhere, remote_uk, nowhere)
    graph = build_graph()
    # "in" was only inferred from Bangalore.
    assert preference_notes(run_as(graph, "ana")) == []
    assert run_as(graph, "ana")["request"].country is None
    # A default stated now already counts for this run.
    third = run_as(graph, "ana")
    assert preference_notes(third) == [
        "saved preference: country=gb", "used saved preference: country=gb"
    ]
    assert third["search_plan"].country == "gb"
    assert run_as(graph, "ana")["search_plan"].country == "gb"


def test_preference_stated_in_an_answer_is_saved_once(mock_llm):
    mock_llm(UNCLEAR, stated(currency="USD"))
    store = InMemoryStore()
    graph = build_graph(store)
    config = {"configurable": CONFIG["configurable"] | {"user_id": "ana"}}
    graph.invoke({"raw_request": "Engineer, Texas"}, config)
    state = graph.invoke(Command(resume=["Data, in USD", "Bangalore"]), config)
    assert preference_notes(state) == ["saved preference: currency=USD"]
    assert store.get(("preferences", "ana"), "currency").value == {"value": "USD"}


def test_damaged_store_does_not_end_the_run(mock_llm, store_path):
    store_path.write_text("this is not a database, " * 50)
    mock_llm(stated(currency="USD"))
    state = run_as(build_graph(open_store()), "ana")
    assert state["request"].currency == "USD"
    assert preference_notes(state) == []
    problem = "saved preferences are not available (DatabaseError: file is not a database)"
    expected = [f"intake: {problem}", f"assess_clarity: {problem}"]
    assert state["errors"][:2] == expected
    assert state["brief"]["run_notes"]["problems"][:2] == expected
    assert set(expected) <= set(state["run_notes"])


@pytest.mark.parametrize("error", [sqlite3.OperationalError("locked"), OSError("locked")])
def test_try_preferences_returns_the_problem(error):
    preferences, problems = try_preferences(Mock(side_effect=error))
    assert preferences == {}
    assert problems == [
        f"saved preferences are not available ({type(error).__name__}: locked)"
    ]


def test_try_preferences_passes_the_arguments_on():
    assert try_preferences(lambda *args: {"args": args}, 1, 2) == ({"args": (1, 2)}, [])
