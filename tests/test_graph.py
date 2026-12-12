from itertools import groupby

import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

from src.clarity import ClarityCheck
from src.graph import (
    build_graph,
    largest_search,
    print_mermaid,
    route_after_clarity,
    route_after_fetch,
)
from src.planning import PlanDraft
from src.state import HiringRequest, Posting, SearchPlan
from src.tools import cache_path, normalise_params, write_cache
from tests.conftest import FIXTURE_ARGS, search_reply

CONFIG = {"configurable": {"thread_id": "test"}}
PLAN = SearchPlan(title_variants=["data analyst"], country="in", target_count=3)
POSTING = Posting(
    id="1",
    title="Data Analyst",
    created="2026-11-06T08:53:55Z",
    description="SQL",
    redirect_url="https://example.com/1",
)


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
        "fetch_postings",
        "broaden",
        "fetch_postings",
        "analyse",
        "compute_stats",
        "write_brief",
    ]
    assert state["fetch_attempts"] == 2
    assert state["brief"]


def cache_jobs(args, jobs, total=None):
    """Save a small result for a search, so the offline tool can find it."""
    params = normalise_params(**({"page": 1} | args))
    write_cache(params, {"count": len(jobs) if total is None else total, "results": jobs})
    assert cache_path(params).exists()


def test_enough_postings_skip_broadening(mock_llm):
    mock_llm(CLEAR, searches=[search_reply(FIXTURE_ARGS)])
    state = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)
    assert len(state["postings"]) == 44
    assert state["fetch_attempts"] == 1
    assert "broaden" not in visited(state)
    assert state["search_plan"].max_days_old == 30
    assert state["errors"] == []


def test_too_few_postings_broaden_and_merge(mock_llm, adzuna_response):
    jobs = adzuna_response["results"]
    nurse = jobs[5] | {"title": "Senior Nurse"}
    cache_jobs(FIXTURE_ARGS, jobs[:3])
    wider_args = FIXTURE_ARGS | {"where": "Karnataka", "max_days_old": 60}
    # One posting repeats the first search, and one is irrelevant.
    cache_jobs(wider_args, [jobs[2], jobs[3], nurse])
    mock_llm(
        CLEAR,
        searches=[
            search_reply(FIXTURE_ARGS, FIXTURE_ARGS | {"what": "unsaved"}),
            AIMessage("done"),
            search_reply(wider_args),
        ],
    )
    state = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)

    assert [posting.id for posting in state["postings"]] == [str(job["id"]) for job in jobs[:4]]
    assert state["fetch_attempts"] == 2
    assert state["raw_posting_count"] == 6
    calls = [(call["attempt"], call["source"]) for call in state["tool_calls"]]
    assert calls == [(1, "cache"), (1, None), (2, "cache")]
    plan = state["search_plan"]
    assert plan.title_variants == ["data analyst", "bi analyst", "reporting analyst"]
    assert (plan.where, plan.max_days_old) == ("Karnataka", 60)

    notes = state["run_notes"]
    assert sum("search_jobs(" in note for note in notes) == 3
    assert any(note.startswith("broaden: only 3 of 40 postings") for note in notes)
    assert any("1 irrelevant, 4 unique" in note for note in notes)
    # Errors appear in the notes as well as in their own list.
    assert len(state["errors"]) == 1 and state["errors"][0] in notes


@pytest.mark.parametrize("totals", [(90, 20, 50), (20, 90, 50), (20, 50, 90)])
def test_market_total_is_max_across_searches_and_attempts(mock_llm, adzuna_response, totals):
    second_args = FIXTURE_ARGS | {"what": "bi analyst"}
    wider_args = FIXTURE_ARGS | {"where": "Karnataka"}
    searches = [FIXTURE_ARGS, second_args, wider_args]
    for args, total in zip(searches, totals):
        cache_jobs(args, adzuna_response["results"][:1], total)
    failing = FIXTURE_ARGS | {"what": "unsaved"}
    mock_llm(
        CLEAR,
        searches=[
            search_reply(FIXTURE_ARGS, second_args, failing),
            AIMessage("done"),
            search_reply(wider_args),
        ],
    )
    state = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)
    assert state["fetch_attempts"] == 2
    assert state["market_total_count"] == 90
    demand = {"market_total_count": 90, "search": searches[totals.index(90)], "sample_size": 1}
    assert state["stats"]["demand"] == demand


@pytest.mark.parametrize("counts, expected", [([], None), ([None], None), ([None, 0], 0)])
def test_largest_search_ignores_unknown_counts(counts, expected):
    largest = largest_search([{"total_count": count} for count in counts])
    assert (largest and largest["total_count"]) == expected


def test_stats_reach_the_brief(mock_llm):
    mock_llm(CLEAR, searches=[search_reply(FIXTURE_ARGS)])
    state = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, CONFIG)
    stats = state["brief"]["stats"]
    assert stats == state["stats"]
    assert stats["demand"]["market_total_count"] == 632
    assert stats["demand"]["sample_size"] == 44
    assert stats["salary"]["currency"] == "INR"
    assert stats["salary"]["confidence"] == "Medium"
    assert len(stats["top_employers"]) == 5
    assert stats["recency"]["oldest"] == "2019-06-05"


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
    assert "broaden: the LLM call failed (RuntimeError)" in state["errors"]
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
    assert state["clarification_rounds"] == 0
    assert state["clarification_answers"] == []
    assert state["fetch_attempts"] == 2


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
        (2, 2, "analyse"),  # too few, but no attempts left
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
