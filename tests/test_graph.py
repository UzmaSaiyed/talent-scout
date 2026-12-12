import pytest
from langgraph.types import Command

from src.clarity import ClarityCheck
from src.graph import build_graph, print_mermaid, route_after_clarity, route_after_fetch
from src.state import HiringRequest, Posting, SearchPlan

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
    assert visited(state) == [
        "intake",
        "assess_clarity",
        "plan_search",
        "fetch_postings",
        "broaden",
        "fetch_postings",
        "analyse",
        "write_brief",
    ]
    assert state["fetch_attempts"] == 2
    assert state["brief"]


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
