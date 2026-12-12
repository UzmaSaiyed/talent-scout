import pytest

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


def visited(state):
    """Return the node names from the run notes, in order."""
    return [note.split(":")[0] for note in state["run_notes"]]


def test_clear_request_reaches_end_after_broadening_once():
    graph = build_graph()
    state = graph.invoke({"request": HiringRequest(role="data analyst")}, CONFIG)
    assert graph.get_state(CONFIG).next == ()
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


def test_unclear_request_is_clarified_and_reaches_end():
    graph = build_graph()
    state = graph.invoke({"request": HiringRequest()}, CONFIG)
    assert graph.get_state(CONFIG).next == ()
    assert visited(state)[:4] == ["intake", "assess_clarity", "clarify", "plan_search"]
    assert len(state["clarification_answers"]) == len(state["clarification_questions"]) == 1
    assert state["brief"]


def test_second_request_on_same_thread_gets_fresh_attempts():
    graph = build_graph()
    graph.invoke({"request": HiringRequest(role="data analyst")}, CONFIG)
    state = graph.invoke({"request": HiringRequest(role="data engineer")}, CONFIG)
    assert state["fetch_attempts"] == 2
    assert visited(state).count("broaden") == 2


@pytest.mark.parametrize("unclear, expected", [(True, "clarify"), (False, "plan_search")])
def test_route_after_clarity(unclear, expected):
    assert route_after_clarity({"needs_clarification": unclear}) == expected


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
