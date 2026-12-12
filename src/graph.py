"""The agent graph. Nodes from plan_search onward are still stubs.

Print the diagram with: python -m src.graph
"""

from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from src.clarity import ClarityCheck, build_messages, merge_requests
from src.llm import get_llm
from src.state import AgentState, HiringRequest, Posting, SearchPlan

# One normal fetch plus one broader one, to limit API use and waiting time.
MAX_FETCH_ATTEMPTS = 2
# After this many rounds of questions, carry on with what we know.
MAX_CLARIFICATION_ROUNDS = 2


def intake(state: AgentState) -> AgentState:
    """Set every per-request field to its starting value."""
    # Without this, a second request on the same thread would inherit the first one's
    # details and have no question rounds or fetch attempts left.
    return {
        "request": HiringRequest(),
        "clarification_questions": [],
        "clarification_answers": [],
        "clarification_rounds": 0,
        "fetch_attempts": 0,
        "run_notes": ["intake: request received"],
    }


def assess_clarity(state: AgentState) -> AgentState:
    """Ask the LLM whether the request is clear, and collect the details given."""
    llm = get_llm().with_structured_output(ClarityCheck)
    check = llm.invoke(build_messages(state))
    request = merge_requests(state["request"], check.request)
    reasons = "; ".join(check.reasons)
    notes = [f"assess_clarity: is_clear={check.is_clear} ({reasons})"]
    # Recorded here because routing functions cannot change the state.
    if not check.is_clear and state["clarification_rounds"] >= MAX_CLARIFICATION_ROUNDS:
        details = request.model_dump_json(exclude_none=True)
        notes.append(
            f"assumption: still unclear after {MAX_CLARIFICATION_ROUNDS} rounds "
            f"({reasons}); continuing with {details}"
        )
    return {
        "request": request,
        "needs_clarification": not check.is_clear,
        "clarification_questions": check.questions,
        "run_notes": notes,
    }


def clarify(state: AgentState) -> AgentState:
    """Pause for the user's answers, then store them."""
    # Must stay first: the whole node runs again on resume, so anything above this
    # line would happen twice.
    answers = interrupt(state["clarification_questions"])
    rounds = state["clarification_rounds"] + 1
    return {
        "clarification_answers": answers,
        "clarification_rounds": rounds,
        "run_notes": [f"clarify: round {rounds} answers: {answers}"],
    }


def plan_search(state: AgentState) -> AgentState:
    """Stub: build a minimal plan from the request."""
    request = state["request"]
    plan = SearchPlan(
        title_variants=[request.role or "stub role"],
        country="in",
        where=request.location,
    )
    return {"search_plan": plan, "run_notes": ["plan_search: stub plan created"]}


def fetch_postings(state: AgentState) -> AgentState:
    """Stub: find nothing, which also exercises the broaden loop."""
    attempts = state["fetch_attempts"] + 1
    return {
        "postings": [],
        "fetch_attempts": attempts,
        "run_notes": [f"fetch_postings: attempt {attempts}, 0 postings"],
    }


def broaden(state: AgentState) -> AgentState:
    """Stub: the real node will loosen the search plan."""
    return {"run_notes": ["broaden: plan unchanged (stub)"]}


def analyse(state: AgentState) -> AgentState:
    """Stub: count the postings."""
    return {
        "analysis": {"posting_count": len(state["postings"])},
        "run_notes": ["analyse: stub analysis"],
    }


def write_brief(state: AgentState) -> AgentState:
    """Stub: wrap the analysis in a placeholder brief."""
    return {
        "brief": {"summary": "stub brief", "analysis": state["analysis"]},
        "run_notes": ["write_brief: stub brief"],
    }


def route_after_clarity(state: AgentState) -> Literal["clarify", "plan_search"]:
    """Ask the user when the request is unclear and a round is left."""
    rounds_left = state["clarification_rounds"] < MAX_CLARIFICATION_ROUNDS
    if state["needs_clarification"] and rounds_left:
        return "clarify"
    return "plan_search"


def route_after_fetch(state: AgentState) -> Literal["broaden", "analyse"]:
    """Broaden when there are too few postings and an attempt is left."""
    too_few = len(state["postings"]) < state["search_plan"].target_count
    if too_few and state["fetch_attempts"] < MAX_FETCH_ATTEMPTS:
        return "broaden"
    return "analyse"


def build_graph() -> CompiledStateGraph:
    """Connect the nodes and compile with in-memory checkpoints."""
    graph = StateGraph(AgentState)
    for node in (
        intake,
        assess_clarity,
        clarify,
        plan_search,
        fetch_postings,
        broaden,
        analyse,
        write_brief,
    ):
        graph.add_node(node.__name__, node)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "assess_clarity")
    graph.add_conditional_edges("assess_clarity", route_after_clarity)
    # Check again, because the answers may still be too vague.
    graph.add_edge("clarify", "assess_clarity")
    graph.add_edge("plan_search", "fetch_postings")
    graph.add_conditional_edges("fetch_postings", route_after_fetch)
    graph.add_edge("broaden", "fetch_postings")
    graph.add_edge("analyse", "write_brief")
    graph.add_edge("write_brief", END)

    # LangGraph plans to stop restoring custom types that are not registered here.
    # Any new model stored in the state must be added to this list.
    serializer = JsonPlusSerializer(
        allowed_msgpack_modules=[HiringRequest, SearchPlan, Posting]
    )
    return graph.compile(checkpointer=MemorySaver(serde=serializer))


def print_mermaid() -> None:
    """Print the graph as a Mermaid diagram."""
    print(build_graph().get_graph().draw_mermaid())


if __name__ == "__main__":
    print_mermaid()
