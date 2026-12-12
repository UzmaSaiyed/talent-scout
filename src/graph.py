"""The agent graph. Nodes are stubs for now: no LLM or Adzuna calls.

Print the diagram with: python -m src.graph
"""

from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.state import AgentState, HiringRequest, Posting, SearchPlan

# One normal fetch plus one broader one, to limit API use and waiting time.
MAX_FETCH_ATTEMPTS = 2


def intake(state: AgentState) -> AgentState:
    """Stub: accept the request."""
    # Reset, or a second request on the same thread would start with no attempts left.
    return {"fetch_attempts": 0, "run_notes": ["intake: request received"]}


def assess_clarity(state: AgentState) -> AgentState:
    """Stub: only a missing role needs clarification."""
    unclear = not state["request"].role
    return {
        "needs_clarification": unclear,
        "clarification_questions": ["Which role are you hiring for?"] if unclear else [],
        "run_notes": [f"assess_clarity: needs_clarification={unclear}"],
    }


def clarify(state: AgentState) -> AgentState:
    """Stub: placeholder answers. The real node will pause with interrupt()."""
    answers = ["stub answer" for _ in state["clarification_questions"]]
    return {"clarification_answers": answers, "run_notes": ["clarify: stub answers used"]}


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
    """Ask the user only when the request is unclear."""
    return "clarify" if state["needs_clarification"] else "plan_search"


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
    graph.add_edge("clarify", "plan_search")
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
