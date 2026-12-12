"""The agent graph. analyse and write_brief are still stubs.

Print the diagram with: python -m src.graph
"""

from datetime import datetime, timezone
from typing import Any, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from src.clarity import ClarityCheck, build_messages, merge_requests
from src.fetch import dedupe, filter_relevant, parse_postings, run_searches
from src.llm import get_llm
from src.planning import (
    BroadenDraft,
    PlanDraft,
    broaden_messages,
    build_plan,
    plan_messages,
    widen_plan,
)
from src.state import AgentState, HiringRequest, Posting, SearchPlan
from src.stats import (
    COUNTRY_CURRENCY,
    confidence,
    pay_is_consistent,
    recency,
    salary_summary,
    share_is_consistent,
    top_employers,
)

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
        "postings": [],
        "raw_posting_count": 0,
        "market_total_count": None,
        "tool_calls": [],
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
    """Ask the LLM for title variants and a place, and build the search plan."""
    request = state["request"]
    llm = get_llm().with_structured_output(PlanDraft)
    plan, assumptions = build_plan(request, llm.invoke(plan_messages(request)))
    return {
        "search_plan": plan,
        "run_notes": [f"plan_search: {plan.model_dump_json()}", *assumptions],
    }


def largest_search(tool_calls: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the search with the most matches on Adzuna, or None if no count is known."""
    counted = [call for call in tool_calls if call["total_count"] is not None]
    return max(counted, key=lambda call: call["total_count"], default=None)


def fetch_postings(state: AgentState) -> AgentState:
    """Run the plan's searches and add the relevant, unique postings to the state."""
    plan = state["search_plan"]
    attempts = state["fetch_attempts"] + 1
    results = run_searches(get_llm(), plan)
    parsed, malformed = parse_postings(results.raw_jobs)

    role = state["request"].role
    titles = plan.title_variants + ([role] if role else [])
    relevant = filter_relevant(parsed, titles)
    # Postings from an earlier attempt are kept, because this list replaces the old one.
    postings = dedupe(state["postings"] + relevant)

    tool_calls = state["tool_calls"] + [{"attempt": attempts} | call for call in results.calls]
    # The maximum, not the sum, because the same posting can match several searches.
    largest = largest_search(tool_calls)

    summary = (
        f"attempt {attempts}: {len(results.raw_jobs)} results, {malformed} malformed, "
        f"{len(parsed) - len(relevant)} irrelevant, {len(postings)} unique postings in total"
    )
    return {
        "postings": postings,
        "raw_posting_count": state["raw_posting_count"] + len(results.raw_jobs),
        "market_total_count": largest["total_count"] if largest else None,
        "tool_calls": tool_calls,
        "fetch_attempts": attempts,
        "run_notes": [f"fetch_postings: {note}" for note in [*results.notes, summary]],
        "errors": [f"fetch_postings: {error}" for error in results.errors],
    }


def broaden(state: AgentState) -> AgentState:
    """Widen the search plan: more titles, a larger area and older postings."""
    plan = state["search_plan"]
    count = len(state["postings"])
    notes, errors = [], []
    try:
        llm = get_llm().with_structured_output(BroadenDraft)
        draft = llm.invoke(broaden_messages(plan, count))
    # The postings found so far are still useful, so widen without the LLM instead of
    # ending the run.
    except Exception as error:
        draft = None
        errors.append(f"broaden: the LLM call failed ({type(error).__name__})")
        notes.append(f"{errors[0]}; searching the whole country")
    wider = widen_plan(plan, draft)
    notes.append(
        f"broaden: only {count} of {plan.target_count} postings, "
        f"widened to {wider.model_dump_json()}"
    )
    return {"search_plan": wider, "run_notes": notes, "errors": errors}


def analyse(state: AgentState) -> AgentState:
    """Stub: count the postings."""
    return {
        "analysis": {"posting_count": len(state["postings"])},
        "run_notes": ["analyse: stub analysis"],
    }


def compute_stats(state: AgentState) -> AgentState:
    """Compute the brief's numbers from the postings and Adzuna's match counts."""
    postings = state["postings"]
    # Not request.currency: that is what the user wants to read, not what Adzuna sends.
    # None for a country Adzuna does not cover, which must not end the run.
    currency = COUNTRY_CURRENCY.get(state["search_plan"].country)
    salary = salary_summary(postings, currency)
    share_consistent = share_is_consistent(salary["disclosure_share"], len(postings))
    largest = largest_search(state["tool_calls"])
    stats = {
        "demand": {
            "market_total_count": state["market_total_count"],
            # Says what the count covers: after broadening it is usually a larger area.
            "search": largest["args"] if largest else None,
            "sample_size": len(postings),
        },
        "salary": salary
        | {
            "currency": currency,
            "confidence": confidence(salary["n_with_salary"], pay_is_consistent(salary)),
            "disclosure_confidence": confidence(len(postings), share_consistent),
        },
        "recency": recency(postings, datetime.now(timezone.utc)),
        "top_employers": top_employers(postings),
    }
    note = (
        f"compute_stats: {len(postings)} postings, {salary['n_with_salary']} usable salaries, "
        f"{state['market_total_count']} matches on Adzuna"
    )
    return {"stats": stats, "run_notes": [note]}


def write_brief(state: AgentState) -> AgentState:
    """Stub: wrap the analysis and stats in a placeholder brief."""
    return {
        "brief": {
            "summary": "stub brief",
            "analysis": state["analysis"],
            "stats": state["stats"],
        },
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
        compute_stats,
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
    graph.add_edge("analyse", "compute_stats")
    graph.add_edge("compute_stats", "write_brief")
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
