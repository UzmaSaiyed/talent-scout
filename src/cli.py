"""Run the agent from the terminal.

Usage: python -m src.cli "Data Analyst, Bangalore" [--verbose]
Stops after the search for now, and prints what was searched and found.
"""

import argparse
import sys
from typing import Any
from uuid import uuid4

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from src.graph import build_graph
from src.state import AgentState, Posting

# analyse and write_brief are still stubs, so their output would be meaningless.
STOP_BEFORE = ["analyse"]
POSTINGS_SHOWN = 5


def ask_user(questions: list[str]) -> list[str]:
    """Show each question and read its answer."""
    print("\nA few details would help:")
    return [input(f"- {question}\n  > ") for question in questions]


def run_agent(graph: CompiledStateGraph, raw_request: str) -> AgentState:
    """Run the graph until the search is finished, asking the user when it pauses."""
    # Resuming only works on the same thread, so every call shares this config.
    config = {"configurable": {"thread_id": str(uuid4())}}
    next_input: Any = {"raw_request": raw_request}
    while True:
        graph.invoke(next_input, config, interrupt_before=STOP_BEFORE)
        snapshot = graph.get_state(config)
        # Only clarify creates an interrupt; stopping before analyse does not.
        if not snapshot.interrupts:
            return snapshot.values
        next_input = Command(resume=ask_user(snapshot.interrupts[0].value))


def format_call(call: dict[str, Any]) -> str:
    """Describe one tool call: its parameters, source and result count."""
    args = ", ".join(f"{name}={value!r}" for name, value in call["args"].items())
    outcome = f"{call['source']}, {call['result_count']} results" if call["source"] else "failed"
    return f"[attempt {call['attempt']}] {call['name']}({args}) -> {outcome}"


def format_salary(low: float | None, high: float | None) -> str:
    """Show a salary range, with "?" for a missing end."""
    if low is None and high is None:
        return "not given"
    return "–".join("?" if value is None else f"{value:,.0f}" for value in (low, high))


def format_posting(posting: Posting) -> str:
    """Describe one posting on a single line."""
    salary = format_salary(posting.salary_min, posting.salary_max)
    return (
        f"{posting.title} | {posting.company or 'unknown company'} | "
        f"salary: {salary} | salary_is_predicted: {posting.salary_is_predicted}"
    )


def print_list(heading: str, lines: list[str]) -> None:
    """Print a heading and its items."""
    print(f"\n{heading}:")
    for line in lines or ["none"]:
        print(f"- {line}")


def print_report(state: AgentState, verbose: bool) -> None:
    """Print what was searched and found."""
    print("\nFinal request:")
    print(state["request"].model_dump_json(indent=2))
    for note in state["run_notes"]:
        if note.startswith("assumption:"):
            print(note)

    # Broadening replaces the plan, so say when this is not the one searched first.
    widened = " (widened after attempt 1)" if state["fetch_attempts"] > 1 else ""
    print(f"\nSearch plan{widened}:")
    print(state["search_plan"].model_dump_json(indent=2))

    print_list("Tool calls", [format_call(call) for call in state["tool_calls"]])
    print(f"\nFetch attempts: {state['fetch_attempts']}")
    print(f"Postings before dedupe and relevance filter: {state['raw_posting_count']}")
    print(f"Postings after: {len(state['postings'])}")
    shown = state["postings"][:POSTINGS_SHOWN]
    print_list(f"First {POSTINGS_SHOWN} postings", [format_posting(item) for item in shown])

    # Always shown, because they may explain why few postings were found.
    if state.get("errors"):
        print_list("Problems", state["errors"])
    if verbose:
        print_list("Run notes", state["run_notes"])


def main(argv: list[str] | None = None) -> int:
    """Parse the arguments, run the agent, and print the result."""
    parser = argparse.ArgumentParser(description="Talent Market Scout")
    parser.add_argument("request", help='hiring request, e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--verbose", action="store_true", help="also print the run notes")
    args = parser.parse_args(argv)

    # Postings can hold characters that a Windows console encoding lacks, which would
    # otherwise crash the report.
    sys.stdout.reconfigure(errors="replace")
    try:
        state = run_agent(build_graph(), args.request)
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.")
        return 1

    print_report(state, args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
