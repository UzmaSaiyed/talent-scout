"""Run the agent from the terminal.

Usage: python -m src.cli "Data Analyst, Bangalore"
Stops after clarification for now and prints the final HiringRequest.
"""

import argparse
from typing import Any
from uuid import uuid4

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from src.graph import build_graph
from src.state import AgentState

# The last nodes are still stubs, so searching would use API calls for no real brief.
STOP_BEFORE = ["plan_search"]


def ask_user(questions: list[str]) -> list[str]:
    """Show each question and read its answer."""
    print("\nA few details would help:")
    return [input(f"- {question}\n  > ") for question in questions]


def run_clarification(graph: CompiledStateGraph, raw_request: str) -> AgentState:
    """Run the graph until the request is settled, asking the user when it pauses."""
    # Resuming only works on the same thread, so every call shares this config.
    config = {"configurable": {"thread_id": str(uuid4())}}
    next_input: Any = {"raw_request": raw_request}
    while True:
        graph.invoke(next_input, config, interrupt_before=STOP_BEFORE)
        snapshot = graph.get_state(config)
        # Only clarify creates an interrupt; stopping before plan_search does not.
        if not snapshot.interrupts:
            return snapshot.values
        next_input = Command(resume=ask_user(snapshot.interrupts[0].value))


def main(argv: list[str] | None = None) -> int:
    """Parse the arguments, run clarification, and print the result."""
    parser = argparse.ArgumentParser(description="Talent Market Scout")
    parser.add_argument("request", help='hiring request, e.g. "Data Analyst, Bangalore"')
    args = parser.parse_args(argv)

    try:
        state = run_clarification(build_graph(), args.request)
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.")
        return 1

    print("\nFinal request:")
    print(state["request"].model_dump_json(indent=2))
    for note in state["run_notes"]:
        if note.startswith("assumption:"):
            print(note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
