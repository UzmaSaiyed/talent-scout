"""Run the agent from the terminal.

Usage: python -m src.cli "Data Analyst, Bangalore" [--verbose] [--auto-approve]
       [--save-sample NAME] [--user ID]
Pauses for answers if the request is unclear, and for approval of the search plan.
Prints the search, the postings, their skills and statistics, and then the brief, which is
also saved in output/<slug>/, or in samples/<name>/ with --save-sample.
"""

import argparse
import re
import sys
from typing import Any
from uuid import uuid4

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from src.brief import MarketBrief
from src.graph import build_graph
from src.llm import describe_error
from src.memory import USER_ID_PATTERN
from src.planning import describe_value
from src.render import to_markdown
from src.state import AgentState, Posting
from src.stats import NO_DOMINANT_EMPLOYER
from src.store import open_store

POSTINGS_SHOWN = 5


def ask_user(questions: list[str]) -> list[str]:
    """Show each question and read its answer."""
    print("\nA few details would help:")
    return [input(f"- {question}\n  > ") for question in questions]


def format_plan(plan: dict[str, Any]) -> list[str]:
    """List the plan's settings, one per line."""
    return [
        f"Job titles, in search order: {', '.join(plan['title_variants'])}",
        f"Country: {plan['country'].upper()}",
        f"Place: {describe_value('where', plan['where'])}",
        f"Maximum age of postings: {plan['max_days_old']} days",
        f"Postings wanted: {plan['target_count']}",
    ]


def ask_plan(payload: dict[str, Any]) -> str:
    """Show the search plan and read the user's approval or changes."""
    print_list("Proposed search plan", format_plan(payload["plan"]))
    return input(f"\n{payload['message']} (Enter = approve)\n  > ")


def run_agent(
    graph: CompiledStateGraph,
    raw_request: str,
    auto_approve: bool = False,
    sample_name: str | None = None,
    user_id: str | None = None,
) -> AgentState:
    """Run the graph to the end, asking the user when it pauses."""
    # Resuming only works on the same thread, so every call shares this config.
    config = {
        "configurable": {
            "thread_id": str(uuid4()),
            "require_plan_approval": not auto_approve,
            "sample_name": sample_name,
            "user_id": user_id,
        }
    }
    next_input: Any = {"raw_request": raw_request}
    while True:
        graph.invoke(next_input, config)
        snapshot = graph.get_state(config)
        if not snapshot.interrupts:
            return snapshot.values
        payload = snapshot.interrupts[0].value
        # The plan arrives as a dict, and clarifying questions as a list.
        ask = ask_plan if isinstance(payload, dict) else ask_user
        next_input = Command(resume=ask(payload))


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


def format_amount(value: float | None, currency: str | None) -> str:
    """Show annual pay with its currency."""
    return "not enough data" if value is None else f"{currency} {value:,.0f}"


def format_market_total(demand: dict[str, Any]) -> str:
    """Show Adzuna's match count and the search it belongs to."""
    if demand["market_total_count"] is None:
        return "unknown"
    # After broadening, the count usually covers a larger area than the user asked for.
    search = ", ".join(f"{name}={value!r}" for name, value in demand["search"].items())
    return f"{demand['market_total_count']:,} (largest search: {search})"


def format_salary_stats(salary: dict[str, Any]) -> list[str]:
    """List the salary numbers, one per line."""
    share = salary["disclosure_share"]
    return [
        *(
            f"{name}: {format_amount(salary[name], salary['currency'])}"
            for name in ("median", "p25", "p75")
        ),
        f"n_with_salary: {salary['n_with_salary']}",
        f"disclosure_share: {'unknown' if share is None else f'{share:.0%}'}",
        f"excluded (zero or missing end): {salary['n_missing_end']}",
    ]


def format_employers(top: list[dict[str, Any]] | str) -> list[str]:
    """List the top employers, or say that none stands out."""
    if top == NO_DOMINANT_EMPLOYER:
        return ["no dominant employer (none has more than 1 posting)"]
    return [f"{item['company']}: {item['count']}" for item in top]


def print_list(heading: str, lines: list[str]) -> None:
    """Print a heading and its items."""
    print(f"\n{heading}:")
    for line in lines or ["none"]:
        print(f"- {line}")


def format_skill(item: dict[str, Any]) -> str:
    """Show how many postings name a skill, and how far the share can be trusted."""
    return (
        f"{item['label']}: {item['count']} ({item['share']:.0%}) | "
        f"{item['confidence']} ({item['confidence_reason']})"
    )


def print_skills(analysis: dict[str, Any]) -> None:
    """Print the skills named most often, and how many postings they come from."""
    source = f"from {analysis['analysed_count']} of {analysis['posting_count']} postings"
    print_list(f"Top skills ({source})", [format_skill(item) for item in analysis["top_skills"]])
    print(f"Note: {analysis['skill_share_caveat']}")


def print_stats(stats: dict[str, Any]) -> None:
    """Print the numbers from compute_stats."""
    salary, recent = stats["salary"], stats["recency"]
    print(f"\nMarket total on Adzuna: {format_market_total(stats['demand'])}")
    print_list("Salary (annual)", format_salary_stats(salary))
    print_list(
        "Recency (windows overlap)",
        [
            *(f"last {days} days: {recent[f'last_{days}_days']}" for days in (7, 14, 30)),
            f"newest: {recent['newest'] or 'none'}",
            f"oldest: {recent['oldest'] or 'none'}",
        ],
    )
    print_list("Top 5 employers", format_employers(stats["top_employers"]))
    print_list(
        "Confidence",
        [
            f"salary: {salary['confidence']} ({salary['confidence_reason']})",
            f"disclosure_share: {salary['disclosure_confidence']} "
            f"({salary['disclosure_confidence_reason']})",
        ],
    )


def print_brief(state: AgentState) -> None:
    """Print the brief and where it was saved."""
    print(f"\n{to_markdown(MarketBrief.model_validate(state['brief']))}")
    if state["brief_path"]:
        print(f"Brief saved to {state['brief_path']}")


def print_report(state: AgentState, verbose: bool) -> None:
    """Print what was searched and found."""
    print("\nFinal request:")
    print(state["request"].model_dump_json(indent=2))
    for note in state["run_notes"]:
        if note.startswith("assumption:"):
            print(note)

    # Broadening replaces the plan, so say when this is not the one searched first.
    broadened = state["fetch_attempts"] - 1
    times = "1 time" if broadened == 1 else f"{broadened} times"
    widened = f" (widened {times})" if broadened else ""
    print(f"\nSearch plan{widened}:")
    print(state["search_plan"].model_dump_json(indent=2))

    print_list("Tool calls", [format_call(call) for call in state["tool_calls"]])
    print(f"\nFetch attempts: {state['fetch_attempts']}")
    print(f"Postings before age filter, relevance filter and dedupe: {state['raw_posting_count']}")
    print(f"Postings after: {len(state['postings'])}")
    shown = state["postings"][:POSTINGS_SHOWN]
    print_list(f"First {POSTINGS_SHOWN} postings", [format_posting(item) for item in shown])
    print_skills(state["analysis"])
    print_stats(state["stats"])
    print_brief(state)

    # Always shown, because they may explain why few postings were found.
    if state.get("errors"):
        print_list("Problems", state["errors"])
    if verbose:
        print_list("Run notes", state["run_notes"])


def parse_sample_name(text: str) -> str:
    """Check the folder name given with --save-sample."""
    # Without slashes and dots, the name cannot point outside samples/.
    if not re.fullmatch(r"[A-Za-z0-9_-]+", text):
        raise argparse.ArgumentTypeError("use only letters, digits, hyphens and underscores")
    return text


def parse_user_id(text: str) -> str:
    """Check the ID given with --user."""
    if not re.fullmatch(USER_ID_PATTERN, text):
        raise argparse.ArgumentTypeError(
            "use 1 to 64 letters, digits, hyphens and underscores"
        )
    return text


def main(argv: list[str] | None = None) -> int:
    """Parse the arguments, run the agent, and print the result."""
    parser = argparse.ArgumentParser(description="Talent Market Scout")
    parser.add_argument("request", help='hiring request, e.g. "Data Analyst, Bangalore"')
    parser.add_argument(
        "--verbose", action="store_true", help="also print the run notes, and errors in full"
    )
    parser.add_argument(
        "--auto-approve", action="store_true", help="search without asking to approve the plan"
    )
    parser.add_argument(
        "--save-sample",
        metavar="NAME",
        type=parse_sample_name,
        help="save the brief in samples/NAME/ instead of output/",
    )
    parser.add_argument(
        "--user",
        metavar="ID",
        type=parse_user_id,
        help="whose preferences to use and save (kept in cache/store.sqlite)",
    )
    args = parser.parse_args(argv)

    # Postings can hold characters that a Windows console encoding lacks, which would
    # otherwise crash the report.
    sys.stdout.reconfigure(errors="replace")
    try:
        graph = build_graph(open_store())
        state = run_agent(
            graph, args.request, args.auto_approve, args.save_sample, args.user
        )
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.")
        return 1
    except Exception as error:
        # The full traceback is only useful for finding a bug.
        if args.verbose:
            raise
        print(f"\nRun failed: {describe_error(error)}")
        return 1

    print_report(state, args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
