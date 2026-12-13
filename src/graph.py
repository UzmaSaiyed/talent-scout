"""The agent graph, from the hiring request to the saved brief.

Print the diagram with: python -m src.graph
"""

import math
import sqlite3
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Overwrite, Send, interrupt

from src.brief import MarketBrief, brief_messages, build_brief
from src.clarity import ClarityCheck, build_messages, merge_requests
from src.extract import extract_batch
from src.fetch import (
    dedupe,
    drop_counts,
    drop_reasons,
    filter_recent,
    filter_relevant,
    parse_postings,
    run_searches,
    titles_for_attempt,
)
from src.llm import describe_error, get_llm, get_models, start_run
from src.memory import (
    describe_preferences,
    fill_request,
    get_user_id,
    load_preferences,
    save_preferences,
)
from src.planning import (
    BroadenDraft,
    PlanDraft,
    PlanEdit,
    apply_edit,
    broaden_messages,
    build_plan,
    describe_changes,
    edit_messages,
    move_request,
    plan_messages,
    widen_plan,
)
from src.render import save_brief
from src.skills import SHARE_CAVEAT, top_skills
from src.state import AgentState, HiringRequest, Posting, SearchPlan, SkillBatch
from src.stats import (
    COUNTRY_CURRENCY,
    confidence,
    pay_confidence_reason,
    pay_is_consistent,
    recency,
    salary_summary,
    share_confidence_reason,
    share_is_consistent,
    top_employers,
)

# One normal fetch plus up to two broader ones, to limit API use and waiting time.
MAX_FETCH_ATTEMPTS = 3
# After this many rounds of questions, carry on with what we know.
MAX_CLARIFICATION_ROUNDS = 2
# After this many edits of the plan, search with it instead of asking again.
MAX_PLAN_EDIT_ROUNDS = 2
APPROVAL_MESSAGE = "Approve, or describe changes"
# An empty reply counts too, so that pressing Enter is enough.
APPROVALS = ("approve", "yes", "")
# Postings per extraction call. One full page from Adzuna, so that a normal run, which needs
# only one page, makes a single call.
BATCH_SIZE = 50
# Tasks run at the same time. All batches at once would hit Gemini's per-minute limit.
MAX_CONCURRENCY = 2


def utc_now() -> datetime:
    """Return the current time. A separate function, so tests can fix the date."""
    return datetime.now(timezone.utc)


def try_preferences(
    action: Callable[..., dict[str, Any]], *args: Any
) -> tuple[dict[str, Any], list[str]]:
    """Load or save preferences. Returns them, or none and the problem if the store fails."""
    try:
        return action(*args), []
    # The store is a file, which can be locked or damaged. The run works without preferences.
    except (sqlite3.Error, OSError) as error:
        return {}, [f"saved preferences are not available ({describe_error(error)})"]


def intake(state: AgentState, config: RunnableConfig, *, store: BaseStore) -> AgentState:
    """Set every per-request field to its starting value, and load the user's preferences."""
    # The daily quota may have been renewed since the last request in this process.
    start_run()
    preferences, problems = try_preferences(load_preferences, store, get_user_id(config))
    problems = [f"intake: {problem}" for problem in problems]
    # Without this, a second request on the same thread would inherit the first one's
    # details and have no question rounds or fetch attempts left.
    return {
        "request": HiringRequest(),
        # Only loaded here. plan_search applies them, because the request has not been read yet,
        # so nobody knows what it leaves out.
        "saved_preferences": preferences,
        "preferences_used": [],
        "clarification_questions": [],
        "clarification_answers": [],
        "clarification_rounds": 0,
        "questions_asked": [],
        "answers_given": [],
        "plan_approved": False,
        "plan_edit_rounds": 0,
        "plan_review": [],
        "postings": [],
        "raw_posting_count": 0,
        "dropped": {},
        "market_total_count": None,
        "tool_calls": [],
        "fetch_attempts": 0,
        # These only ever grow, so without Overwrite the second brief would also report the
        # first request's assumptions and problems.
        "run_notes": Overwrite(["intake: request received", *problems]),
        "errors": Overwrite(problems),
    }


def assess_clarity(state: AgentState, config: RunnableConfig, *, store: BaseStore) -> AgentState:
    """Ask the LLM whether the request is clear, and collect the details given.

    Preferences among them, such as "in USD", are saved for the user's later runs.
    """
    llm_notes: list[str] = []
    llm = get_llm(llm_notes).with_structured_output(ClarityCheck)
    check = llm.invoke(build_messages(state))
    request = merge_requests(state["request"], check.request)
    reasons = "; ".join(check.reasons)
    notes = [f"assess_clarity: {note}" for note in llm_notes]
    notes.append(f"assess_clarity: is_clear={check.is_clear} ({reasons})")
    stated = {
        "currency": check.request.currency,
        # Not request.country, which is usually inferred from the place to hire in.
        "country": check.default_country,
        "max_days_old": check.request.max_days_old,
    }
    saved, problems = try_preferences(save_preferences, store, get_user_id(config), stated)
    problems = [f"assess_clarity: {problem}" for problem in problems]
    notes += problems
    notes += [f"saved preference: {text}" for text in describe_preferences(saved)]
    # Recorded here because routing functions cannot change the state.
    if not check.is_clear and state["clarification_rounds"] >= MAX_CLARIFICATION_ROUNDS:
        details = request.model_dump_json(exclude_none=True)
        notes.append(
            f"assumption: still unclear after {MAX_CLARIFICATION_ROUNDS} rounds "
            f"({reasons}); continuing with {details}"
        )
    return {
        "request": request,
        # A default country stated just now should apply to this run too.
        "saved_preferences": state["saved_preferences"] | saved,
        "needs_clarification": not check.is_clear,
        "clarification_questions": check.questions,
        "run_notes": notes,
        "errors": problems,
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
        # Kept for the brief, because the next check replaces the questions and answers.
        "questions_asked": state["questions_asked"] + state["clarification_questions"],
        "answers_given": state["answers_given"] + answers,
        "run_notes": [f"clarify: round {rounds} answers: {answers}"],
    }


def plan_search(state: AgentState) -> AgentState:
    """Fill gaps in the request from the saved preferences, and let the LLM plan the search."""
    request, used = fill_request(state["request"], state["saved_preferences"])
    preferences_used = describe_preferences(used)
    llm_notes: list[str] = []
    llm = get_llm(llm_notes).with_structured_output(PlanDraft)
    plan, assumptions = build_plan(request, llm.invoke(plan_messages(request)))
    return {
        "request": request,
        "preferences_used": preferences_used,
        "search_plan": plan,
        "run_notes": [
            *(f"used saved preference: {text}" for text in preferences_used),
            *(f"plan_search: {note}" for note in llm_notes),
            f"plan_search: {plan.model_dump_json()}",
            *assumptions,
        ],
    }


def edit_plan(plan: SearchPlan, text: str) -> tuple[SearchPlan, str, list[str], list[str]]:
    """Let the LLM apply the user's changes, and check the result.

    Returns the plan to use, the outcome in words, the notes from the LLM, and any errors.
    """
    llm_notes: list[str] = []
    try:
        llm = get_llm(llm_notes).with_structured_output(PlanEdit)
        edit = llm.invoke(edit_messages(plan, text))
    # The old plan still works, so a failed edit must not end the run.
    except Exception as error:
        problem = f"the LLM call failed ({describe_error(error)})"
        return plan, f"not applied, because {problem}", llm_notes, [problem]
    if edit is None:
        problem = "the LLM gave no answer"
        return plan, f"not applied, because {problem}", llm_notes, [problem]
    edited, problems = apply_edit(plan, edit, text)
    if problems:
        return plan, f"not applied, because {'; '.join(problems)}", llm_notes, []
    changes = describe_changes(plan, edited)
    return edited, f"applied ({changes})" if changes else "changed nothing", llm_notes, []


def approve_plan(state: AgentState, config: RunnableConfig) -> AgentState:
    """Pause for the user to approve the search plan or describe changes to it.

    An edit leads back here, so the user sees the updated plan before it is used.
    """
    plan, review = state["search_plan"], state["plan_review"]
    if not config.get("configurable", {}).get("require_plan_approval", True):
        entry = "auto-approved: plan approval is switched off"
        return {
            "plan_approved": True,
            "plan_review": [*review, entry],
            "run_notes": [f"approve_plan: {entry}"],
        }
    # Says what became of the last edit, because a rejected one leaves the plan as it was.
    message = f"{review[-1]}. {APPROVAL_MESSAGE}" if review else APPROVAL_MESSAGE
    # Nothing above may have side effects: the whole node runs again on resume. For the same
    # reason there is one pause per visit, or an earlier edit would be sent to the LLM twice.
    reply = interrupt({"plan": plan.model_dump(), "message": message})

    # On one line, because the notes are printed as a list.
    text = " ".join(str(reply or "").split())
    if text.lower() in APPROVALS:
        entry = "plan approved by the user"
        return {
            "plan_approved": True,
            "plan_review": [*review, entry],
            "run_notes": [f"approve_plan: {entry}"],
        }

    rounds = state["plan_edit_rounds"] + 1
    edited, outcome, llm_notes, errors = edit_plan(plan, text)
    entries = [f"edit {rounds} {text!r}: {outcome}"]
    if rounds >= MAX_PLAN_EDIT_ROUNDS:
        entries.append(
            f"limit of {MAX_PLAN_EDIT_ROUNDS} edit rounds reached; "
            "continued with this plan without asking again"
        )
    return {
        "search_plan": edited,
        "request": move_request(state["request"], plan, edited),
        "plan_edit_rounds": rounds,
        "plan_review": [*review, *entries],
        "run_notes": [f"approve_plan: {note}" for note in [*llm_notes, *entries]],
        "errors": [f"approve_plan: {error}" for error in errors],
    }


def largest_search(
    tool_calls: list[dict[str, Any]], max_days_old: int
) -> dict[str, Any] | None:
    """Return the search with the most matches on Adzuna, or None if no count is known.

    Searches with this age limit, which is the final plan's, win over any others.
    """
    counted = [call for call in tool_calls if call["total_count"] is not None]
    # Otherwise the brief could give a count from the shorter period searched at first.
    final = [call for call in counted if call["args"].get("max_days_old") == max_days_old]
    # max() keeps the first of equals, so reversed makes it the latest, widest search.
    return max(reversed(final or counted), key=lambda call: call["total_count"], default=None)


def add_usable(
    state: AgentState, raw_jobs: list[Any]
) -> tuple[list[Posting], dict[str, str], str]:
    """Add the recent, relevant, unique results to the postings found so far.

    Also returns why each of the others was left out, by ID and from all attempts, and a
    summary of this attempt.
    """
    plan = state["search_plan"]
    parsed, malformed = parse_postings(raw_jobs)
    # The plan's limit, because the model may have passed a different one to the tool.
    recent = filter_recent(parsed, plan.max_days_old, utc_now())

    role = state["request"].role
    titles = plan.title_variants + ([role] if role else [])
    relevant = filter_relevant(recent, titles)
    # Postings from an earlier attempt are kept, because this list replaces the old one.
    postings = dedupe(state["postings"] + relevant)
    reasons = drop_reasons(raw_jobs, parsed, recent, relevant, plan.max_days_old)
    # A posting dropped earlier may be usable now, because broadening loosens the filters.
    kept = {posting.id for posting in postings}
    dropped = {
        key: reason for key, reason in (state["dropped"] | reasons).items() if key not in kept
    }
    summary = (
        f"{len(raw_jobs)} results, {malformed} malformed, "
        f"{len(parsed) - len(recent)} too old (over {plan.max_days_old} days), "
        f"{len(recent) - len(relevant)} irrelevant, {len(postings)} unique postings in total"
    )
    return postings, dropped, summary


def fetch_postings(state: AgentState) -> AgentState:
    """Run the plan's searches and add the usable postings to the state."""
    attempts, plan = state["fetch_attempts"] + 1, state["search_plan"]
    titles, new = titles_for_attempt(plan, state["tool_calls"], attempts)
    title_notes = []
    if attempts > 1:
        title_notes.append(
            f"attempt {attempts}: repeating {titles[0]!r} in the wider search; "
            f"new titles: {', '.join(new) or 'none'}"
        )
    # Counts the same postings as route_after_fetch, so both agree on what is enough.
    llm_notes: list[str] = []
    results = run_searches(
        get_llm(llm_notes),
        # Only here: the state keeps every title, because the relevance filter needs them.
        plan.model_copy(update={"title_variants": titles}),
        lambda raw_jobs: len(add_usable(state, raw_jobs)[0]),
    )
    postings, dropped, summary = add_usable(state, results.raw_jobs)

    tool_calls = state["tool_calls"] + [{"attempt": attempts} | call for call in results.calls]
    # The maximum, not the sum, because the same posting can match several searches.
    largest = largest_search(tool_calls, plan.max_days_old)

    run_api_calls = sum(call["used_api"] for call in tool_calls)
    notes = [
        *title_notes,
        *llm_notes,
        *results.notes,
        f"attempt {attempts}: {summary}",
        f"dropped so far: {', '.join(drop_counts(dropped)) or 'none'}",
        f"API calls: {results.api_calls} in attempt {attempts}, {run_api_calls} in this run "
        "(retries not counted)",
    ]
    return {
        "postings": postings,
        "raw_posting_count": state["raw_posting_count"] + len(results.raw_jobs),
        "dropped": dropped,
        "market_total_count": largest["total_count"] if largest else None,
        "tool_calls": tool_calls,
        "fetch_attempts": attempts,
        "run_notes": [f"fetch_postings: {note}" for note in notes],
        "errors": [f"fetch_postings: {error}" for error in results.errors],
    }


def broaden(state: AgentState) -> AgentState:
    """Widen the search plan: more titles, a larger area and older postings."""
    plan = state["search_plan"]
    count = len(state["postings"])
    notes, errors, llm_notes = [], [], []
    try:
        llm = get_llm(llm_notes).with_structured_output(BroadenDraft)
        draft = llm.invoke(broaden_messages(plan, count))
    # The postings found so far are still useful, so widen without the LLM instead of
    # ending the run.
    except Exception as error:
        draft = None
        errors.append(f"broaden: the LLM call failed ({describe_error(error)})")
        notes.append(f"{errors[0]}; searching the whole country")
    wider = widen_plan(plan, draft)
    # What went wrong with the models comes before what was done about it.
    notes = [f"broaden: {note}" for note in llm_notes] + notes
    notes.append(
        f"broaden: only {count} of {plan.target_count} postings, "
        f"widened to {wider.model_dump_json()}"
    )
    # Asking again would stop the run halfway, so the user is told instead.
    notes.append("broaden: the wider plan was not sent for approval")
    return {"search_plan": wider, "run_notes": notes, "errors": errors}


def analyse(state: AgentState) -> AgentState:
    """Prepare the skill extraction. send_batches then starts one task per batch."""
    count = len(state["postings"])
    return {
        # batch_results only ever grows, so without this a second request on the same
        # thread would also count the first one's skills.
        "batch_results": Overwrite([]),
        "run_notes": [f"analyse: {count} postings in {math.ceil(count / BATCH_SIZE)} batches"],
    }


def send_batches(state: AgentState) -> list[Send] | Literal["merge_skills"]:
    """Start one parallel analyse_batch task per batch of postings."""
    postings = state["postings"]
    batches = [postings[i : i + BATCH_SIZE] for i in range(0, len(postings), BATCH_SIZE)]
    sends = [
        Send("analyse_batch", SkillBatch(batch_number=number, batch_postings=batch))
        for number, batch in enumerate(batches, start=1)
    ]
    # With nothing to send, the run would end here without a brief.
    return sends or "merge_skills"


def analyse_batch(batch: SkillBatch) -> AgentState:
    """Extract the skills of one batch, or skip it if every attempt fails."""
    number, postings = batch["batch_number"], batch["batch_postings"]
    result = extract_batch(*get_models(), postings)
    items = None if result.items is None else [item.model_dump() for item in result.items]
    update: AgentState = {"batch_results": [{"batch_number": number, "items": items}]}
    if result.notes:
        outcome = f"skipped {len(postings)} postings" if items is None else "then succeeded"
        note = f"analyse_batch: batch {number}: {', '.join(result.notes)}; {outcome}"
        update["run_notes"] = [note]
        if items is None:
            update["errors"] = [note]
    return update


def merge_skills(state: AgentState) -> AgentState:
    """Combine the batches and count the skills in Python."""
    results = state["batch_results"]
    failed = [result["batch_number"] for result in results if result["items"] is None]
    items = [item for result in results for item in result["items"] or []]
    analysis = {
        "posting_count": len(state["postings"]),
        # What the shares are based on: postings in a skipped batch were never read.
        "analysed_count": len(items),
        "failed_batches": failed,
        "top_skills": top_skills([item["skills"] for item in items]),
        "skill_share_caveat": SHARE_CAVEAT,
    }
    note = (
        f"merge_skills: {len(items)} of {len(state['postings'])} postings analysed, "
        f"{len(failed)} of {len(results)} batches skipped"
    )
    return {"analysis": analysis, "run_notes": [note]}


def compute_stats(state: AgentState) -> AgentState:
    """Compute the brief's numbers from the postings and Adzuna's match counts."""
    postings = state["postings"]
    # Not request.currency: that is what the user wants to read, not what Adzuna sends.
    # None for a country Adzuna does not cover, which must not end the run.
    currency = COUNTRY_CURRENCY.get(state["search_plan"].country)
    salary = salary_summary(postings, currency)
    share = salary["disclosure_share"]
    share_consistent = share_is_consistent(share, len(postings))
    largest = largest_search(state["tool_calls"], state["search_plan"].max_days_old)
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
            "confidence_reason": pay_confidence_reason(salary),
            "disclosure_confidence": confidence(len(postings), share_consistent),
            "disclosure_confidence_reason": share_confidence_reason(share, len(postings)),
        },
        "recency": recency(postings, utc_now()),
        "top_employers": top_employers(postings),
    }
    note = (
        f"compute_stats: {len(postings)} postings, {salary['n_with_salary']} usable salaries, "
        f"{state['market_total_count']} matches on Adzuna"
    )
    return {"stats": stats, "run_notes": [note]}


def write_brief(state: AgentState, config: RunnableConfig) -> AgentState:
    """Let the LLM word the brief, put Python's numbers in, and save it."""
    llm_notes: list[str] = []
    problems: list[str] = []
    draft = None
    try:
        llm = get_llm(llm_notes).with_structured_output(MarketBrief)
        draft = llm.invoke(brief_messages(state))
        if draft is None:
            problems.append("the LLM gave no answer; standard text used")
    # The numbers are ready, so a brief in standard wording is better than none.
    except Exception as error:
        problems.append(f"the LLM call failed ({describe_error(error)}); standard text used")
    brief, problems = build_brief(state, draft, problems)

    folder = None
    try:
        sample_name = config.get("configurable", {}).get("sample_name")
        folder = save_brief(brief, state["request"], sample_name)
    # The brief is still in the state, so the caller can show it.
    except OSError as error:
        problems.append(f"the brief could not be saved ({describe_error(error)})")
        brief.run_notes.problems.append(problems[-1])
    notes = llm_notes + problems + ([f"saved to {folder}"] if folder else [])
    return {
        "brief": brief.model_dump(),
        "brief_path": str(folder) if folder else None,
        "run_notes": [f"write_brief: {note}" for note in notes],
        "errors": [f"write_brief: {problem}" for problem in problems],
    }


def route_after_clarity(state: AgentState) -> Literal["clarify", "plan_search"]:
    """Ask the user when the request is unclear and a round is left."""
    rounds_left = state["clarification_rounds"] < MAX_CLARIFICATION_ROUNDS
    if state["needs_clarification"] and rounds_left:
        return "clarify"
    return "plan_search"


def route_after_approval(state: AgentState) -> Literal["approve_plan", "fetch_postings"]:
    """Show an edited plan again, unless every edit round is used up."""
    if state["plan_approved"] or state["plan_edit_rounds"] >= MAX_PLAN_EDIT_ROUNDS:
        return "fetch_postings"
    return "approve_plan"


def route_after_fetch(state: AgentState) -> Literal["broaden", "analyse"]:
    """Broaden when there are too few postings and an attempt is left."""
    too_few = len(state["postings"]) < state["search_plan"].target_count
    if too_few and state["fetch_attempts"] < MAX_FETCH_ATTEMPTS:
        return "broaden"
    return "analyse"


def build_graph(store: BaseStore | None = None) -> CompiledStateGraph:
    """Connect the nodes and compile with in-memory checkpoints.

    The store keeps the users' preferences between runs. Without one, they are kept in memory
    and lost when the process ends, so the command line and the API pass the one in src/store.py.

    In a run's "configurable", set user_id to read and save preferences, require_plan_approval
    to False to skip the plan approval, and sample_name to save the brief in samples/ instead
    of output/.
    """
    graph = StateGraph(AgentState)
    for node in (
        intake,
        assess_clarity,
        clarify,
        plan_search,
        approve_plan,
        fetch_postings,
        broaden,
        analyse,
        analyse_batch,
        merge_skills,
        compute_stats,
        write_brief,
    ):
        graph.add_node(node.__name__, node)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "assess_clarity")
    graph.add_conditional_edges("assess_clarity", route_after_clarity)
    # Check again, because the answers may still be too vague.
    graph.add_edge("clarify", "assess_clarity")
    graph.add_edge("plan_search", "approve_plan")
    graph.add_conditional_edges("approve_plan", route_after_approval)
    graph.add_conditional_edges("fetch_postings", route_after_fetch)
    graph.add_edge("broaden", "fetch_postings")
    # The targets are listed because LangGraph cannot read them from a Send.
    graph.add_conditional_edges("analyse", send_batches, ["analyse_batch", "merge_skills"])
    # Runs once, after all the batches have finished.
    graph.add_edge("analyse_batch", "merge_skills")
    graph.add_edge("merge_skills", "compute_stats")
    graph.add_edge("compute_stats", "write_brief")
    graph.add_edge("write_brief", END)

    # LangGraph plans to stop restoring custom types that are not registered here.
    # Any new model stored in the state must be added to this list.
    serializer = JsonPlusSerializer(
        allowed_msgpack_modules=[HiringRequest, SearchPlan, Posting]
    )
    compiled = graph.compile(
        checkpointer=MemorySaver(serde=serializer),
        store=InMemoryStore() if store is None else store,
    )
    # Set here, so that no caller can forget the limit.
    return compiled.with_config(max_concurrency=MAX_CONCURRENCY)


def print_mermaid() -> None:
    """Print the graph as a Mermaid diagram."""
    print(build_graph().get_graph().draw_mermaid())


if __name__ == "__main__":
    print_mermaid()
