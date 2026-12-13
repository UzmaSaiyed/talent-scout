"""Let the LLM run the searches, then turn the results into clean postings."""

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolCall, ToolMessage
from langchain_core.runnables import Runnable
from pydantic import ValidationError

from src.llm import describe_error, shorten
from src.state import Posting, SearchPlan
from src.tools import failed_search, search_jobs

# Limits per fetch attempt, to protect the Adzuna quota. Saved responses (cache and fixtures)
# are free. Retries inside one call are not counted; src/tools.py limits them separately.
MAX_API_CALLS = 2
# Unusable replies from the model, after which the attempt ends instead of looping forever.
MAX_MISTAKES = 3

FETCH_PROMPT = """\
You collect job postings with the search_jobs tool. Follow the search plan:

- Search the title_variants in the plan's order, starting with the first. Copy each title
  exactly, and search it once, one title per call.
- Use the plan's where, country and max_days_old. If the plan's where is null, pass "".
- You may request several titles in one reply. They run in order, and the rest are skipped
  once there are enough postings or the API limit is reached.
- If a call returns an error about its arguments, correct them. After any other error,
  go on to the next title.
- Do not stop by yourself. Many results are old or irrelevant, so they do not all count.
"""

# Why a posting was left out. The age limit has no constant, because it differs between plans.
MALFORMED = "malformed"
IRRELEVANT = "irrelevant title"
DUPLICATE = "duplicate"

# Words that say nothing about the kind of job. Without this list, "Senior Data Analyst"
# would match "Senior Nurse".
IGNORED_WORDS = frozenset(
    "a an and at for in of on or the to with "
    "senior sr junior jr lead principal staff entry mid level intern trainee".split()
)


@dataclass
class SearchResults:
    """What one round of searching produced."""

    raw_jobs: list[Any] = field(default_factory=list)
    # One entry per executed tool call, in the form stored in AgentState.tool_calls.
    calls: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    # How many of the plan's titles have been searched, successfully or not.
    titles_tried: int = 0
    mistakes: int = 0

    @property
    def api_calls(self) -> int:
        """Count the searches that reached Adzuna, including failed ones."""
        return sum(call["used_api"] for call in self.calls)

    def add_error(self, message: str) -> None:
        """Record a problem in both the notes and the errors."""
        self.notes.append(message)
        self.errors.append(message)


def execute_call(call: ToolCall, results: SearchResults) -> ToolMessage:
    """Run one tool call, record what happened, and return the reply for the model."""
    if call["name"] == search_jobs.name:
        message = search_jobs.invoke(call)
    else:
        text = f"Error: there is no tool named {call['name']!r}"
        message = ToolMessage(text, tool_call_id=call["id"])
    # No artifact means that no search ran: an unknown tool or invalid arguments. The title
    # does not count as tried then, so the model can correct the call.
    if message.artifact is None:
        results.mistakes += 1
    else:
        results.titles_tried += 1
    found = message.artifact or failed_search(used_api=False)
    results.calls.append(
        {
            "name": call["name"],
            "args": call["args"],
            "source": found["source"],
            "used_api": found["used_api"],
            "result_count": len(found["results"]),
            "total_count": found["total"],
        }
    )
    line = f"{call['name']}({call['args']}) -> "
    if found["source"] is None:
        # Shortened only here: the model needs the whole message to correct its call.
        results.add_error(line + shorten(message.content))
    else:
        saved = found["source"] == "fixture"
        detail = "fixture, age limit not applied" if saved else found["source"]
        results.notes.append(f"{line}{message.content} ({detail})")
        results.raw_jobs.extend(found["results"])
    return message


def handle_call(call: ToolCall, results: SearchResults, plan: SearchPlan) -> ToolMessage:
    """Run a tool call, unless it searches for anything but the plan's next title."""
    expected = plan.title_variants[results.titles_tried]
    title = str(call["args"].get("what", ""))
    if call["name"] != search_jobs.name or clean(title) == clean(expected):
        return execute_call(call, results)
    results.mistakes += 1
    results.notes.append(f"search for {title!r} not run, because {expected!r} is next")
    text = f"Error: not run. Search the titles in order; the next one is {expected!r}"
    return ToolMessage(text, tool_call_id=call["id"])


def stop_reason(results: SearchResults, plan: SearchPlan, posting_count: int) -> str | None:
    """Return why no further search may run, or None if one may."""
    if posting_count >= plan.target_count:
        return f"{posting_count} postings reach the target of {plan.target_count}"
    if results.api_calls >= MAX_API_CALLS:
        return f"limit of {MAX_API_CALLS} API calls reached"
    if results.titles_tried >= len(plan.title_variants):
        return "every title was searched"
    if results.mistakes >= MAX_MISTAKES:
        return f"the model made {MAX_MISTAKES} unusable replies or calls"
    return None


def ask_to_continue(results: SearchResults, plan: SearchPlan, posting_count: int) -> HumanMessage:
    """Tell a model that stopped too early which title to search next."""
    results.mistakes += 1
    title = plan.title_variants[results.titles_tried]
    progress = f"only {posting_count} of {plan.target_count} postings are usable"
    results.notes.append(f"the model stopped early, but {progress}; asked for {title!r}")
    return HumanMessage(f"Do not stop yet: {progress}. Search the next title: {title!r}")


def run_searches(
    llm: Runnable, plan: SearchPlan, count_postings: Callable[[list[Any]], int]
) -> SearchResults:
    """Let the model search the plan's titles in order until a limit is reached.

    count_postings returns how many usable postings there are, given the raw results so far.
    """
    results = SearchResults()
    llm_with_tools = llm.bind_tools([search_jobs])
    messages = [
        SystemMessage(FETCH_PROMPT),
        HumanMessage(f"Search plan: {plan.model_dump_json()}"),
    ]
    reason = stop_reason(results, plan, count_postings([]))
    while reason is None:
        try:
            reply = llm_with_tools.invoke(messages)
        # Postings from earlier calls are still useful, so keep them.
        except Exception as error:
            results.add_error(f"the LLM call failed ({describe_error(error)})")
            return results
        if not reply.tool_calls:
            # The model sees only the raw result counts, so it cannot judge what is enough.
            # Its reply is left out, because it may be empty, which some APIs reject.
            posting_count = count_postings(results.raw_jobs)
            messages.append(ask_to_continue(results, plan, posting_count))
            reason = stop_reason(results, plan, posting_count)
            continue
        # LangChain adds a cost to the usage of a cached reply. Without this, the next prompt
        # would differ from the one of the first run and miss the LLM cache.
        messages.append(reply.model_copy(update={"usage_metadata": None}))
        for position, call in enumerate(reply.tool_calls):
            message = handle_call(call, results, plan)
            # The model never sees the artifact, but it is part of the LLM cache's key, and
            # it says whether the postings came from the API or the cache.
            messages.append(message.model_copy(update={"artifact": None}))
            # Checked after every call, because one reply can ask for several searches.
            reason = stop_reason(results, plan, count_postings(results.raw_jobs))
            if reason:
                skipped = len(reply.tool_calls) - position - 1
                if skipped:
                    results.notes.append(f"{skipped} requested calls skipped")
                break
    results.notes.append(f"searching stopped: {reason}")
    if not results.calls:
        results.add_error("the model made no usable search calls")
    return results


def parse_posting(raw: dict[str, Any]) -> Posting:
    """Convert one Adzuna result; raises ValidationError if a required field is missing."""
    return Posting.model_validate(
        raw
        | {
            "company": (raw.get("company") or {}).get("display_name"),
            "location": (raw.get("location") or {}).get("display_name"),
        }
    )


def parse_postings(raw_jobs: list[Any]) -> tuple[list[Posting], int]:
    """Convert the results, and count the malformed ones that were skipped."""
    postings = []
    for raw in raw_jobs:
        try:
            postings.append(parse_posting(raw))
        # AttributeError and TypeError cover results that are not shaped like objects.
        except (ValidationError, AttributeError, TypeError):
            continue
    return postings, len(raw_jobs) - len(postings)


def filter_recent(postings: list[Posting], max_days_old: int, now: datetime) -> list[Posting]:
    """Keep postings created at most max_days_old days ago."""
    # Adzuna gets the same limit, but saved responses can be old or recorded without it.
    oldest_allowed = now - timedelta(days=max_days_old)
    return [posting for posting in postings if posting.created >= oldest_allowed]


def clean(text: str | None) -> str:
    """Ignore case and spacing when comparing text."""
    return " ".join((text or "").lower().split())


def dedupe(postings: list[Posting]) -> list[Posting]:
    """Keep the first posting per ID, then per title, company and location."""
    by_id: dict[str, Posting] = {}
    for posting in postings:
        by_id.setdefault(posting.id, posting)

    unique, seen = [], set()
    for posting in by_id.values():
        key = (clean(posting.title), clean(posting.company), clean(posting.location))
        # With no company named, matching postings may be from different employers.
        if key[1]:
            if key in seen:
                continue
            seen.add(key)
        unique.append(posting)
    return unique


def raw_id(raw: Any) -> str:
    """Return the ID of a raw result, or its whole content if it has none."""
    found = raw.get("id") if isinstance(raw, dict) else None
    # The content still tells whether two searches returned the same malformed result.
    return repr(raw) if found is None else str(found)


def drop_reasons(
    raw_jobs: list[Any],
    parsed: list[Posting],
    recent: list[Posting],
    relevant: list[Posting],
    max_days_old: int,
) -> dict[str, str]:
    """Return by ID why each result would be left out, given what passed each filter.

    Results that are kept are included, as duplicates, so the caller must remove them.
    """
    # Each stage replaces the reason of the one before, because the result got past that one.
    return (
        {raw_id(raw): MALFORMED for raw in raw_jobs}
        | {posting.id: f"older than {max_days_old} days" for posting in parsed}
        | {posting.id: IRRELEVANT for posting in recent}
        | {posting.id: DUPLICATE for posting in relevant}
    )


def drop_counts(dropped: dict[str, str]) -> list[str]:
    """Count the dropped postings by reason, most common first, e.g. "2 irrelevant titles"."""
    # By name among equal counts, so that the order does not depend on the search results.
    counts = sorted(Counter(dropped.values()).items(), key=lambda item: (-item[1], item[0]))
    return [
        f"{count} {reason}{'s' if count > 1 and reason in (IRRELEVANT, DUPLICATE) else ''}"
        for reason, count in counts
    ]


def searched_titles(tool_calls: list[dict[str, Any]]) -> list[str]:
    """Return the titles whose search succeeded, each once, in the order searched."""
    # A failed search, which has no source, found nothing out, so its title still counts as new.
    titles = [clean(call["args"].get("what")) for call in tool_calls if call["source"]]
    return list(dict.fromkeys(titles))


def titles_for_attempt(
    plan: SearchPlan, tool_calls: list[dict[str, Any]], attempt: int
) -> tuple[list[str], list[str]]:
    """Return the titles to search in this attempt, and which of them are new.

    The first attempt searches the whole plan. A broadened one searches two: the first title,
    because the area and period are new, and the first title that was not searched before.
    """
    titles, done = plan.title_variants, searched_titles(tool_calls)
    if attempt == 1:
        return titles, titles
    new = [title for title in titles[1:] if clean(title) not in done][:1]
    # With no title left, the next one is at least searched in the new area.
    return [titles[0], *(new or titles[1:2])], new


def keywords(text: str) -> set[str]:
    """Return the words in a title that describe the job."""
    # "+" and "#" are kept so that C++ and C# stay distinct from C.
    words = set(re.findall(r"[\w+#]+", text.lower())) - IGNORED_WORDS
    # Crude singular form, so "Nurses" matches "Nurse".
    return {
        word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word
        for word in words
    }


def filter_relevant(postings: list[Posting], titles: list[str]) -> list[Posting]:
    """Keep postings whose title shares a keyword with any of the searched titles."""
    wanted = set().union(*(keywords(title) for title in titles))
    # With nothing to compare against, the filter would drop everything.
    if not wanted:
        return postings
    return [posting for posting in postings if wanted & keywords(posting.title)]
