"""Let the LLM run the searches, then turn the results into clean postings."""

import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolCall, ToolMessage
from langchain_core.runnables import Runnable
from pydantic import ValidationError

from src.state import Posting, SearchPlan
from src.tools import search_jobs

# Hard limit on searches per fetch, to protect the Adzuna quota. It counts the calls
# the model makes; retries inside one call are limited separately in src/tools.py.
MAX_SEARCH_CALLS = 4

FETCH_PROMPT = f"""\
You collect job postings with the search_jobs tool. Follow the search plan:

- Search one title variant per call, with the plan's where, country and max_days_old.
  If the plan's where is null, pass "".
- You have at most {MAX_SEARCH_CALLS} calls in total, so start with the most useful titles.
- If a title has many more matches than one page shows, you may ask for its next page.
- If a call returns an error, do not repeat the same call.
- Stop calling the tool once you have about target_count postings or nothing useful is left.
"""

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
    line = f"{call['name']}({call['args']}) -> {message.content}"
    # Only a successful search has an artifact.
    found = message.artifact or {"source": None, "results": [], "total": None}
    results.calls.append(
        {
            "name": call["name"],
            "args": call["args"],
            "source": found["source"],
            "result_count": len(found["results"]),
            "total_count": found["total"],
        }
    )
    if message.artifact is None:
        results.add_error(line)
    else:
        results.notes.append(line)
        results.raw_jobs.extend(found["results"])
    return message


def run_searches(llm: Runnable, plan: SearchPlan) -> SearchResults:
    """Let the model search until it stops or reaches the call limit."""
    results = SearchResults()
    llm_with_tools = llm.bind_tools([search_jobs])
    messages = [
        SystemMessage(FETCH_PROMPT),
        HumanMessage(f"Search plan: {plan.model_dump_json()}"),
    ]
    calls_made = 0
    while calls_made < MAX_SEARCH_CALLS:
        try:
            reply = llm_with_tools.invoke(messages)
        # Postings from earlier calls are still useful, so keep them. Only the error
        # type is recorded, because the message could contain request details.
        except Exception as error:
            results.add_error(f"the LLM call failed ({type(error).__name__})")
            break
        if not reply.tool_calls:
            break
        allowed = reply.tool_calls[: MAX_SEARCH_CALLS - calls_made]
        skipped = len(reply.tool_calls) - len(allowed)
        if skipped:
            results.notes.append(f"call limit reached, {skipped} calls skipped")
        messages.append(reply)
        messages.extend(execute_call(call, results) for call in allowed)
        # Bad calls count too; otherwise a model repeating one would loop forever.
        calls_made += len(allowed)
    if calls_made == 0 and not results.errors:
        results.add_error("the model made no search calls")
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
