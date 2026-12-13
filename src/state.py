"""Typed state shared by every node in the graph."""

from datetime import datetime
from operator import add
from typing import Annotated, Any, TypedDict

from pydantic import BaseModel, ConfigDict, field_validator


def normalise_country(value: str | None) -> str | None:
    """Return a lowercase two-letter code, because it goes into the Adzuna URL."""
    if value is None:
        return None
    code = value.strip().lower()
    # "uk" is common, but the ISO code (and Adzuna's) is "gb".
    code = "gb" if code == "uk" else code
    if len(code) != 2 or not (code.isascii() and code.isalpha()):
        raise ValueError(f"country must be a two-letter ISO code, got {value!r}")
    return code


class HiringRequest(BaseModel):
    """What the user wants to hire for. None always means "not stated"."""

    # Job title as the user put it, e.g. "data analyst".
    role: str | None = None
    # City or region to hire in, e.g. "Bangalore".
    location: str | None = None
    # Two-letter ISO country code inferred from the location, e.g. "us" or "in".
    country: str | None = None
    # Experience level, e.g. "junior" or "senior".
    seniority: str | None = None
    # True for remote, False for on-site.
    remote: bool | None = None
    # ISO code for salaries in the brief, e.g. "INR".
    currency: str | None = None
    # Ignore postings older than this many days, e.g. 60.
    max_days_old: int | None = None

    @field_validator("country")
    @classmethod
    def check_country(cls, value: str | None) -> str | None:
        """Accept only a two-letter code."""
        return normalise_country(value)


class SearchPlan(BaseModel):
    """How to search Adzuna for the request."""

    # Titles to search for, because employers name the same role differently.
    title_variants: list[str]
    # Adzuna country code, which is part of the API URL, e.g. "in".
    country: str
    # Place within the country; None searches the whole country.
    where: str | None = None
    # Ignore postings older than this, so the brief reflects the current market.
    max_days_old: int = 30
    # Postings wanted for a useful analysis; fewer than this triggers a broader search.
    target_count: int = 40


class Posting(BaseModel):
    """One Adzuna job posting, reduced to the fields we use."""

    # Adzuna returns some IDs as numbers and others as strings.
    model_config = ConfigDict(coerce_numbers_to_str=True)

    # Adzuna's ID, used to remove duplicates across searches.
    id: str
    # Job title as advertised.
    title: str
    # Employer's display name; None if the posting does not give one.
    company: str | None = None
    # Display name of the place, e.g. "Bangalore, Karnataka".
    location: str | None = None
    # When the posting was created.
    created: datetime
    # Bottom of the salary range. Often missing: keep None, since 0 would skew the medians.
    salary_min: float | None = None
    # Top of the salary range; None when missing, as above.
    salary_max: float | None = None
    # True if Adzuna estimated the salary, so estimates can be kept apart from real ones.
    salary_is_predicted: bool = False
    # Description text, which Adzuna cuts short; skills are extracted from it.
    description: str
    # Link to the posting, so claims in the brief can be traced to a source.
    redirect_url: str


class SkillBatch(TypedDict):
    """Input of one analyse_batch task. Not part of the state."""

    # Counted from 1, to name the batch in the notes.
    batch_number: int
    batch_postings: list[Posting]


# total=False because a run starts with only raw_request and nodes fill in the rest.
class AgentState(TypedDict, total=False):
    """State passed between nodes. A node returns only the fields it changes."""

    # The user's own words. Runs start from this, and it is never changed.
    raw_request: str
    # Details taken from raw_request and the user's answers.
    request: HiringRequest
    # The user's preferences from earlier runs, by field name, plus any stated in this one.
    # Plain values, so checkpoints can store them.
    saved_preferences: dict[str, Any]
    # Those that filled a gap in the request, e.g. "currency=USD", for the brief.
    preferences_used: list[str]
    # True if the request is too vague to search; decides the first branch.
    needs_clarification: bool
    # Questions to ask the user when clarification is needed.
    clarification_questions: list[str]
    # The user's answers, in the same order as the questions.
    clarification_answers: list[str]
    # Number of question rounds completed; stops us from questioning the user forever.
    clarification_rounds: int
    # Every question and answer of this request, from all rounds, for the brief.
    questions_asked: list[str]
    answers_given: list[str]
    # Current search settings; broadening replaces them.
    search_plan: SearchPlan
    # True once the user approved the plan, or if approval is switched off.
    plan_approved: bool
    # Replies to the plan that were not an approval; stops the approval loop.
    plan_edit_rounds: int
    # The user's decision and each edit with its outcome, for the brief.
    plan_review: list[str]
    # Postings found so far. Each fetch replaces the list, so it must return all of them.
    postings: list[Posting]
    # Search results received in all fetches, before any were removed.
    raw_posting_count: int
    # Why each posting that is not in postings was left out, by ID. By ID, because the same
    # posting often comes back in several searches and must be counted once.
    dropped: dict[str, str]
    # Demand volume: the most matches Adzuna reported for any one search with the current age
    # limit (or any other, if none has it), which is usually far more than we fetch. None if
    # no search reported a count.
    market_total_count: int | None
    # Every tool call made: attempt, name, args, source ("cache", "fixture", "API", or
    # None if it failed), used_api (True if it reached Adzuna, even if it failed),
    # result_count (postings received) and total_count (all matches on Adzuna, None if
    # unknown). Plain dicts, so checkpoints can store them.
    tool_calls: list[dict[str, Any]]
    # Number of fetches completed; stops the broaden loop from running forever.
    fetch_attempts: int
    # One entry per batch: batch_number and items (posting_id, skills and seniority per
    # posting), with items None if the batch was skipped. Appended, because batches run in
    # parallel. Plain dicts, so checkpoints can store them.
    batch_results: Annotated[list[dict[str, Any]], add]
    # posting_count, analysed_count, failed_batches and top_skills, counted in Python, and
    # skill_share_caveat, which must be shown with the shares.
    analysis: dict[str, Any]
    # Demand, salary, recency and employer numbers, computed in Python, never by the LLM.
    stats: dict[str, Any]
    # The finished MarketBrief. A plain dict, so checkpoints can store it.
    brief: dict[str, Any]
    # Folder with brief.json and brief.md; None if they could not be saved.
    brief_path: str | None
    # What each node did, for tracing a run. `add` appends instead of overwriting.
    run_notes: Annotated[list[str], add]
    # Problems that did not stop the run. Appended, so no error is lost.
    errors: Annotated[list[str], add]
