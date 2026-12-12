"""Prompts, output models and rules for creating and widening the search plan."""

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field, field_validator

from src.state import HiringRequest, SearchPlan, normalise_country

# Used only when neither the user nor the LLM could name a country.
DEFAULT_COUNTRY = "in"
BROADER_MAX_DAYS_OLD = 60

PLAN_PROMPT = """\
You plan a job posting search for a hiring request.

- title_variants: 2 to 4 job titles that employers use for this same role. Put the most
  common one first. Use short titles, because every word must match. Leave out seniority
  unless the request states it. Do not include different roles.
- where: the city, state or region to search, in plain words, e.g. "Bangalore" or "Texas".
  Null if the request covers the whole country, is remote, or names no place.
- country: the two-letter ISO code. Null if you are not sure.

Example
Request: {"role": "Data Analyst", "location": "Bangalore", "country": "in"}
title_variants: ["data analyst", "business intelligence analyst", "reporting analyst"]
where: "Bangalore"
country: "in"
"""

BROADEN_PROMPT = """\
A job posting search found too few postings. Widen it.

- extra_titles: 1 to 4 more job titles for the same or a very similar role. Do not repeat
  the current ones, and do not include unrelated roles.
- where: the next larger area around the current one, e.g. the state for a city, or null
  for the whole country. Never name a different country.

Example
Current plan: {"title_variants": ["data analyst"], "country": "in", "where": "Bangalore"}
extra_titles: ["analytics associate", "insights analyst"]
where: "Karnataka"
"""


class PlanDraft(BaseModel):
    """The parts of the search plan that the LLM decides."""

    title_variants: list[str] = Field(
        min_length=2, max_length=4, description="Titles employers use for this role"
    )
    where: str | None = Field(default=None, description="City, state or region, or null")
    country: str | None = Field(default=None, description="Two-letter ISO code, or null")

    @field_validator("country")
    @classmethod
    def check_country(cls, value: str | None) -> str | None:
        """Accept only a two-letter code, as in HiringRequest."""
        return normalise_country(value)


class BroadenDraft(BaseModel):
    """The LLM's suggestions for a wider search."""

    extra_titles: list[str] = Field(
        min_length=1, max_length=4, description="More titles for the same role"
    )
    where: str | None = Field(default=None, description="A larger area, or null")


def plan_messages(request: HiringRequest) -> list[BaseMessage]:
    """Build the planning prompt."""
    details = request.model_dump_json(exclude_none=True)
    return [SystemMessage(PLAN_PROMPT), HumanMessage(f"Request: {details}")]


def broaden_messages(plan: SearchPlan, posting_count: int) -> list[BaseMessage]:
    """Build the broadening prompt."""
    details = plan.model_dump_json(include={"title_variants", "country", "where"})
    text = f"Current plan: {details}\nPostings found: {posting_count}"
    return [SystemMessage(BROADEN_PROMPT), HumanMessage(text)]


def build_plan(request: HiringRequest, draft: PlanDraft) -> tuple[SearchPlan, list[str]]:
    """Turn the LLM's draft into a plan, and list any assumptions made."""
    assumptions = []
    # What the user said about the country wins over the LLM's guess.
    country = request.country or draft.country
    if country is None:
        country = DEFAULT_COUNTRY
        assumptions.append(f"assumption: country unknown; searching {DEFAULT_COUNTRY!r}")
    # The age limit and target keep their defaults, so the LLM cannot change them.
    plan = SearchPlan(
        title_variants=draft.title_variants, country=country, where=draft.where or None
    )
    return plan, assumptions


def add_titles(known: list[str], extra: list[str]) -> list[str]:
    """Add new titles to the known ones, skipping repeats."""
    titles = list(known)
    seen = {title.strip().lower() for title in known}
    for title in extra:
        key = title.strip().lower()
        if key and key not in seen:
            seen.add(key)
            titles.append(title.strip())
    return titles


def widen_where(current: str | None, suggested: str | None) -> str | None:
    """Return the larger area to search; None is the whole country."""
    # Already as wide as it gets, so a suggestion here could only narrow the search.
    if current is None or not suggested:
        return None
    # The LLM repeated the same place, which would widen nothing.
    if suggested.strip().lower() == current.strip().lower():
        return None
    return suggested.strip()


def widen_plan(plan: SearchPlan, draft: BroadenDraft | None) -> SearchPlan:
    """Return a wider plan. Without a draft, search the whole country."""
    return plan.model_copy(
        update={
            "title_variants": add_titles(
                plan.title_variants, draft.extra_titles if draft else []
            ),
            "where": widen_where(plan.where, draft.where) if draft else None,
            "max_days_old": BROADER_MAX_DAYS_OLD,
        }
    )
