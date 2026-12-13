"""Prompts, output models and rules for creating and widening the search plan."""

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field, field_validator

from src.fetch import clean
from src.state import HiringRequest, SearchPlan, normalise_country
from src.tools import SUPPORTED_COUNTRIES

# Used only when neither the user nor the LLM could name a country.
DEFAULT_COUNTRY = "in"
BROADER_MAX_DAYS_OLD = 60
# Smallest and largest value a user's edit may set.
TITLE_COUNT_LIMITS = (1, 5)
MAX_DAYS_OLD_LIMITS = (1, 90)
TARGET_COUNT_LIMITS = (10, 200)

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

EDIT_PROMPT = """\
You update a job posting search plan. The user was shown the plan and described changes.
Return the whole updated plan.

- Change only what the user asks for, and copy every other value exactly.
- If the user gives a number, use it as it is, even if it seems too high or too low.
- title_variants: titles are searched in order, and often only the first two are reached.
  So put a title the user adds right after the first one, unless the user gives an order.
- where: the city, state or region to search. Null for the whole country.
- country: keep the current code, unless the user asks for another country or for a place
  in another country. In that case also replace or clear where.
- country_quote: the user's exact words that ask for the other country or place. Null if
  the country stays the same.
- If the text asks for no change to the plan, return the plan as it is.

Example
Current plan: {"title_variants": ["data analyst", "reporting analyst"], "country": "in",
"where": "Bangalore", "max_days_old": 30, "target_count": 40}
Changes: add BI analyst, use 60 days
title_variants: ["data analyst", "bi analyst", "reporting analyst"]
where: "Bangalore"
country: "in"
country_quote: null
max_days_old: 60
target_count: 40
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


class PlanEdit(BaseModel):
    """The whole plan after the user's changes, as the LLM understood them.

    Without limits here: apply_edit checks them, so the user can be told what was wrong.
    """

    title_variants: list[str] = Field(description="All job titles, in search order")
    where: str | None = Field(default=None, description="City, state or region, or null")
    country: str | None = Field(default=None, description="Two-letter ISO code")
    country_quote: str | None = Field(
        default=None, description="The user's exact words asking for another country, or null"
    )
    max_days_old: int = Field(description="Ignore postings older than this many days")
    target_count: int = Field(description="Number of postings wanted")


def plan_messages(request: HiringRequest) -> list[BaseMessage]:
    """Build the planning prompt."""
    details = request.model_dump_json(exclude_none=True)
    return [SystemMessage(PLAN_PROMPT), HumanMessage(f"Request: {details}")]


def broaden_messages(plan: SearchPlan, posting_count: int) -> list[BaseMessage]:
    """Build the broadening prompt."""
    details = plan.model_dump_json(include={"title_variants", "country", "where"})
    text = f"Current plan: {details}\nPostings found: {posting_count}"
    return [SystemMessage(BROADEN_PROMPT), HumanMessage(text)]


def edit_messages(plan: SearchPlan, text: str) -> list[BaseMessage]:
    """Build the prompt that applies the user's changes to the plan."""
    content = f"Current plan: {plan.model_dump_json()}\nChanges: {text}"
    return [SystemMessage(EDIT_PROMPT), HumanMessage(content)]


def build_plan(request: HiringRequest, draft: PlanDraft) -> tuple[SearchPlan, list[str]]:
    """Turn the LLM's draft into a plan, and list any assumptions made."""
    assumptions = []
    # What the user said about the country wins over the LLM's guess.
    country = request.country or draft.country
    if country is None:
        country = DEFAULT_COUNTRY
        assumptions.append(f"assumption: country unknown; searching {DEFAULT_COUNTRY!r}")
    # The target and, unless the user gave one, the age limit keep their defaults. The draft has
    # neither, so the planning LLM cannot change them.
    plan = SearchPlan(
        title_variants=draft.title_variants, country=country, where=draft.where or None
    )
    days = request.max_days_old
    if days is None:
        return plan, assumptions
    problems = limit_problem("max_days_old", days, MAX_DAYS_OLD_LIMITS)
    if problems:
        assumptions.append(f"assumption: {problems[0]}; searching {plan.max_days_old} days")
        return plan, assumptions
    return plan.model_copy(update={"max_days_old": days}), assumptions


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


def limit_problem(name: str, value: int, limits: tuple[int, int]) -> list[str]:
    """Return a problem if the value is outside its limits."""
    low, high = limits
    return [] if low <= value <= high else [f"{name} must be {low} to {high}, not {value}"]


def edited_country(plan: SearchPlan, edit: PlanEdit, text: str) -> tuple[str, list[str]]:
    """Return the country to search, and a problem if the edit may not change it."""
    try:
        country = normalise_country(edit.country) or plan.country
    except ValueError as error:
        return plan.country, [str(error)]
    if country == plan.country:
        return country, []
    # The LLM has to prove that the user asked, because a wrong country changes everything.
    quote = clean(edit.country_quote)
    if not quote or quote not in clean(text):
        return country, [f"the country would change to {country!r}, which was not asked for"]
    if country not in SUPPORTED_COUNTRIES:
        return country, [f"Adzuna has no data for country {country!r}"]
    return country, []


def apply_edit(plan: SearchPlan, edit: PlanEdit, text: str) -> tuple[SearchPlan, list[str]]:
    """Return the edited plan, or the old one and the reasons if the edit is not valid."""
    titles = add_titles([], edit.title_variants)
    country, problems = edited_country(plan, edit, text)
    problems = [
        *limit_problem("the number of titles", len(titles), TITLE_COUNT_LIMITS),
        *limit_problem("max_days_old", edit.max_days_old, MAX_DAYS_OLD_LIMITS),
        *limit_problem("target_count", edit.target_count, TARGET_COUNT_LIMITS),
        *problems,
    ]
    # All or nothing, so the user never has to work out which half was applied.
    if problems:
        return plan, problems
    edited = SearchPlan(
        title_variants=titles,
        country=country,
        where=(edit.where or "").strip() or None,
        max_days_old=edit.max_days_old,
        target_count=edit.target_count,
    )
    return edited, []


def describe_value(name: str, value: object) -> str:
    """Show one plan value as text."""
    if name == "where" and value is None:
        return "the whole country"
    return ", ".join(value) if isinstance(value, list) else str(value)


def describe_changes(old: SearchPlan, new: SearchPlan) -> str:
    """List the values that differ, or return "" if none do."""
    before, after = old.model_dump(), new.model_dump()
    return "; ".join(
        f"{name}: {describe_value(name, before[name])} → {describe_value(name, after[name])}"
        for name in before
        if before[name] != after[name]
    )


def move_request(request: HiringRequest, old: SearchPlan, new: SearchPlan) -> HiringRequest:
    """Return the request with the plan's new place, if an edit changed it."""
    if (old.where, old.country) == (new.where, new.country):
        return request
    # The brief names the requested place, which would otherwise still be the old one.
    return request.model_copy(update={"location": new.where, "country": new.country})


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
            # The user may have approved a longer period, which must not get shorter.
            "max_days_old": max(plan.max_days_old, BROADER_MAX_DAYS_OLD),
        }
    )
