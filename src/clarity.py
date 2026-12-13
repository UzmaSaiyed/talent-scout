"""Prompt and output model for judging whether a hiring request is clear."""

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field, model_validator

from src.state import AgentState, HiringRequest

SYSTEM_PROMPT = """\
You check whether a hiring request is specific enough to search job postings for.

A request is clear when it has both:
- a specific role: the discipline is known, not just "engineer" or "manager"
- a searchable location: a city, a region the user clearly wants as a whole, or remote

Missing seniority, remote preference or currency does not make a request unclear.

If it is unclear, ask 1 to 3 short questions about only what is missing. If it is clear,
ask none. Always give your reasons.

Judge every answer the user gave. An answer is vague if it does not settle its question,
e.g. "texas city", "any", "not sure" or no answer. While an answer is vague:
- the request is still unclear
- ask one sharper follow-up for that question, and nothing else about it. Offer 2 to 4
  concrete options to pick from, and do not repeat the earlier question
- do not put the vague words in "request"; keep the detail already known
Choosing the whole region by name, e.g. "all of Texas", is a specific answer, not a vague one.

In "request", fill in only details the user gave, including in their answers. Leave
everything else null. Never guess. The one exception is "country": infer its two-letter
ISO code from the location, e.g. "us", "in" or "gb". Leave it null if there is no location
or the country is uncertain.

Some details are saved as the user's preferences, so fill them in only if the user states them:
- request.currency: the ISO code of a currency the user names, e.g. "USD". Never infer it from
  the location.
- request.max_days_old: how many days back to search, if the user says so, e.g. 60 for "last 60
  days" or "past two months".
- default_country: the two-letter ISO code, only if the user says which country to use in
  general, e.g. "my default country is India" or "always search the US". A location to hire in
  is not a default country.

Example 1
Request: Engineer, Texas
is_clear: false
questions: ["Which engineering discipline, e.g. software, mechanical or civil?",
"Should we search all of Texas or a specific city?"]
reasons: ["'Engineer' covers many disciplines", "Texas could mean the whole state or one city"]
request: {"role": "Engineer", "location": "Texas", "country": "us"}

Example 2
Request: Data Analyst, Bangalore
is_clear: true
questions: []
reasons: ["Specific role and a single city"]
request: {"role": "Data Analyst", "location": "Bangalore", "country": "in"}

Example 3
Request: Engineer, Texas
Question: Which engineering discipline, e.g. software, mechanical or civil?
Answer: Civil
Question: Should we search all of Texas or a specific city?
Answer: texas city
is_clear: false
questions: ["Which city: Houston, Dallas, Austin, or all of Texas?"]
reasons: ["'texas city' does not say which city"]
request: {"role": "Civil Engineer", "location": "Texas", "country": "us"}

Example 4
Request: Data Analyst, Bangalore, in USD, last 60 days
is_clear: true
questions: []
reasons: ["Specific role and a single city"]
request: {"role": "Data Analyst", "location": "Bangalore", "country": "in", "currency": "USD",
"max_days_old": 60}
default_country: null
"""


class ClarityCheck(BaseModel):
    """The LLM's judgement of a hiring request."""

    is_clear: bool = Field(description="True if the request is specific enough to search")
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 questions for the user if unclear, otherwise empty",
    )
    reasons: list[str] = Field(description="Why the request is or is not clear")
    request: HiringRequest = Field(
        description="Only the details the user gave, plus the country inferred from them"
    )
    # Apart from request.country, which is usually inferred and so says nothing about later runs.
    # Not validated here, because a bad value must not end the run.
    default_country: str | None = Field(
        default=None,
        description="ISO code of the country the user wants by default, or null if not stated",
    )

    @model_validator(mode="after")
    def require_question_if_unclear(self) -> "ClarityCheck":
        """Reject an unclear result with no question, which would pause for nothing."""
        if not self.is_clear and not self.questions:
            raise ValueError("an unclear request needs at least one question")
        return self


def build_messages(state: AgentState) -> list[BaseMessage]:
    """Build the prompt from the request, known details, and the latest answers."""
    parts = [
        f"Request: {state['raw_request']}",
        f"Details known so far: {state['request'].model_dump_json(exclude_none=True)}",
    ]
    answers = state["clarification_answers"]
    for question, answer in zip(state["clarification_questions"], answers):
        parts.append(f"Question: {question}\nAnswer: {answer.strip() or '(no answer)'}")
    return [SystemMessage(SYSTEM_PROMPT), HumanMessage("\n\n".join(parts))]


def merge_requests(known: HiringRequest, new: HiringRequest) -> HiringRequest:
    """Add new details to the known ones."""
    # Skip empty values, so a detail the LLM forgets to repeat is not lost.
    return known.model_copy(update=new.model_dump(exclude_none=True))
