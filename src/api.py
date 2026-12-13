"""Run the agent over HTTP, for the web frontend.

Start with: uvicorn src.api:app --reload
Use a single worker: runs are kept in memory, so another process would not know them.
"""

import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from langgraph.types import Command, StateSnapshot
from pydantic import BaseModel, Field, StringConstraints

from src.access import DAILY_LIMIT_REACHED, DailyLimit, max_runs_per_day, read_setting
from src.brief import MarketBrief
from src.graph import build_graph
from src.llm import DailyQuotaError, google_error
from src.memory import USER_ID_PATTERN
from src.render import to_markdown
from src.store import open_store

LOCAL_FRONTEND = "http://localhost:5173"
# Long enough for a detailed request, and short enough to keep the prompts small.
MAX_TEXT_LENGTH = 1000

RUN_FAILED = "Something went wrong while preparing the brief. Please start a new run."
AI_LIMIT_REACHED = "The AI service has reached its usage limit. Please try again later."
SERVER_FAILED = "Something went wrong on the server. Please try again."
UNKNOWN_RUN = "This run was not found. It may have expired, so please start a new one."
NOT_WAITING = "This run is not waiting for an answer."
STILL_WORKING = "This run is still working on your last answer."

logger = logging.getLogger(__name__)


@dataclass
class Run:
    """What is needed to continue a run."""

    # Reused on every resume. Otherwise auto_approve would be forgotten after a pause.
    config: dict[str, Any]
    # Held while the graph works, so that a double click does not resume the run twice.
    lock: threading.Lock = field(default_factory=threading.Lock)


# One graph for all requests, because its checkpointer holds the paused runs. The users'
# preferences are in a file, so unlike the runs they outlive the process.
graph = build_graph(open_store())
# Lives as long as the checkpointer, which is in memory too.
runs: dict[str, Run] = {}
daily_limit = DailyLimit()


class StartBody(BaseModel):
    """Body of POST /runs."""

    request: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TEXT_LENGTH)
    ]
    auto_approve: bool = False
    # Whose preferences to use and save. Not checked against any login. Without it, nothing is
    # remembered.
    user_id: Annotated[str, StringConstraints(pattern=f"^{USER_ID_PATTERN}$")] | None = None


AnswerText = Annotated[str, StringConstraints(max_length=MAX_TEXT_LENGTH)]


class ResumeBody(BaseModel):
    """Body of POST /runs/{thread_id}/resume."""

    # A list answers the clarifying questions in order. A string answers the plan approval,
    # or a single question.
    answer: AnswerText | list[AnswerText]


class BriefResponse(BaseModel):
    """The finished brief in both formats."""

    # Sent as "json", which cannot be the field's name because BaseModel already uses it.
    content: dict[str, Any] = Field(serialization_alias="json")
    markdown: str


class RunResponse(BaseModel):
    """Where a run stands after it was started or resumed."""

    thread_id: str
    status: Literal["paused", "done", "error"]
    pause_type: Literal["clarify", "approve_plan"] | None = None
    # The list of questions, or {"plan": ..., "message": ...}.
    payload: list[str] | dict[str, Any] | None = None
    brief: BriefResponse | None = None
    error: str | None = None


def allowed_origins() -> list[str]:
    """Return the websites that may call the API from a browser."""
    # Browsers send the origin without a final slash, and the two must match exactly.
    urls = [url.strip().rstrip("/") for url in read_setting("FRONTEND_URL").split(",")]
    return [LOCAL_FRONTEND, *(url for url in urls if url)]


def friendly_error(error: Exception) -> str:
    """Explain a failed run to the user, without technical details."""
    source = google_error(error)
    if isinstance(error, DailyQuotaError) or (source is not None and source.code == 429):
        return AI_LIMIT_REACHED
    return RUN_FAILED


def get_pause_type(payload: Any) -> Literal["clarify", "approve_plan"]:
    """Tell the two pauses apart: the plan arrives as a dict, and questions as a list."""
    return "approve_plan" if isinstance(payload, dict) else "clarify"


def to_response(thread_id: str, snapshot: StateSnapshot) -> RunResponse:
    """Describe a run that has paused or finished."""
    if snapshot.interrupts:
        payload = snapshot.interrupts[0].value
        return RunResponse(
            thread_id=thread_id,
            status="paused",
            pause_type=get_pause_type(payload),
            payload=payload,
        )
    brief = snapshot.values["brief"]
    markdown = to_markdown(MarketBrief.model_validate(brief))
    return RunResponse(
        thread_id=thread_id,
        status="done",
        brief=BriefResponse(content=brief, markdown=markdown),
    )


def advance(thread_id: str, run: Run, graph_input: Any) -> RunResponse:
    """Run the graph until it pauses, finishes or fails."""
    try:
        graph.invoke(graph_input, run.config)
        return to_response(thread_id, graph.get_state(run.config))
    except Exception as error:
        # The details are for the developer only, so they go to the server's log.
        logger.exception("run %s failed", thread_id)
        return RunResponse(thread_id=thread_id, status="error", error=friendly_error(error))


def check_answer(payload: Any, answer: str | list[str]) -> str | list[str]:
    """Return the answer in the form the paused node expects, or reject it."""
    if get_pause_type(payload) == "approve_plan":
        if isinstance(answer, list):
            raise HTTPException(422, "Please answer the plan with a single text, not a list.")
        return answer
    answers = [answer] if isinstance(answer, str) else answer
    if len(answers) != len(payload):
        raise HTTPException(
            422, f"Please send one answer per question: {len(payload)} expected, got {len(answers)}."
        )
    return answers


# Not async, so that FastAPI runs them in threads: a run takes long and would block the server.
def health() -> dict[str, str]:
    """Show that the server is up."""
    return {"status": "ok"}


def start_run(body: StartBody) -> RunResponse:
    """Start a run on a new thread, unless today's runs are used up."""
    # Counted before the run, because a run that fails later has used the API quotas too.
    if not daily_limit.take(datetime.now(timezone.utc).date(), max_runs_per_day()):
        raise HTTPException(429, DAILY_LIMIT_REACHED)
    thread_id = str(uuid4())
    run = Run(
        config={
            "configurable": {
                "thread_id": thread_id,
                "require_plan_approval": not body.auto_approve,
                "user_id": body.user_id,
            }
        }
    )
    runs[thread_id] = run
    with run.lock:
        return advance(thread_id, run, {"raw_request": body.request})


def resume_run(thread_id: str, body: ResumeBody) -> RunResponse:
    """Continue a paused run with the user's answer."""
    run = runs.get(thread_id)
    if run is None:
        raise HTTPException(404, UNKNOWN_RUN)
    if not run.lock.acquire(blocking=False):
        raise HTTPException(409, STILL_WORKING)
    try:
        interrupts = graph.get_state(run.config).interrupts
        if not interrupts:
            raise HTTPException(409, NOT_WAITING)
        # Checked before resuming, so that the user can correct a wrong answer.
        answer = check_answer(interrupts[0].value, body.answer)
        return advance(thread_id, run, Command(resume=answer))
    finally:
        run.lock.release()


def describe_invalid_body(error: RequestValidationError) -> str:
    """Put the first problem with a request body into one sentence."""
    problem = error.errors()[0]
    # The location is ("body", field, ...), or without a field if the body is not an object.
    name = problem["loc"][1] if len(problem["loc"]) > 1 else None
    if not isinstance(name, str):
        return "Please send a valid JSON object."
    return f"Please check '{name}': {problem['msg']}."


def handle_invalid_body(request: Request, error: RequestValidationError) -> JSONResponse:
    """Answer with one sentence instead of FastAPI's list of errors."""
    return JSONResponse({"detail": describe_invalid_body(error)}, status_code=422)


def handle_unexpected(request: Request, error: Exception) -> JSONResponse:
    """Hide the details of a bug. The server still writes the traceback to its log."""
    return JSONResponse({"detail": SERVER_FAILED}, status_code=500)


def create_app() -> FastAPI:
    """Connect the endpoints, the error handlers and CORS."""
    app = FastAPI(title="Talent Market Scout")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins(),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    app.add_exception_handler(RequestValidationError, handle_invalid_body)
    app.add_exception_handler(Exception, handle_unexpected)
    app.get("/health")(health)
    app.post("/runs")(start_run)
    app.post("/runs/{thread_id}/resume")(resume_run)
    return app


app = create_app()
