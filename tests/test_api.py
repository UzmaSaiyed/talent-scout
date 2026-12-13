import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from google.genai.errors import ClientError

from src import access, api
from src.clarity import ClarityCheck
from src.graph import build_graph
from src.llm import DailyQuotaError
from src.planning import PlanEdit
from src.state import HiringRequest
from src.store import ROOT, open_store
from tests.conftest import FIXTURE_ARGS, cache_jobs, make_recent, search_reply

CLEAR = ClarityCheck(
    is_clear=True,
    reasons=["ok"],
    request=HiringRequest(role="Data Analyst", location="Bangalore", country="in"),
)
UNCLEAR = ClarityCheck(
    is_clear=False,
    questions=["Which discipline?", "Which city?"],
    reasons=["too broad"],
    request=HiringRequest(role="Engineer"),
)
ONE_QUESTION = UNCLEAR.model_copy(update={"questions": ["Which city?"]})
EDITED_PLAN = PlanEdit(
    title_variants=["data analyst", "bi analyst"],
    country="in",
    where="Bangalore",
    max_days_old=45,
    target_count=40,
)


@pytest.fixture
def client(monkeypatch):
    """Return a client without runs from earlier tests."""
    monkeypatch.setattr(api, "runs", {})
    # The module's own graph was built with the real store, before store_path redirected it.
    monkeypatch.setattr(api, "graph", build_graph(open_store()))
    monkeypatch.setattr(api, "daily_limit", access.DailyLimit())
    # A developer's own .env must not change the tests.
    monkeypatch.setattr(access, "dotenv_values", lambda path: {})
    monkeypatch.delenv("DEMO_MAX_RUNS_PER_DAY", raising=False)
    # Otherwise the client raises server errors instead of returning the 500 response.
    return TestClient(api.app, raise_server_exceptions=False)


def start(client, request="Data Analyst, Bangalore", **options):
    """Start a run and return the response body."""
    response = client.post("/runs", json={"request": request} | options)
    assert response.status_code == 200
    return response.json()


def resume(client, run, answer):
    """Answer a paused run and return the whole response."""
    return client.post(f"/runs/{run['thread_id']}/resume", json={"answer": answer})


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_daily_limit_is_429_but_paused_runs_can_continue(client, mock_llm, monkeypatch):
    monkeypatch.setenv("DEMO_MAX_RUNS_PER_DAY", "1")
    mock_llm(CLEAR)
    # An invalid request starts nothing, so it must not use up the only run.
    assert client.post("/runs", json={"request": ""}).status_code == 422
    paused = start(client)
    response = client.post("/runs", json={"request": "Engineer"})
    assert response.status_code == 429
    assert response.json() == {"detail": access.DAILY_LIMIT_REACHED}
    assert list(api.runs) == [paused["thread_id"]]
    assert resume(client, paused, "approve").json()["status"] == "done"


def test_clear_run_finishes_with_the_brief(client, mock_llm, adzuna_response):
    cache_jobs(FIXTURE_ARGS, make_recent(adzuna_response["results"]))
    mock_llm(CLEAR, searches=[search_reply(FIXTURE_ARGS)])
    body = start(client, auto_approve=True)
    assert set(body) == {"thread_id", "status", "pause_type", "payload", "brief", "error"}
    assert body["status"] == "done"
    assert body["pause_type"] is body["payload"] is body["error"] is None
    assert set(body["brief"]) == {"json", "markdown"}
    assert body["brief"]["json"]["run_notes"]["postings_analysed"] == 44
    assert body["brief"]["markdown"].startswith("# Market brief: ")


def test_ambiguous_run_pauses_then_resumes(client, mock_llm):
    mock_llm(UNCLEAR, CLEAR)
    paused = start(client, "Engineer", auto_approve=True)
    assert paused["status"] == "paused"
    assert paused["pause_type"] == "clarify"
    assert paused["payload"] == ["Which discipline?", "Which city?"]
    assert paused["brief"] is None

    # Done at once, so auto_approve was remembered after the pause.
    done = resume(client, paused, ["Data", "Bangalore"]).json()
    assert done["status"] == "done"
    assert done["thread_id"] == paused["thread_id"]
    assert done["brief"]["json"]["run_notes"]["answers_given"] == ["Data", "Bangalore"]


def test_single_question_accepts_a_plain_string(client, mock_llm):
    mock_llm(ONE_QUESTION, CLEAR)
    paused = start(client, auto_approve=True)
    done = resume(client, paused, "Bangalore").json()
    assert done["brief"]["json"]["run_notes"]["answers_given"] == ["Bangalore"]


def test_plan_can_be_edited_and_approved(client, mock_llm):
    mock_llm(CLEAR, edits=[EDITED_PLAN])
    paused = start(client)
    assert paused["pause_type"] == "approve_plan"
    assert paused["payload"]["plan"]["max_days_old"] == 30

    edited = resume(client, paused, "use 45 days").json()
    assert edited["pause_type"] == "approve_plan"
    assert edited["payload"]["plan"]["max_days_old"] == 45
    assert "applied" in edited["payload"]["message"]

    done = resume(client, paused, "approve").json()
    assert done["status"] == "done"
    assert "plan approved by the user" in done["brief"]["json"]["run_notes"]["plan_review"]


def test_runs_do_not_mix(client, mock_llm):
    mock_llm(UNCLEAR, CLEAR, CLEAR)
    first = start(client, "Engineer", auto_approve=True)
    second = start(client)
    assert first["thread_id"] != second["thread_id"]
    assert second["pause_type"] == "approve_plan"
    assert resume(client, first, ["Data", "Bangalore"]).json()["status"] == "done"
    done = resume(client, second, "").json()
    assert done["brief"]["json"]["run_notes"]["answers_given"] == []


def test_unknown_thread_is_404(client):
    response = resume(client, {"thread_id": "missing"}, "approve")
    assert response.status_code == 404
    assert response.json() == {"detail": api.UNKNOWN_RUN}


def test_finished_run_cannot_be_resumed(client, mock_llm):
    mock_llm(CLEAR)
    response = resume(client, start(client, auto_approve=True), "approve")
    assert response.status_code == 409
    assert response.json() == {"detail": api.NOT_WAITING}


def test_run_in_progress_cannot_be_resumed(client, mock_llm):
    mock_llm(CLEAR)
    paused = start(client)
    with api.runs[paused["thread_id"]].lock:
        response = resume(client, paused, "approve")
    assert response.status_code == 409
    assert response.json() == {"detail": api.STILL_WORKING}
    # The rejected call must not have released or kept the lock.
    assert resume(client, paused, "approve").json()["status"] == "done"


@pytest.mark.parametrize("answer", ["Data", [], ["Data"], ["a", "b", "c"]])
def test_wrong_number_of_answers_can_be_corrected(client, mock_llm, answer):
    mock_llm(UNCLEAR, CLEAR)
    paused = start(client, auto_approve=True)
    response = resume(client, paused, answer)
    assert response.status_code == 422
    assert "2 expected" in response.json()["detail"]
    assert resume(client, paused, ["Data", "Bangalore"]).json()["status"] == "done"


def test_plan_rejects_a_list(client, mock_llm):
    mock_llm(CLEAR)
    paused = start(client)
    assert resume(client, paused, ["approve"]).status_code == 422
    assert resume(client, paused, "approve").json()["status"] == "done"


def test_check_answer():
    assert api.check_answer({"plan": {}}, "yes") == "yes"
    assert api.check_answer(["Where?"], "here") == ["here"]
    assert api.check_answer(["Where?", "Who?"], ["here", "me"]) == ["here", "me"]
    with pytest.raises(HTTPException):
        api.check_answer(["Where?", "Who?"], "here")


@pytest.mark.parametrize(
    "content, expected",
    [
        ('{"request": "  "}', "Please check 'request': "),
        ('{"request": "%s"}' % ("x" * 1001), "Please check 'request': "),
        ("{}", "Please check 'request': "),
        ("not json", "Please send a valid JSON object."),
        ("[]", "Please send a valid JSON object."),
        ("", "Please send a valid JSON object."),
    ],
)
def test_invalid_body_is_explained_in_one_sentence(client, content, expected):
    headers = {"Content-Type": "application/json"}
    response = client.post("/runs", content=content, headers=headers)
    assert response.status_code == 422
    assert response.json()["detail"].startswith(expected)
    assert api.runs == {}


def test_failed_run_hides_the_details(client, mock_llm, caplog):
    mock_llm(RuntimeError("secret detail"))
    response = client.post("/runs", json={"request": "Engineer"})
    assert response.status_code == 200
    assert response.json()["status"] == "error"
    assert response.json()["error"] == api.RUN_FAILED
    assert "secret detail" not in response.text and "Traceback" not in response.text
    # The developer still needs the cause.
    assert "secret detail" in caplog.text


def test_failure_after_a_resume_is_reported(client, mock_llm):
    mock_llm(UNCLEAR, RuntimeError("down"))
    paused = start(client)
    failed = resume(client, paused, ["Data", "Bangalore"])
    assert failed.status_code == 200
    assert failed.json()["status"] == "error"
    assert failed.json()["thread_id"] == paused["thread_id"]
    assert resume(client, paused, "again").status_code == 409


@pytest.mark.parametrize(
    "error, expected",
    [
        (DailyQuotaError("gemini", first=True), api.AI_LIMIT_REACHED),
        (ClientError(429, {"error": {"message": "slow down"}}), api.AI_LIMIT_REACHED),
        (ClientError(400, {"error": {"message": "bad"}}), api.RUN_FAILED),
        (ValueError("bug"), api.RUN_FAILED),
    ],
)
def test_friendly_error(error, expected):
    assert api.friendly_error(error) == expected


def test_unexpected_error_is_a_generic_500(client, monkeypatch):
    # Not a dict, so that looking up the run fails outside the graph.
    monkeypatch.setattr(api, "runs", None)
    response = resume(client, {"thread_id": "any"}, "approve")
    assert response.status_code == 500
    assert response.json() == {"detail": api.SERVER_FAILED}


@pytest.mark.parametrize(
    "origin, allowed", [("http://localhost:5173", True), ("https://other.example", False)]
)
def test_cors(client, origin, allowed):
    headers = {"Origin": origin, "Access-Control-Request-Method": "POST"}
    headers["Access-Control-Request-Headers"] = "content-type"
    response = client.options("/runs", headers=headers)
    assert (response.headers.get("access-control-allow-origin") == origin) is allowed
    # The preflight fails as a whole if one of the headers is not allowed.
    assert (response.status_code == 200) is allowed


@pytest.mark.parametrize(
    "environment, dotenv, expected",
    [
        ("", {}, []),
        ("", {"FRONTEND_URL": ""}, []),
        ("", {"FRONTEND_URL": "https://a.example/"}, ["https://a.example"]),
        ("https://b.example", {"FRONTEND_URL": "https://a.example"}, ["https://b.example"]),
        (" https://a.example/ ,, https://b.example,", {}, ["https://a.example", "https://b.example"]),
    ],
)
def test_allowed_origins(monkeypatch, environment, dotenv, expected):
    monkeypatch.setenv("FRONTEND_URL", environment)
    monkeypatch.setattr(access, "dotenv_values", lambda path: dotenv)
    assert api.allowed_origins() == ["http://localhost:5173", *expected]


def test_preferences_are_kept_per_user_across_runs(client, mock_llm, monkeypatch):
    request = CLEAR.request.model_copy(update={"currency": "USD"})
    mock_llm(UNCLEAR, CLEAR.model_copy(update={"request": request}), CLEAR, CLEAR)
    paused = start(client, "Engineer", auto_approve=True, user_id="ana")
    # Saved only after the pause, so the resumed run still knows its user.
    resume(client, paused, ["Data, in USD", "Bangalore"])

    def used(user_id):
        body = start(client, auto_approve=True, user_id=user_id)
        return body["brief"]["json"]["run_notes"]["preferences_used"]

    # A new graph on the same file, as after a restart of the server.
    monkeypatch.setattr(api, "graph", build_graph(open_store()))
    assert used("ana") == ["currency=USD"]
    assert used("ben") == []


@pytest.mark.parametrize("user_id", ["", "a.b", "a b", "x" * 65, "ana\n"])
def test_invalid_user_id_is_rejected(client, user_id):
    response = client.post("/runs", json={"request": "Nurse", "user_id": user_id})
    assert response.status_code == 422
    assert response.json()["detail"].startswith("Please check 'user_id': ")
    assert api.runs == {}


def test_module_graph_uses_the_persistent_store():
    # Imported before any fixture ran, so this is the store that a real server uses.
    assert api.graph.store.path == ROOT / "cache" / "store.sqlite"
