from unittest.mock import Mock

import httpx
import pytest
from google.genai.errors import ClientError, ServerError
from google.genai.types import GenerateContentResponse
from langchain_google_genai.chat_models import GoogleModelNotFoundError, GoogleRateLimitError

from src import llm
from src.clarity import ClarityCheck

OK = GenerateContentResponse.model_validate(
    {"candidates": [{"content": {"role": "model", "parts": [{"text": "hello"}]}}]}
)


@pytest.fixture(autouse=True)
def fake_env(monkeypatch):
    """Use fake settings, and never read the real .env or really wait."""
    monkeypatch.setattr(llm, "load_dotenv", Mock())
    monkeypatch.setattr(llm.time, "sleep", Mock())
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setenv("LLM_MODEL", "main-model")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "backup-model")


def rate_limit(delay=None, header=None):
    """Build Google's 429 error, with the wait in the body or in the header."""
    details = [{"@type": "type.googleapis.com/google.rpc.QuotaFailure"}]
    if delay:
        details.append({"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay})
    body = {"error": {"code": 429, "message": "Quota exceeded.", "details": details}}
    headers = {"Retry-After": header} if header else {}
    return ClientError(429, body, httpx.Response(429, headers=headers))


def fake_model(*replies, env_name="LLM_MODEL"):
    """Return a model whose Google client gives these replies, or raises these errors."""
    model = llm.load_model(env_name)
    model.client = Mock()
    model.client.models.generate_content.side_effect = replies
    return model


def calls(model):
    """Return the requests a fake model sent to Google."""
    return model.client.models.generate_content.call_args_list


def waits():
    """Return the length of every wait."""
    return [call.args[0] for call in llm.time.sleep.call_args_list]


def use_models(monkeypatch, main, fallback):
    """Make get_llm use these two models."""
    monkeypatch.setattr(llm, "get_models", lambda: (main, fallback))


def test_load_model_settings():
    model = llm.load_model("LLM_MODEL")
    assert isinstance(model, llm.RateLimitedGemini)
    assert (model.model, model.timeout) == ("main-model", 60)


@pytest.mark.parametrize("name", ["LLM_MODEL", "LLM_FALLBACK_MODEL"])
def test_get_llm_names_missing_variable(monkeypatch, name):
    monkeypatch.setenv(name, "")
    with pytest.raises(RuntimeError, match=f"{name} is not set"):
        llm.get_llm([])


def test_get_models_returns_main_then_fallback():
    assert [model.model for model in llm.get_models()] == ["main-model", "backup-model"]


def test_rate_limit_waits_then_succeeds(caplog):
    model = fake_model(rate_limit(), OK)
    assert model.invoke("hi").text == "hello"
    assert waits() == [10]
    assert "main-model: rate limited, waiting 10s (retry 1 of 3)" in caplog.text


def test_rate_limit_gives_up_after_three_retries():
    model = fake_model(*[rate_limit()] * 4)
    with pytest.raises(GoogleRateLimitError):
        model.invoke("hi")
    assert waits() == [10, 20, 40]
    assert len(calls(model)) == 4


def test_rate_limit_waits_also_apply_to_structured_output():
    model = fake_model(*[rate_limit()] * 4)
    with pytest.raises(GoogleRateLimitError):
        model.with_structured_output(ClarityCheck).invoke("hi")
    assert waits() == [10, 20, 40]


@pytest.mark.parametrize(
    "error, expected",
    [
        (rate_limit(delay="37s"), 37),
        (rate_limit(header="25"), 25),
        (rate_limit(delay="3.5s"), 10),  # never shorter than the normal delay
        (rate_limit(delay="120s"), 120),
    ],
)
def test_requested_wait_is_honoured(error, expected):
    fake_model(error, OK).invoke("hi")
    assert waits() == [expected]


def test_very_long_requested_wait_is_not_made():
    model = fake_model(rate_limit(delay="3600s"), OK)
    with pytest.raises(GoogleRateLimitError):
        model.invoke("hi")
    assert waits() == []


def test_other_errors_are_not_retried_here():
    model = fake_model(ClientError(404, {"error": {"message": "no such model"}}))
    with pytest.raises(GoogleModelNotFoundError):
        model.invoke("hi")
    assert waits() == [] and len(calls(model)) == 1


def test_client_does_not_retry_rate_limits_itself():
    model = fake_model(OK)
    model.invoke("hi")
    options = calls(model)[0].kwargs["config"].http_options
    assert options.retry_options.attempts == 2
    assert 503 in options.retry_options.http_status_codes
    assert 429 not in options.retry_options.http_status_codes
    # Setting the retries must not remove the model's own timeout (in milliseconds).
    assert options.timeout == 60_000


@pytest.mark.parametrize(
    "error, expected",
    [
        (rate_limit(), None),
        (rate_limit(delay="5s", header="9"), 9),
        (rate_limit(header="Wed, 21 Oct 2026 07:28:00 GMT"), None),
        (ClientError(429, {"error": None}), None),
        (ValueError("not from Google"), None),
    ],
)
def test_retry_after(error, expected):
    assert llm.retry_after(error) == expected


def test_google_error_finds_the_cause():
    cause = rate_limit()
    wrapped = RuntimeError("wrapped")
    wrapped.__cause__ = cause
    assert llm.google_error(wrapped) is llm.google_error(cause) is cause
    assert llm.google_error(ValueError()) is None


def test_describe_error():
    error = ServerError(503, {"error": {"message": "Model is\n overloaded."}})
    assert llm.describe_error(error) == "ServerError: 503 Model is overloaded."
    # The message may repeat a whole answer, so only the type is given.
    assert llm.describe_error(ValueError("long answer")) == "ValueError"
    long = llm.describe_error(ServerError(500, {"error": {"message": "x" * 999}}))
    assert long == f"ServerError: 500 {'x' * 700}…"


def test_get_llm_notes_the_error_and_the_fallback(monkeypatch):
    main = fake_model(*[rate_limit()] * 4)
    use_models(monkeypatch, main, fake_model(OK, env_name="LLM_FALLBACK_MODEL"))
    notes = []
    assert llm.get_llm(notes).invoke("hi").text == "hello"
    assert notes == [
        "main model failed (GoogleRateLimitError: 429 Quota exceeded.)",
        "using fallback model backup-model",
    ]


def test_get_llm_notes_a_failing_fallback_with_tools(monkeypatch):
    down = ServerError(503, {"error": {"message": "Overloaded."}})
    use_models(monkeypatch, fake_model(down), fake_model(down, env_name="LLM_FALLBACK_MODEL"))
    notes = []
    with pytest.raises(ServerError):
        llm.get_llm(notes).bind_tools([]).invoke("hi")
    assert notes == [
        "main model failed (GoogleAPIError: 503 Overloaded.)",
        "using fallback model backup-model",
        "fallback model failed (GoogleAPIError: 503 Overloaded.)",
    ]


def test_get_llm_adds_no_notes_when_the_main_model_works(monkeypatch):
    use_models(monkeypatch, fake_model(OK), fake_model(env_name="LLM_FALLBACK_MODEL"))
    notes = []
    llm.get_llm(notes).invoke("hi")
    assert notes == []
