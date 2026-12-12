import json
from unittest.mock import Mock

import httpx
import pytest

from scripts import check_keys

POSTINGS = {"count": 1, "results": [{"id": "1", "redirect_url": "https://x/?utm_source=fake-id"}]}


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    """Use fake keys, a temporary fixture path, and no real .env or API."""
    monkeypatch.setenv("ADZUNA_APP_ID", "fake-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "fake-key")
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-google")
    monkeypatch.setenv("LLM_MODEL", "fake-model")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "fake-backup")
    monkeypatch.setattr(check_keys, "load_dotenv", Mock())
    monkeypatch.setattr(check_keys, "FIXTURE_PATH", tmp_path / "out.json")
    monkeypatch.setattr(check_keys, "ChatGoogleGenerativeAI", Mock())
    monkeypatch.setattr(check_keys.time, "sleep", Mock())
    mock_adzuna(monkeypatch, 200, POSTINGS)


def http_error(code):
    """Build an error shaped like LangChain's: the code is on the cause."""
    cause = ValueError("google error")
    cause.code = code
    error = RuntimeError(f"failed ({code})")
    error.__cause__ = cause
    return error


def mock_adzuna(monkeypatch, status, body):
    """Replace httpx.get with a canned response that keeps the real request URL."""

    def fake_get(url, params, **kwargs):
        return httpx.Response(status, json=body, request=httpx.Request("GET", url, params=params))

    mock = Mock(side_effect=fake_get)
    monkeypatch.setattr(check_keys.httpx, "get", mock)
    return mock


def test_require_env_returns_value():
    assert check_keys.require_env("ADZUNA_APP_ID") == "fake-id"


@pytest.mark.parametrize("value", [None, "", "  "])
def test_require_env_names_missing_variable(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("LLM_MODEL")
    else:
        monkeypatch.setenv("LLM_MODEL", value)
    with pytest.raises(RuntimeError, match="LLM_MODEL"):
        check_keys.require_env("LLM_MODEL")


def test_redact_replaces_secrets_and_ignores_blanks():
    assert check_keys.redact("key=abc", ["abc", ""]) == "key=REDACTED"


def test_status_code_reads_error_or_its_cause():
    assert check_keys.status_code(http_error(429)) == 429
    assert check_keys.status_code(http_error(503).__cause__) == 503
    assert check_keys.status_code(ValueError("no code")) is None


def test_check_gemini_makes_one_call_with_given_model():
    check_keys.check_gemini("fake-model")
    llm_class = check_keys.ChatGoogleGenerativeAI
    assert llm_class.call_args.kwargs["model"] == "fake-model"
    assert llm_class.call_args.kwargs["timeout"] == 60
    assert llm_class.call_args.kwargs["max_retries"] == 1
    llm_class.return_value.invoke.assert_called_once()


@pytest.mark.parametrize("code", [429, 503, 504])
def test_check_gemini_retries_temporary_error_then_succeeds(code):
    invoke = check_keys.ChatGoogleGenerativeAI.return_value.invoke
    invoke.side_effect = [http_error(code), "OK"]
    check_keys.check_gemini("fake-model")
    assert invoke.call_count == 2


def test_check_gemini_gives_up_after_three_retries_with_backoff():
    invoke = check_keys.ChatGoogleGenerativeAI.return_value.invoke
    invoke.side_effect = http_error(503)
    with pytest.raises(RuntimeError, match="503"):
        check_keys.check_gemini("fake-model")
    assert invoke.call_count == 4
    assert [call.args[0] for call in check_keys.time.sleep.call_args_list] == [2, 4, 8]


@pytest.mark.parametrize("code", [400, 401, 404, 500])
def test_check_gemini_does_not_retry_other_errors(code):
    invoke = check_keys.ChatGoogleGenerativeAI.return_value.invoke
    invoke.side_effect = http_error(code)
    with pytest.raises(RuntimeError):
        check_keys.check_gemini("fake-model")
    invoke.assert_called_once()


def test_fetch_adzuna_sends_expected_request(monkeypatch):
    get = mock_adzuna(monkeypatch, 200, POSTINGS)
    assert check_keys.fetch_adzuna() == POSTINGS
    get.assert_called_once()
    assert "/jobs/in/" in get.call_args.args[0]
    assert get.call_args.kwargs["params"] == {
        "app_id": "fake-id",
        "app_key": "fake-key",
        "what": "data analyst",
        "where": "bangalore",
        "results_per_page": 50,
    }


def test_fetch_adzuna_raises_on_http_error(monkeypatch):
    mock_adzuna(monkeypatch, 401, {})
    with pytest.raises(httpx.HTTPStatusError):
        check_keys.fetch_adzuna()


def test_describe_error():
    assert check_keys.describe_error(ValueError("two\n  lines"), []) == "ValueError: two lines"
    assert check_keys.describe_error(ValueError(), []) == "ValueError"
    # The key crosses the cut, so cutting first would leave part of it behind.
    error = ValueError("x" * 95 + "my-secret-key")
    expected = f"ValueError: {'x' * 95}REDAC..."
    assert check_keys.describe_error(error, ["my-secret-key"]) == expected


def test_save_fixture_redacts_and_counts(tmp_path):
    path = tmp_path / "new" / "fixture.json"
    assert check_keys.save_fixture(POSTINGS, path, ["fake-id"]) == 1
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["results"][0]["redirect_url"] == "https://x/?utm_source=REDACTED"


def test_save_fixture_keeps_existing_file_when_empty(tmp_path):
    path = tmp_path / "fixture.json"
    path.write_text("good")
    with pytest.raises(RuntimeError, match="no postings"):
        check_keys.save_fixture({"results": []}, path, [])
    assert path.read_text() == "good"


def test_main_success(capsys):
    assert check_keys.main() == 0
    assert capsys.readouterr().out == (
        "Gemini: using LLM_MODEL fake-model\nGemini: LLM_MODEL OK\n"
        "Gemini: using LLM_FALLBACK_MODEL fake-backup\nGemini: LLM_FALLBACK_MODEL OK\n"
        "Adzuna: OK (1 postings saved)\n"
    )
    assert check_keys.FIXTURE_PATH.exists()


def test_main_reports_both_errors_without_secrets(monkeypatch, capsys):
    check_keys.ChatGoogleGenerativeAI.return_value.invoke.side_effect = ValueError("bad fake-google")
    mock_adzuna(monkeypatch, 401, {})
    assert check_keys.main() == 1
    out = capsys.readouterr().out
    assert "Gemini: LLM_MODEL ERROR" in out and "Adzuna: ERROR" in out and "401" in out
    assert not any(secret in out for secret in ("fake-id", "fake-key", "fake-google"))
    assert not check_keys.FIXTURE_PATH.exists()


def test_main_still_checks_adzuna_when_gemini_fails(capsys):
    check_keys.ChatGoogleGenerativeAI.return_value.invoke.side_effect = ValueError("down")
    assert check_keys.main() == 1
    assert "Adzuna: OK" in capsys.readouterr().out


def test_main_skips_adzuna_when_fixture_exists(capsys):
    check_keys.FIXTURE_PATH.write_text("saved earlier")
    assert check_keys.main() == 0
    check_keys.httpx.get.assert_not_called()
    assert "Adzuna: SKIPPED" in capsys.readouterr().out
    assert check_keys.FIXTURE_PATH.read_text() == "saved earlier"


def test_main_still_fails_when_gemini_fails_and_adzuna_is_skipped():
    check_keys.FIXTURE_PATH.write_text("saved earlier")
    check_keys.ChatGoogleGenerativeAI.return_value.invoke.side_effect = ValueError("down")
    assert check_keys.main() == 1


def test_main_reports_an_invalid_fallback_model(capsys):
    invoke = check_keys.ChatGoogleGenerativeAI.return_value.invoke
    invoke.side_effect = ["OK", ValueError("404 model not found")]
    assert check_keys.main() == 1
    out = capsys.readouterr().out
    assert "Gemini: LLM_MODEL OK" in out
    assert "Gemini: LLM_FALLBACK_MODEL ERROR - ValueError: 404 model not found" in out
