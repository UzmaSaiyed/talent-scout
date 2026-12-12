from unittest.mock import Mock

import httpx
import pytest

from src import tools
from tests.conftest import FIXTURE_ARGS

SECRETS = ("fake-id", "fake-key")


@pytest.fixture
def online(monkeypatch):
    """Turn offline mode off, with fake keys and canned HTTP results."""
    monkeypatch.setenv("ADZUNA_OFFLINE", "0")
    monkeypatch.setenv("ADZUNA_APP_ID", "fake-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "fake-key")

    def install(*outcomes):
        remaining = iter(outcomes)

        def fake_get(url, params, **kwargs):
            outcome = next(remaining)
            if isinstance(outcome, Exception):
                raise outcome
            status, body = outcome
            request = httpx.Request("GET", url, params=params)
            return httpx.Response(status, json=body, request=request)

        get = Mock(side_effect=fake_get)
        monkeypatch.setattr(tools.httpx, "get", get)
        return get

    return install


def search(**changes):
    """Call the tool the way the graph does, and return its message."""
    call = {"name": "search_jobs", "args": FIXTURE_ARGS | changes, "id": "1", "type": "tool_call"}
    return tools.search_jobs.invoke(call)


def test_request_sent_to_adzuna(online, adzuna_response):
    get = online((200, adzuna_response))
    message = search(page=2)
    assert message.content == "50 postings on page 2 of 632 matches"
    assert get.call_args.args[0].endswith("/jobs/in/search/2")
    assert get.call_args.kwargs["timeout"] == 20
    assert get.call_args.kwargs["params"] == {
        "app_id": "fake-id",
        "app_key": "fake-key",
        "what": "data analyst",
        "where": "bangalore",
        "max_days_old": 30,
        "results_per_page": 50,
    }


def test_empty_where_searches_whole_country(online, adzuna_response):
    get = online((200, adzuna_response))
    search(where="")
    assert "where" not in get.call_args.kwargs["params"]


def test_same_search_calls_api_once(online, adzuna_response):
    get = online((200, adzuna_response))
    first = search()
    second = search(what=" data  ANALYST ", country="IN")
    assert get.call_count == 1
    assert second.artifact["source"] == "cache"
    assert (first.artifact["source"], second.artifact["source"]) == ("API", "cache")
    assert second.artifact["results"] == first.artifact["results"]


def test_empty_result_is_cached(online):
    get = online((200, {"count": 0, "results": []}))
    search()
    assert search().artifact["results"] == []
    assert get.call_count == 1


@pytest.mark.parametrize(
    "body, expected", [({"count": 632}, 632), ({"count": 0}, 0), ({}, None), ({"count": "?"}, None)]
)
def test_total_matches_are_in_the_artifact(online, body, expected):
    online((200, body | {"results": []}))
    assert search().artifact["total"] == expected


@pytest.mark.parametrize(
    "change", [{"what": "x"}, {"where": "x"}, {"country": "us"}, {"max_days_old": 60}, {"page": 2}]
)
def test_different_search_is_not_served_from_cache(online, adzuna_response, change):
    get = online((200, adzuna_response), (200, adzuna_response))
    search()
    search(**change)
    assert get.call_count == 2


def test_damaged_cache_file_is_fetched_again(online, adzuna_response):
    get = online((200, adzuna_response), (200, adzuna_response))
    search()
    next(tools.CACHE_DIR.iterdir()).write_text("{broken")
    assert search().artifact["source"] == "API"
    assert search().artifact["source"] == "cache"
    assert get.call_count == 2


@pytest.mark.parametrize("failure", [(429, {}), (500, {}), (503, {}), httpx.ReadTimeout("slow")])
def test_temporary_error_is_retried(online, adzuna_response, failure):
    get = online(failure, (200, adzuna_response))
    assert len(search().artifact["results"]) == 50
    assert get.call_count == 2


@pytest.mark.parametrize("failure", [(429, {}), (502, {}), httpx.ConnectTimeout("slow")])
def test_gives_up_after_three_retries_with_backoff(online, failure):
    get = online(*[failure] * 4)
    message = search()
    assert message.content.startswith("Error: Adzuna")
    assert message.artifact == tools.failed_search(used_api=True)
    assert get.call_count == 4
    assert [call.args[0] for call in tools.time.sleep.call_args_list] == [2, 4, 8]


@pytest.mark.parametrize("failure", [(400, {}), (401, {}), (404, {}), httpx.ConnectError("down")])
def test_permanent_error_is_not_retried(online, failure):
    get = online(failure)
    assert search().content.startswith("Error:")
    assert get.call_count == 1


def test_failure_is_not_cached(online, adzuna_response):
    online((401, {}), (200, adzuna_response))
    search()
    assert search().artifact["source"] == "API"


@pytest.mark.parametrize("body", [[], {}, {"results": None}])
def test_unexpected_response_is_an_error(online, body):
    online((200, body))
    assert search().content == "Error: Adzuna sent a response without a results list"


def test_secrets_stay_out_of_errors_and_cache(online):
    job = {"id": "1", "redirect_url": "https://x/?utm_source=fake-id"}
    online((401, {}), httpx.ConnectError("https://x/?app_key=fake-key"), (200, {"results": [job]}))
    outputs = [search(), search(), search()]
    cached = next(tools.CACHE_DIR.iterdir()).read_text(encoding="utf-8")
    assert "REDACTED" in cached
    for text in [cached, *map(repr, outputs)]:
        assert not any(secret in text for secret in SECRETS)


def test_missing_keys_are_an_error(online, monkeypatch):
    get = online()
    monkeypatch.setenv("ADZUNA_APP_KEY", " ")
    assert "ADZUNA_APP_KEY is not set" in search().content
    get.assert_not_called()


def test_offline_uses_matching_fixture_for_any_age():
    for days in (30, 60):
        message = search(max_days_old=days)
        assert message.artifact["source"] == "fixture"
        assert message.artifact["source"] == "fixture"
        assert len(message.artifact["results"]) == 50


def test_offline_prefers_cache(online, monkeypatch):
    online((200, {"count": 0, "results": []}))
    search()
    monkeypatch.setenv("ADZUNA_OFFLINE", "1")
    assert search().artifact["source"] == "cache"


@pytest.mark.parametrize(
    "change", [{"what": "nurse"}, {"where": ""}, {"country": "us"}, {"page": 2}]
)
def test_offline_unknown_search_is_an_error(change):
    message = search(**change)
    assert message.content == "Error: offline mode is on and this search is not saved"
    tools.httpx.get.assert_not_called()


@pytest.mark.parametrize("country, text", [("ae", "no data for country"), ("India", "two-letter")])
def test_unusable_country_is_an_error(country, text):
    assert text in search(country=country).content


@pytest.mark.parametrize("outcome", [(200, {"results": []}), (401, {}), (200, {}), (200, [])])
def test_search_that_reached_adzuna_used_the_api(online, outcome):
    online(outcome)
    assert search().artifact["used_api"] is True


def test_saved_results_do_not_use_the_api(online, monkeypatch):
    online((200, {"results": []}))
    search()
    assert (search().artifact["source"], search().artifact["used_api"]) == ("cache", False)
    monkeypatch.setenv("ADZUNA_OFFLINE", "1")
    fixture = search(max_days_old=60).artifact
    assert (fixture["source"], fixture["used_api"]) == ("fixture", False)


def test_search_that_failed_before_the_request_did_not_use_the_api(online, monkeypatch):
    online()
    monkeypatch.setenv("ADZUNA_OFFLINE", "1")
    assert search(what="nurse").artifact == tools.failed_search(used_api=False)
    monkeypatch.setenv("ADZUNA_OFFLINE", "0")
    assert search(country="ae").artifact == tools.failed_search(used_api=False)
    monkeypatch.setenv("ADZUNA_APP_KEY", "")
    assert search().artifact == tools.failed_search(used_api=False)


def test_bad_arguments_are_explained_to_the_model():
    message = search(max_days_old="soon")
    assert message.content.startswith("Error: invalid arguments (max_days_old:")
    # Tells run_searches that no search ran.
    assert message.artifact is None


def test_unexpected_exception_becomes_an_error(monkeypatch):
    monkeypatch.setattr(tools, "read_cache", Mock(side_effect=RuntimeError("fake-key")))
    message = search()
    assert message.content == "Error: search failed (RuntimeError)"
    # Unknown, so counted as used to be safe.
    assert message.artifact["used_api"] is True
