from datetime import timedelta

import pytest
from langchain_core.load import dumps
from langchain_core.messages import AIMessage, ToolMessage

from src.fetch import (
    SearchResults,
    dedupe,
    drop_counts,
    drop_reasons,
    execute_call,
    filter_recent,
    filter_relevant,
    keywords,
    parse_posting,
    parse_postings,
    raw_id,
    run_searches,
    searched_titles,
    titles_for_attempt,
)
from src.state import SearchPlan
from src.tools import ApiError, search_jobs
from tests.conftest import FIXTURE_ARGS, NOW, search_reply, tool_llm

PLAN = SearchPlan(title_variants=["data analyst"], country="in", where="Bangalore")


@pytest.fixture
def jobs(adzuna_response):
    return adzuna_response["results"]


@pytest.fixture
def posting(jobs):
    return parse_posting(jobs[0])


def test_parse_posting_reads_nested_fields(posting):
    assert posting.id == "5955041425"
    assert posting.company == "Rentomojo"
    assert posting.location == "Bangalore, Karnataka"
    assert (posting.salary_min, posting.salary_max) == (800000, 1000000)
    assert posting.salary_is_predicted is False


def test_parse_postings_reads_whole_fixture(jobs):
    postings, malformed = parse_postings(jobs)
    assert (len(postings), malformed) == (50, 0)
    # Missing salaries must stay None rather than become 0.
    assert sum(posting.salary_min is None for posting in postings) == 24


def test_parse_postings_skips_and_counts_malformed(jobs):
    no_title = {key: value for key, value in jobs[0].items() if key != "title"}
    postings, malformed = parse_postings([no_title, None, jobs[1] | {"company": "text"}, jobs[2]])
    assert [posting.id for posting in postings] == [str(jobs[2]["id"])]
    assert malformed == 3


def test_parse_posting_allows_missing_company_and_location(jobs):
    posting = parse_posting(jobs[0] | {"company": {}, "location": None})
    assert (posting.company, posting.location) == (None, None)


def test_dedupe_fixture(jobs):
    postings = parse_postings(jobs)[0]
    # 50 different IDs, but 6 repeat another posting's title, company and location.
    assert len(dedupe(postings)) == 44
    assert len(dedupe(postings + postings)) == 44


def test_dedupe_by_id_keeps_first(posting):
    changed = posting.model_copy(update={"title": "Other", "company": "Other"})
    assert dedupe([posting, changed]) == [posting]


def test_dedupe_by_details_ignores_case_and_spacing(posting):
    repeat = posting.model_copy(update={"id": "2", "title": " data  ANALYST"})
    assert dedupe([posting, repeat]) == [posting]


@pytest.mark.parametrize(
    "change", [{"title": "BI Analyst"}, {"company": "Other"}, {"location": "Pune"}]
)
def test_dedupe_keeps_different_postings(posting, change):
    other = posting.model_copy(update={"id": "2"} | change)
    assert dedupe([posting, other]) == [posting, other]


def test_dedupe_keeps_postings_without_company(posting):
    first = posting.model_copy(update={"company": None})
    second = first.model_copy(update={"id": "2"})
    assert dedupe([first, second]) == [first, second]


@pytest.mark.parametrize(
    "title, expected",
    [
        ("Senior Data Analysts", {"data", "analyst"}),
        ("Head of C++ / C#", {"head", "c++", "c#"}),
        ("Business", {"business"}),
        ("Senior", set()),
    ],
)
def test_keywords(title, expected):
    assert keywords(title) == expected


def test_filter_recent_includes_the_limit(posting):
    ages = [timedelta(0), timedelta(days=30), timedelta(days=30, seconds=1), timedelta(days=2000)]
    postings = [posting.model_copy(update={"created": NOW - age}) for age in ages]
    assert filter_recent(postings, 30, NOW) == postings[:2]
    assert filter_recent(postings, 60, NOW) == postings[:3]
    assert filter_recent([], 30, NOW) == []


def test_filter_relevant(posting):
    titles = ["Senior Analyst", "Reporting Analysts", "Senior Nurse", "Sales Lead"]
    postings = [posting.model_copy(update={"title": title}) for title in titles]
    kept = filter_relevant(postings, ["Senior Data Analyst", "Report Writer"])
    assert [item.title for item in kept] == ["Senior Analyst", "Reporting Analysts"]


def test_filter_relevant_keeps_all_without_keywords(posting):
    assert filter_relevant([posting], ["Senior"]) == [posting]


def past_calls(*titles, source="cache"):
    """Return one earlier search per title; a source of None means that it failed."""
    return [{"args": {"what": title}, "source": source} for title in titles]


def test_searched_titles_leaves_out_repeats_and_failures():
    calls = past_calls("Data  Analyst", "data analyst", "bi analyst") + [
        {"args": {}, "source": None}, *past_calls("nurse", source=None)
    ]
    assert searched_titles(calls) == ["data analyst", "bi analyst"]


@pytest.mark.parametrize(
    "attempt, calls, titles, new",
    [
        (1, [], ["A", "b", "c", "d"], ["A", "b", "c", "d"]),
        (2, past_calls("a", "b"), ["A", "c"], ["c"]),
        (3, past_calls("a", "b", "a", "c"), ["A", "d"], ["d"]),
        # A failed search taught us nothing, so the title is still new.
        (2, past_calls("a") + past_calls("b", source=None), ["A", "b"], ["b"]),
        # Nothing new is left, so the second title is tried in the wider area.
        (3, past_calls("a", "b", "c", "d"), ["A", "b"], []),
        # The first title is always the first call, even if it was never searched.
        (2, [], ["A", "b"], ["b"]),
    ],
)
def test_titles_for_attempt(attempt, calls, titles, new):
    plan = PLAN.model_copy(update={"title_variants": ["A", "b", "c", "d"]})
    assert titles_for_attempt(plan, calls, attempt) == (titles, new)


def test_titles_for_attempt_with_a_single_title():
    assert titles_for_attempt(PLAN, past_calls("data analyst"), 2) == (["data analyst"], [])


def titles_args(*titles):
    """Return the arguments of one search per title."""
    return [FIXTURE_ARGS | {"what": title} for title in titles]


def use_source(monkeypatch, source):
    """Make every search find one posting from this source."""
    response = {"count": 1, "results": [{"id": "1"}]}
    monkeypatch.setattr("src.tools.find_jobs", lambda _: (response, source))


def searched(results):
    """Return the titles that were searched, in order."""
    return [call["args"]["what"] for call in results.calls]


def test_run_searches_executes_calls_and_replies_to_model():
    llm = tool_llm(search_reply(FIXTURE_ARGS))
    plan = PLAN.model_copy(update={"title_variants": ["data analyst", "bi analyst"]})
    # Never enough, so the model is asked again and sees the reply to its first call.
    results = run_searches(llm, plan, lambda jobs: 0)
    messages = llm.bind_tools.return_value.invoke.call_args.args[0]
    llm.bind_tools.assert_called_once_with([search_jobs])
    assert len(results.raw_jobs) == 50
    assert "50 postings" in results.notes[0]
    assert results.errors == []
    reply = next(message for message in messages if message.type == "tool")
    assert reply.tool_call_id == "call-1"
    # The model gets the summary, not the postings themselves.
    assert len(reply.content) < 200


def test_run_searches_records_failed_search_and_tries_next_title():
    plan = PLAN.model_copy(update={"title_variants": ["nurse", "data analyst"]})
    failing = FIXTURE_ARGS | {"what": "nurse"}
    results = run_searches(
        tool_llm(search_reply(failing), search_reply(FIXTURE_ARGS)), plan, len
    )
    assert len(results.raw_jobs) == 50
    assert results.calls == [
        {
            "name": "search_jobs",
            "args": failing,
            "source": None,
            "used_api": False,
            "result_count": 0,
            "total_count": None,
        },
        {
            "name": "search_jobs",
            "args": FIXTURE_ARGS,
            "source": "fixture",
            "used_api": False,
            "result_count": 50,
            "total_count": 632,
        },
    ]
    assert len(results.errors) == 1 and "offline mode" in results.errors[0]


def test_run_searches_stops_at_the_target(monkeypatch):
    use_source(monkeypatch, "cache")
    plan = PLAN.model_copy(update={"title_variants": ["a", "b", "c", "d"], "target_count": 2})
    llm = tool_llm(search_reply(*titles_args("a", "b", "c", "d")))
    results = run_searches(llm, plan, len)
    assert searched(results) == ["a", "b"]
    assert results.notes[-2:] == [
        "2 requested calls skipped",
        "searching stopped: 2 postings reach the target of 2",
    ]
    assert llm.bind_tools.return_value.invoke.call_count == 1


@pytest.mark.parametrize("together", [True, False])
def test_run_searches_stops_at_two_api_calls(monkeypatch, together):
    use_source(monkeypatch, "API")
    plan = PLAN.model_copy(update={"title_variants": ["a", "b", "c"]})
    args = titles_args("a", "b", "c")
    replies = [search_reply(*args)] if together else [search_reply(item) for item in args]
    results = run_searches(tool_llm(*replies), plan, len)
    assert searched(results) == ["a", "b"]
    assert results.api_calls == 2
    assert results.notes[-1] == "searching stopped: limit of 2 API calls reached"


@pytest.mark.parametrize("source", ["cache", "fixture"])
def test_run_searches_does_not_limit_saved_searches(monkeypatch, source):
    use_source(monkeypatch, source)
    plan = PLAN.model_copy(update={"title_variants": ["a", "b", "c", "d"]})
    results = run_searches(tool_llm(search_reply(*titles_args("a", "b", "c", "d"))), plan, len)
    assert searched(results) == ["a", "b", "c", "d"]
    assert results.api_calls == 0
    assert results.notes[-1] == "searching stopped: every title was searched"


def test_run_searches_counts_failed_api_calls(monkeypatch):
    def fail(params):
        raise ApiError("Adzuna returned HTTP 500")

    monkeypatch.setattr("src.tools.find_jobs", fail)
    plan = PLAN.model_copy(update={"title_variants": ["a", "b", "c"]})
    results = run_searches(tool_llm(search_reply(*titles_args("a", "b", "c"))), plan, len)
    assert searched(results) == ["a", "b"]
    assert (results.api_calls, len(results.errors)) == (2, 2)


def test_run_searches_enforces_the_title_order(monkeypatch):
    use_source(monkeypatch, "cache")
    plan = PLAN.model_copy(update={"title_variants": ["Data Analyst", "bi analyst"]})
    llm = tool_llm(
        search_reply(*titles_args("bi analyst")),
        # Case and spacing may differ, but a title must not be repeated.
        search_reply(*titles_args(" data  analyst", "data analyst", "bi analyst")),
    )
    results = run_searches(llm, plan, len)
    assert searched(results) == [" data  analyst", "bi analyst"]
    assert results.mistakes == 2
    assert "search for 'bi analyst' not run, because 'Data Analyst' is next" in results.notes
    messages = llm.bind_tools.return_value.invoke.call_args.args[0]
    assert any("the next one is 'Data Analyst'" in message.content for message in messages)


def test_run_searches_lets_the_model_correct_its_arguments():
    bad = FIXTURE_ARGS | {"max_days_old": "soon"}
    results = run_searches(tool_llm(search_reply(bad), search_reply(FIXTURE_ARGS)), PLAN, len)
    assert len(results.raw_jobs) == 50
    assert (results.mistakes, results.titles_tried) == (1, 1)


@pytest.mark.parametrize(
    "name, args", [("google", {}), ("search_jobs", FIXTURE_ARGS | {"what": "x"})]
)
def test_run_searches_stops_after_three_mistakes(name, args):
    unusable = AIMessage("", tool_calls=[{"name": name, "args": args, "id": "1"}])
    llm = tool_llm(*[unusable] * 10)
    results = run_searches(llm, PLAN, len)
    assert llm.bind_tools.return_value.invoke.call_count == 3
    assert "searching stopped: the model made 3 unusable replies or calls" in results.notes
    assert results.errors


def test_run_searches_asks_a_model_that_stops_early_to_continue(monkeypatch):
    use_source(monkeypatch, "cache")
    plan = PLAN.model_copy(update={"title_variants": ["a", "b"]})
    first, second = (search_reply(args) for args in titles_args("a", "b"))
    llm = tool_llm(first, AIMessage(""), second)
    results = run_searches(llm, plan, len)
    assert searched(results) == ["a", "b"]
    request = llm.bind_tools.return_value.invoke.call_args.args[0]
    assert any(
        message.content
        == "Do not stop yet: only 1 of 40 postings are usable. Search the next title: 'b'"
        for message in request
    )


def test_run_searches_keeps_results_when_llm_fails():
    plan = PLAN.model_copy(update={"title_variants": ["data analyst", "bi analyst"]})
    llm = tool_llm(search_reply(FIXTURE_ARGS), RuntimeError("down"))
    results = run_searches(llm, plan, lambda jobs: 0)
    assert len(results.raw_jobs) == 50
    assert results.errors == ["the LLM call failed (RuntimeError: down)"]


def test_run_searches_records_when_model_makes_no_calls():
    results = run_searches(tool_llm(), PLAN, len)
    assert results.errors == ["the model made no usable search calls"]


def test_execute_call_shortens_errors_only_in_the_log():
    results = SearchResults()
    call = {"name": "search_jobs", "args": {}, "id": "1", "type": "tool_call"}
    message = execute_call(call, results)
    assert len(message.content) > 110
    assert results.errors == [f"search_jobs({{}}) -> {message.content[:100]}…"]


@pytest.mark.parametrize(
    "source, detail",
    [("API", "API"), ("cache", "cache"), ("fixture", "fixture, age limit not applied")],
)
def test_source_is_logged_but_not_sent_to_the_model(monkeypatch, source, detail):
    use_source(monkeypatch, source)
    results = SearchResults()
    call = {"name": "search_jobs", "args": FIXTURE_ARGS, "id": "1", "type": "tool_call"}
    message = execute_call(call, results)
    assert source not in message.content
    assert results.notes[0].endswith(f"{message.content} ({detail})")


def test_run_searches_sends_the_same_prompt_in_a_cached_run(monkeypatch):
    prompts = []
    for source, cost in (("API", {}), ("cache", {"total_cost": 0})):
        use_source(monkeypatch, source)
        usage = {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
        reply = search_reply(FIXTURE_ARGS).model_copy(update={"usage_metadata": usage | cost})
        llm = tool_llm(reply)
        plan = PLAN.model_copy(update={"title_variants": ["data analyst", "bi analyst"]})
        # No posting counts as usable, so the model is called again after the search.
        run_searches(llm, plan, lambda raw_jobs: 0)
        sent = llm.bind_tools.return_value.invoke.call_args.args[0]
        # LangChain leaves the random IDs out of the cache key as well.
        prompts.append([message.model_copy(update={"id": None}) for message in sent])
    # Compared in the form that LangChain uses for the cache key.
    assert dumps(prompts[0]) == dumps(prompts[1])
    assert any(isinstance(message, ToolMessage) for message in prompts[0])


@pytest.mark.parametrize("raw, key", [({"id": 7}, "7"), ({"title": "a"}, "{'title': 'a'}"), (None, "None")])
def test_raw_id(raw, key):
    assert raw_id(raw) == key


def test_drop_reasons_name_the_filter_each_result_failed(posting):
    broken, old, nurse, good = (posting.model_copy(update={"id": name}) for name in "bong")
    raw_jobs = [{"id": item.id} for item in (broken, old, nurse, good)] + [None, None]
    reasons = drop_reasons(raw_jobs, [old, nurse, good], [nurse, good], [good], 45)
    assert reasons == {
        "b": "malformed",
        "None": "malformed",
        "o": "older than 45 days",
        "n": "irrelevant title",
        "g": "duplicate",
    }


def test_drop_counts():
    reasons = ["malformed"] * 2 + ["duplicate"] * 2 + ["irrelevant title"] * 3 + ["older than 60 days"]
    assert drop_counts(dict(enumerate(reasons))) == [
        "3 irrelevant titles", "2 duplicates", "2 malformed", "1 older than 60 days"
    ]
    assert drop_counts({}) == []
