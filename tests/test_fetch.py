import pytest
from langchain_core.messages import AIMessage

from src.fetch import (
    dedupe,
    filter_relevant,
    keywords,
    parse_posting,
    parse_postings,
    run_searches,
)
from src.state import SearchPlan
from src.tools import search_jobs
from tests.conftest import FIXTURE_ARGS, search_reply, tool_llm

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


def test_filter_relevant(posting):
    titles = ["Senior Analyst", "Reporting Analysts", "Senior Nurse", "Sales Lead"]
    postings = [posting.model_copy(update={"title": title}) for title in titles]
    kept = filter_relevant(postings, ["Senior Data Analyst", "Report Writer"])
    assert [item.title for item in kept] == ["Senior Analyst", "Reporting Analysts"]


def test_filter_relevant_keeps_all_without_keywords(posting):
    assert filter_relevant([posting], ["Senior"]) == [posting]


def test_run_searches_executes_calls_and_replies_to_model():
    llm = tool_llm(search_reply(FIXTURE_ARGS))
    results = run_searches(llm, PLAN)
    llm.bind_tools.assert_called_once_with([search_jobs])
    assert len(results.raw_jobs) == 50
    assert len(results.notes) == 1 and "50 postings" in results.notes[0]
    assert results.errors == []
    reply = llm.bind_tools.return_value.invoke.call_args.args[0][-1]
    assert reply.tool_call_id == "call-1"
    # The model gets the summary, not the postings themselves.
    assert len(reply.content) < 200


def test_run_searches_reports_error_to_model_and_continues():
    failing = FIXTURE_ARGS | {"what": "nurse"}
    results = run_searches(tool_llm(search_reply(failing), search_reply(FIXTURE_ARGS)), PLAN)
    assert len(results.raw_jobs) == 50
    assert len(results.notes) == 2
    assert results.calls == [
        {
            "name": "search_jobs",
            "args": failing,
            "source": None,
            "result_count": 0,
            "total_count": None,
        },
        {
            "name": "search_jobs",
            "args": FIXTURE_ARGS,
            "source": "fixture",
            "result_count": 50,
            "total_count": 632,
        },
    ]
    assert len(results.errors) == 1 and "offline mode" in results.errors[0]


@pytest.mark.parametrize(
    "replies", [[search_reply(*[FIXTURE_ARGS] * 6)], [search_reply(*[FIXTURE_ARGS] * 3)] * 2]
)
def test_run_searches_stops_at_four_calls(replies):
    results = run_searches(tool_llm(*replies), PLAN)
    assert len(results.raw_jobs) == 4 * 50
    assert "call limit reached, 2 calls skipped" in results.notes


def test_run_searches_counts_bad_calls_towards_limit():
    unknown = AIMessage("", tool_calls=[{"name": "google", "args": {}, "id": "1"}])
    llm = tool_llm(*[unknown] * 10)
    results = run_searches(llm, PLAN)
    assert llm.bind_tools.return_value.invoke.call_count == 4
    assert len(results.errors) == 4 and "no tool named 'google'" in results.errors[0]


def test_run_searches_keeps_results_when_llm_fails():
    results = run_searches(tool_llm(search_reply(FIXTURE_ARGS), RuntimeError("secret")), PLAN)
    assert len(results.raw_jobs) == 50
    assert results.errors == ["the LLM call failed (RuntimeError)"]


def test_run_searches_records_when_model_makes_no_calls():
    assert run_searches(tool_llm(), PLAN).errors == ["the model made no search calls"]
