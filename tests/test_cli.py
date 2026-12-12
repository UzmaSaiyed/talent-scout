import json

import pytest

from src import cli
from src.clarity import ClarityCheck
from src.graph import build_graph
from src.state import HiringRequest, Posting
from tests.conftest import FIXTURE_ARGS, search_reply

CLEAR = ClarityCheck(
    is_clear=True, reasons=["ok"], request=HiringRequest(role="Civil Engineer", location="Texas")
)
UNCLEAR = ClarityCheck(
    is_clear=False,
    questions=["Which discipline?", "Which city?"],
    reasons=["too broad"],
    request=HiringRequest(role="Engineer"),
)


def answer_with(monkeypatch, *answers):
    """Make input() return these answers in order; any extra call fails."""
    remaining = iter(answers)
    monkeypatch.setattr("builtins.input", lambda prompt: next(remaining))


def printed_request(output):
    """Parse the JSON that follows the "Final request:" heading."""
    return json.JSONDecoder().raw_decode(output.split("Final request:\n")[1])[0]


def test_ask_user_returns_answers_in_order(monkeypatch):
    answer_with(monkeypatch, "Civil", "Austin")
    assert cli.ask_user(["Which discipline?", "Which city?"]) == ["Civil", "Austin"]


def test_run_agent_resumes_and_stops_before_analysis(monkeypatch, mock_llm):
    mock_llm(UNCLEAR, CLEAR)
    answer_with(monkeypatch, "Civil", "All of Texas")
    state = cli.run_agent(build_graph(), "Engineer, Texas")
    assert state["clarification_answers"] == ["Civil", "All of Texas"]
    assert state["request"] == CLEAR.request
    assert state["fetch_attempts"] == 2
    assert "analysis" not in state


def test_main_prints_request_without_asking(monkeypatch, mock_llm, capsys):
    mock_llm(CLEAR)
    answer_with(monkeypatch)
    assert cli.main(["Civil Engineer, Texas"]) == 0
    output = capsys.readouterr().out
    assert printed_request(output)["role"] == "Civil Engineer"
    assert "assumption:" not in output


def test_main_shows_assumption_after_two_vague_rounds(monkeypatch, mock_llm, capsys):
    mock_llm(UNCLEAR, UNCLEAR, UNCLEAR)
    answer_with(monkeypatch, "dunno", "dunno", "dunno", "dunno")
    assert cli.main(["Engineer"]) == 0
    output = capsys.readouterr().out
    assert printed_request(output)["role"] == "Engineer"
    assert "assumption:" in output


@pytest.mark.parametrize("error", [KeyboardInterrupt, EOFError])
def test_main_exits_cleanly_when_cancelled(monkeypatch, mock_llm, capsys, error):
    def cancel(prompt):
        raise error

    mock_llm(UNCLEAR)
    monkeypatch.setattr("builtins.input", cancel)
    assert cli.main(["Engineer"]) == 1
    assert "Cancelled" in capsys.readouterr().out


def test_main_prints_search_report(mock_llm, capsys):
    mock_llm(CLEAR, searches=[search_reply(FIXTURE_ARGS)])
    assert cli.main(["Data Analyst, Bangalore"]) == 0
    output = capsys.readouterr().out
    assert "\nSearch plan:\n" in output and '"max_days_old": 30' in output
    assert (
        "- [attempt 1] search_jobs(what='Data Analyst', where='Bangalore', country='in', "
        "max_days_old=30) -> fixture, 50 results"
    ) in output
    assert "Fetch attempts: 1\n" in output
    assert "before dedupe and relevance filter: 50\nPostings after: 44\n" in output
    assert (
        "- Data Analyst | Rentomojo | salary: 800,000–1,000,000 | salary_is_predicted: False"
    ) in output
    assert output.count("salary_is_predicted:") == 5
    assert "Problems" not in output
    assert "Run notes" not in output


def test_main_shows_widened_plan_and_problems(mock_llm, capsys):
    mock_llm(CLEAR, searches=[search_reply(FIXTURE_ARGS | {"what": "unsaved"})])
    cli.main(["Data Analyst, Bangalore"])
    output = capsys.readouterr().out
    assert "Search plan (widened after attempt 1):" in output
    assert "max_days_old=30) -> failed" in output
    assert "Fetch attempts: 2\n" in output
    assert "First 5 postings:\n- none" in output
    assert "Problems:\n" in output and "offline mode is on" in output


def test_main_verbose_prints_run_notes(mock_llm, capsys):
    mock_llm(CLEAR, searches=[search_reply(FIXTURE_ARGS)])
    cli.main(["Data Analyst, Bangalore", "--verbose"])
    notes = capsys.readouterr().out.split("Run notes:\n")[1]
    assert "- intake: request received" in notes
    assert "- fetch_postings: attempt 1:" in notes


@pytest.mark.parametrize(
    "low, high, expected",
    [
        (800000, 1000000.0, "800,000–1,000,000"),
        (800000, None, "800,000–?"),
        (None, 5, "?–5"),
        (None, None, "not given"),
    ],
)
def test_format_salary(low, high, expected):
    assert cli.format_salary(low, high) == expected


def test_format_posting_without_company_and_with_predicted_salary():
    posting = Posting(
        id="1",
        title="Analyst",
        created="2026-11-06T08:53:55Z",
        salary_min=10,
        salary_max=20,
        salary_is_predicted=True,
        description="SQL",
        redirect_url="https://example.com/1",
    )
    assert cli.format_posting(posting) == (
        "Analyst | unknown company | salary: 10–20 | salary_is_predicted: True"
    )
