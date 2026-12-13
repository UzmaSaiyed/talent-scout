import json
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from src import cli
from src.clarity import ClarityCheck
from src.graph import build_graph
from src.planning import PlanEdit
from src.state import HiringRequest, Posting
from src.stats import NO_DOMINANT_EMPLOYER, recency, salary_summary
from tests.conftest import (
    DEFAULT_DRAFT,
    FIXTURE_ARGS,
    NOW,
    cache_jobs,
    make_recent,
    search_reply,
    skills_llm,
)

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


def test_run_agent_resumes_and_finishes_the_brief(monkeypatch, mock_llm):
    mock_llm(UNCLEAR, CLEAR)
    answer_with(monkeypatch, "Civil", "All of Texas")
    state = cli.run_agent(build_graph(), "Engineer, Texas", auto_approve=True)
    assert state["clarification_answers"] == ["Civil", "All of Texas"]
    assert state["request"] == CLEAR.request
    assert state["fetch_attempts"] == 3
    assert state["stats"]["demand"]["sample_size"] == 0
    assert state["brief"]["run_notes"]["answers_given"] == ["Civil", "All of Texas"]


def test_main_prints_request_without_asking(monkeypatch, mock_llm, capsys):
    mock_llm(CLEAR)
    answer_with(monkeypatch)
    assert cli.main(["Civil Engineer, Texas", "--auto-approve"]) == 0
    output = capsys.readouterr().out
    assert printed_request(output)["role"] == "Civil Engineer"
    assert "assumption:" not in output


def test_main_shows_assumption_after_two_vague_rounds(monkeypatch, mock_llm, capsys):
    mock_llm(UNCLEAR, UNCLEAR, UNCLEAR)
    answer_with(monkeypatch, "dunno", "dunno", "dunno", "dunno")
    assert cli.main(["Engineer", "--auto-approve"]) == 0
    output = capsys.readouterr().out
    assert printed_request(output)["role"] == "Engineer"
    assert "assumption:" in output


def test_main_shows_a_fatal_error_on_one_line(mock_llm, capsys):
    mock_llm(RuntimeError("both models\nare down"))
    assert cli.main(["Engineer"]) == 1
    assert capsys.readouterr().out == "\nRun failed: RuntimeError: both models are down\n"


def test_main_shows_a_fatal_error_in_full_if_verbose(mock_llm):
    mock_llm(RuntimeError("down"))
    with pytest.raises(RuntimeError, match="down"):
        cli.main(["Engineer", "--verbose"])


@pytest.mark.parametrize("error", [KeyboardInterrupt, EOFError])
def test_main_exits_cleanly_when_cancelled(monkeypatch, mock_llm, capsys, error):
    def cancel(prompt):
        raise error

    mock_llm(UNCLEAR)
    monkeypatch.setattr("builtins.input", cancel)
    assert cli.main(["Engineer", "--auto-approve"]) == 1
    assert "Cancelled" in capsys.readouterr().out


def test_main_prints_search_report(mock_llm, adzuna_response, capsys):
    cache_jobs(FIXTURE_ARGS, make_recent(adzuna_response["results"]))
    mock_llm(CLEAR, searches=[search_reply(FIXTURE_ARGS)])
    assert cli.main(["Data Analyst, Bangalore", "--auto-approve"]) == 0
    output = capsys.readouterr().out
    assert "\nSearch plan:\n" in output and '"max_days_old": 30' in output
    assert (
        "- [attempt 1] search_jobs(what='Data Analyst', where='Bangalore', country='in', "
        "max_days_old=30) -> cache, 50 results"
    ) in output
    assert "Fetch attempts: 1\n" in output
    assert "before age filter, relevance filter and dedupe: 50\nPostings after: 44\n" in output
    assert (
        "- Data Analyst | Rentomojo | salary: 800,000–1,000,000 | salary_is_predicted: False"
    ) in output
    assert output.count("salary_is_predicted:") == 5
    assert "\nProblems:\n" not in output
    assert "\nRun notes:\n" not in output


def test_main_prints_stats_after_postings(mock_llm, adzuna_response, capsys):
    cache_jobs(FIXTURE_ARGS, make_recent(adzuna_response["results"]), total=632)
    mock_llm(CLEAR, searches=[search_reply(FIXTURE_ARGS)])
    cli.main(["Data Analyst, Bangalore", "--auto-approve"])
    stats = capsys.readouterr().out.split("First 5 postings:\n")[1]
    assert "Market total on Adzuna: 632 (largest search: what='Data Analyst', " in stats
    assert (
        "Salary (annual):\n- median: INR 850,000\n- p25: INR 612,500\n- p75: INR 1,300,000\n"
        "- n_with_salary: 18\n- disclosure_share: 52%\n- excluded (zero or missing end): 5\n"
    ) in stats
    assert "- newest: 2026-12-12\n- oldest: 2026-11-13\n" in stats
    assert "Top 5 employers:\n- no dominant employer (none has more than 1 posting)\n" in stats
    assert "- salary: Medium (18 usable salaries, fewer than the 30 needed for High; " in stats
    assert "- disclosure_share: High (44 postings, enough for High; " in stats


def test_main_prints_top_skills(mock_llm, adzuna_response, capsys):
    cache_jobs(FIXTURE_ARGS, make_recent(adzuna_response["results"]))
    mock_llm(CLEAR, searches=[search_reply(FIXTURE_ARGS)])
    cli.main(["Data Analyst, Bangalore", "--auto-approve"])
    assert (
        "Top skills (from 44 of 44 postings):\n"
        "- SQL: 44 (100%) | Medium (44 postings, enough for High; 95% Wilson interval is "
    ) in (output := capsys.readouterr().out)
    assert "; capped at Medium)\nNote: descriptions are truncated, so shares are a lower bound.\n" in (
        output
    )


def test_main_prints_the_brief_and_its_folder(mock_llm, adzuna_response, output_dir, capsys):
    cache_jobs(FIXTURE_ARGS, make_recent(adzuna_response["results"]))
    mock_llm(CLEAR, searches=[search_reply(FIXTURE_ARGS)])
    cli.main(["Civil Engineer, Texas", "--auto-approve"])
    output = capsys.readouterr().out
    folder = output_dir / "civil-engineer-texas"
    assert (folder / "brief.md").read_text(encoding="utf-8") in output
    assert f"Brief saved to {folder}\n" in output


def test_main_saves_a_sample_only_when_asked(mock_llm, output_dir, samples_dir, capsys):
    mock_llm(CLEAR)
    args = ["Civil Engineer, Texas", "--auto-approve", "--save-sample", "My-sample_1"]
    assert cli.main(args) == 0
    folder = samples_dir / "My-sample_1"
    assert (folder / "brief.json").exists() and (folder / "brief.md").exists()
    assert f"Brief saved to {folder}\n" in capsys.readouterr().out
    assert not output_dir.exists()


@pytest.mark.parametrize("name", ["", "../x", "a/b", "a\\b", "C:x", "..", "a\n"])
def test_main_rejects_an_unsafe_sample_name(mock_llm, capsys, name):
    clarity = mock_llm(CLEAR)
    with pytest.raises(SystemExit):
        cli.main(["Civil Engineer, Texas", "--auto-approve", "--save-sample", name])
    assert "use only letters, digits, hyphens and underscores" in capsys.readouterr().err
    clarity.invoke.assert_not_called()


def test_main_saves_preferences_for_the_given_user(mock_llm, capsys):
    request = CLEAR.request.model_copy(update={"currency": "USD"})
    mock_llm(CLEAR.model_copy(update={"request": request}))
    args = ["Civil Engineer, Texas, in USD", "--auto-approve", "--verbose", "--user", "ana"]
    assert cli.main(args) == 0
    assert "- saved preference: currency=USD\n" in capsys.readouterr().out


def run_process(folder, request, user):
    """Run the command line in a new process, and return what it printed."""
    command = [sys.executable, "-X", "utf8", "-m", "tests.cli_process", str(folder), request]
    result = subprocess.run(
        [*command, "--auto-approve", "--verbose", "--user", user],
        cwd=Path(__file__).parent.parent,
        capture_output=True,
        encoding="utf-8",
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_preferences_are_kept_between_processes_for_the_same_user(tmp_path):
    first = run_process(tmp_path, "Data Analyst, Bangalore, in USD", "uzma")
    assert "- saved preference: currency=USD\n" in first
    assert "- Saved preferences:\n  - saved: currency=USD\n" in first

    second = run_process(tmp_path, "Data Analyst, Bangalore", "uzma")
    assert printed_request(second)["currency"] == "USD"
    assert "- used saved preference: currency=USD\n" in second
    assert "- Saved preferences:\n  - used: currency=USD\n" in second

    other = run_process(tmp_path, "Data Analyst, Bangalore", "other")
    assert printed_request(other)["currency"] is None
    assert "saved preference: " not in other
    assert "- Saved preferences: none\n" in other


def test_main_shows_a_saved_preference_without_verbose(mock_llm, capsys):
    request = CLEAR.request.model_copy(update={"currency": "USD"})
    mock_llm(CLEAR.model_copy(update={"request": request}))
    cli.main(["Civil Engineer, Texas, in USD", "--auto-approve", "--user", "ana"])
    assert "- Saved preferences:\n  - saved: currency=USD\n" in capsys.readouterr().out


def test_main_rejects_an_invalid_user(mock_llm, capsys):
    clarity = mock_llm(CLEAR)
    with pytest.raises(SystemExit):
        cli.main(["Civil Engineer, Texas", "--user", "ana@example.com"])
    assert "use 1 to 64 letters" in capsys.readouterr().err
    clarity.invoke.assert_not_called()


def test_parse_user_id_returns_a_valid_id():
    assert cli.parse_user_id("demo-user") == "demo-user"


def test_parse_sample_name_returns_a_valid_name():
    assert cli.parse_sample_name("clear_data-analyst2") == "clear_data-analyst2"


def test_print_brief_without_a_saved_file(capsys):
    cli.print_brief({"brief": DEFAULT_DRAFT.model_dump(), "brief_path": None})
    output = capsys.readouterr().out
    assert "# Market brief: Wizard" in output
    assert "saved to" not in output


def test_main_shows_a_skipped_batch(mock_llm, adzuna_response, capsys):
    cache_jobs(FIXTURE_ARGS, make_recent(adzuna_response["results"]))
    failing = skills_llm(lambda posting: 1 / 0)
    mock_llm(CLEAR, searches=[search_reply(FIXTURE_ARGS)], extractor=failing)
    assert cli.main(["Data Analyst, Bangalore", "--auto-approve"]) == 0
    output = capsys.readouterr().out
    assert "Top skills (from 0 of 44 postings):\n- none" in output
    problems = output.split("Problems:\n")[1]
    assert "batch 1: " in problems and "skipped 44 postings" in problems


def test_format_skill():
    item = {"skill": "sql", "label": "SQL", "count": 3, "share": 0.25, "confidence": "Medium"}
    item["confidence_reason"] = "why"
    assert cli.format_skill(item) == "SQL: 3 (25%) | Medium (why)"


def test_main_prints_stats_without_postings(mock_llm, capsys):
    mock_llm(CLEAR)
    assert cli.main(["Data Analyst, Bangalore", "--auto-approve"]) == 0
    output = capsys.readouterr().out
    assert "Market total on Adzuna: unknown" in output
    assert "- median: not enough data" in output
    assert "- disclosure_share: unknown" in output
    assert "- last 7 days: 0\n" in output and "- newest: none" in output
    assert "Top 5 employers:\n- none" in output
    assert "- salary: Low (0 usable salaries" in output


def test_print_stats_shows_recency_windows(capsys):
    postings = [Posting(id="1", title="A", created=NOW, description="", redirect_url="x")]
    salary = salary_summary(postings, "USD") | {
        "currency": "USD",
        "confidence": "Low",
        "confidence_reason": "a",
        "disclosure_confidence": "Low",
        "disclosure_confidence_reason": "b",
    }
    cli.print_stats(
        {
            "demand": {"market_total_count": None, "search": None, "sample_size": 1},
            "salary": salary,
            "recency": recency(postings, NOW + timedelta(days=10)),
            "top_employers": [{"company": "Acme", "count": 1}],
        }
    )
    output = capsys.readouterr().out
    assert "- last 7 days: 0\n- last 14 days: 1\n- last 30 days: 1\n" in output
    assert "- Acme: 1" in output
    assert "- salary: Low (a)\n- disclosure_share: Low (b)" in output


@pytest.mark.parametrize(
    "top, expected",
    [
        (NO_DOMINANT_EMPLOYER, ["no dominant employer (none has more than 1 posting)"]),
        ([{"company": "Acme", "count": 2}], ["Acme: 2"]),
        ([], []),
    ],
)
def test_format_employers(top, expected):
    assert cli.format_employers(top) == expected


@pytest.mark.parametrize(
    "value, currency, expected", [(1234.4, "USD", "USD 1,234"), (None, None, "not enough data")]
)
def test_format_amount(value, currency, expected):
    assert cli.format_amount(value, currency) == expected


def test_main_shows_widened_plan_and_problems(mock_llm, capsys):
    mock_llm(CLEAR, searches=[search_reply(FIXTURE_ARGS | {"where": "unsaved"})])
    cli.main(["Data Analyst, Bangalore", "--auto-approve"])
    output = capsys.readouterr().out
    assert "Search plan (widened 2 times):" in output
    assert "max_days_old=30) -> failed" in output
    assert "Fetch attempts: 3\n" in output
    assert "First 5 postings:\n- none" in output
    assert "Problems:\n" in output and "offline mode is on" in output


def test_main_says_when_the_plan_was_widened_once(mock_llm, adzuna_response, capsys):
    cache_jobs(FIXTURE_ARGS, make_recent(adzuna_response["results"]))
    mock_llm(CLEAR, searches=[*[AIMessage("done")] * 3, search_reply(FIXTURE_ARGS)])
    cli.main(["Data Analyst, Bangalore", "--auto-approve"])
    assert "Search plan (widened 1 time):" in capsys.readouterr().out


def test_main_verbose_prints_run_notes(mock_llm, capsys):
    mock_llm(CLEAR, searches=[search_reply(FIXTURE_ARGS)])
    cli.main(["Data Analyst, Bangalore", "--verbose", "--auto-approve"])
    notes = capsys.readouterr().out.split("Run notes:\n")[1]
    assert "- intake: request received" in notes
    assert "- fetch_postings: attempt 1:" in notes
    assert "- fetch_postings: API calls: 0 in attempt 1, 0 in this run" in notes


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


PLAN = {
    "title_variants": ["data analyst", "bi analyst"],
    "country": "in",
    "where": None,
    "max_days_old": 30,
    "target_count": 40,
}


def test_ask_plan_lists_the_plan_and_returns_the_reply(monkeypatch, capsys):
    prompts = []
    monkeypatch.setattr("builtins.input", lambda prompt: prompts.append(prompt) or "use 60 days")
    assert cli.ask_plan({"plan": PLAN, "message": "Approve?"}) == "use 60 days"
    assert capsys.readouterr().out == (
        "\nProposed search plan:\n"
        "- Job titles, in search order: data analyst, bi analyst\n"
        "- Country: IN\n"
        "- Place: the whole country\n"
        "- Maximum age of postings: 30 days\n"
        "- Postings wanted: 40\n"
    )
    assert prompts == ["\nApprove? (Enter = approve)\n  > "]


def test_main_asks_questions_and_then_for_approval(monkeypatch, mock_llm, capsys):
    mock_llm(UNCLEAR, CLEAR, edits=[PlanEdit(**(PLAN | {"max_days_old": 45}))])
    answer_with(monkeypatch, "Civil", "Austin", "use 45 days", "")
    assert cli.main(["Engineer, Texas"]) == 0
    output = capsys.readouterr().out
    assert output.count("Proposed search plan:") == 2
    assert "- Maximum age of postings: 45 days\n" in output
    assert "- Plan review:\n  - edit 1 'use 45 days': applied (" in output
    assert "  - plan approved by the user\n" in output


def test_main_auto_approve_does_not_show_the_plan(monkeypatch, mock_llm, capsys):
    mock_llm(CLEAR)
    answer_with(monkeypatch)
    assert cli.main(["Civil Engineer, Texas", "--auto-approve"]) == 0
    output = capsys.readouterr().out
    assert "Proposed search plan:" not in output
    assert "auto-approved: plan approval is switched off" in output
