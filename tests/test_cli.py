import json

import pytest

from src import cli
from src.clarity import ClarityCheck
from src.graph import build_graph
from src.state import HiringRequest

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


def test_run_clarification_resumes_and_stops_before_planning(monkeypatch, mock_llm):
    mock_llm(UNCLEAR, CLEAR)
    answer_with(monkeypatch, "Civil", "All of Texas")
    state = cli.run_clarification(build_graph(), "Engineer, Texas")
    assert state["clarification_answers"] == ["Civil", "All of Texas"]
    assert state["request"] == CLEAR.request
    assert "search_plan" not in state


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
