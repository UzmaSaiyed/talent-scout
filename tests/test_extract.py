import json
from unittest.mock import Mock

import pytest
from google.genai.errors import ServerError
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser

from src.extract import (
    BatchSkills,
    PostingSkills,
    ask,
    check_ids,
    extract_batch,
    extract_messages,
    retry_message,
)
from src.llm import DailyQuotaError
from src.state import Posting

POSTINGS = [
    Posting(
        id=number,
        title=f"Analyst {number}",
        created="2026-12-01T00:00:00Z",
        description="SQL and Pyt…",
        redirect_url="x",
    )
    for number in (1, 2)
]


def answer(*ids):
    """Build an answer that covers these posting IDs."""
    items = [PostingSkills(posting_id=i, skills=["SQL"], seniority="mid") for i in ids]
    return BatchSkills(postings=items)


def model(*replies):
    """Return a model that gives these answers, or raises these errors, in order."""
    llm = Mock(model="backup-model")
    llm.with_structured_output.return_value.invoke.side_effect = replies
    return llm


def prompts(llm):
    """Return the messages of every call made to a model."""
    calls = llm.with_structured_output.return_value.invoke.call_args_list
    return [call.args[0] for call in calls]


def parser_error():
    """Return the error LangChain raises when the answer does not fit the schema."""
    bad = {"postings": [{"posting_id": "1", "skills": ["SQL"], "seniority": "wizard"}]}
    with pytest.raises(OutputParserException) as caught:
        PydanticOutputParser(pydantic_object=BatchSkills).parse(json.dumps(bad))
    return caught.value


def test_messages_hold_the_rules_and_the_postings():
    system, human = extract_messages(POSTINGS)
    assert "explicitly named" in system.content
    assert "Do not guess" in system.content
    assert "truncated" in system.content
    assert "only concrete tools, languages, platforms and methods" in system.content
    assert 'such as "AI", "API", "data"' in system.content
    assert json.loads(human.content)[0] == {
        "posting_id": "1",
        "title": "Analyst 1",
        "description": "SQL and Pyt…",
    }


@pytest.mark.parametrize(
    "ids, problem",
    [
        (["1"], r"missing posting_ids: \['2'\]"),
        (["1", "2", "3"], r"unknown posting_ids: \['3'\]"),
        (["1", "2", "2"], r"repeated posting_ids: \['2'\]"),
    ],
)
def test_check_ids_rejects_wrong_ids(ids, problem):
    with pytest.raises(OutputParserException, match=problem):
        check_ids(answer(*ids), POSTINGS)


def test_ask_requests_structured_output_and_accepts_any_order():
    llm = model(answer("2", "1"))
    assert [item.posting_id for item in ask(llm, [], POSTINGS)] == ["2", "1"]
    llm.with_structured_output.assert_called_once_with(BatchSkills)


def test_retry_message_holds_the_problem_without_the_whole_answer():
    text = retry_message(parser_error()).content
    assert "seniority" in text and "wizard" in text
    assert "from completion" not in text


def test_valid_first_answer_needs_one_call():
    main, fallback = model(answer("1", "2")), model()
    result = extract_batch(main, fallback, POSTINGS)
    assert result.items == answer("1", "2").postings
    assert result.notes == []
    assert len(prompts(main)) == 1 and prompts(fallback) == []


@pytest.mark.parametrize(
    "first, shown", [(parser_error(), "wizard"), (answer("1"), "missing posting_ids: ['2']")]
)
def test_invalid_answer_is_retried_with_the_error(first, shown):
    main, fallback = model(first, answer("1", "2")), model()
    result = extract_batch(main, fallback, POSTINGS)
    assert result.items == answer("1", "2").postings
    [note] = result.notes
    assert note.startswith("main model failed (OutputParserException: ") and "\n" not in note
    first_prompt, retry_prompt = prompts(main)
    assert retry_prompt[:-1] == first_prompt
    assert shown in retry_prompt[-1].content
    assert prompts(fallback) == []


def test_fallback_is_used_after_two_invalid_answers():
    main, fallback = model(answer("1"), answer("2")), model(answer("1", "2"))
    result = extract_batch(main, fallback, POSTINGS)
    assert result.items == answer("1", "2").postings
    assert result.notes[2:] == ["using fallback model backup-model"]
    assert "missing posting_ids: ['1']" in prompts(fallback)[0][-1].content
    # Only the latest error is sent.
    assert len(prompts(fallback)[0]) == 3


def test_failed_call_goes_straight_to_the_fallback():
    main, fallback = model(TimeoutError()), model(answer("1", "2"))
    result = extract_batch(main, fallback, POSTINGS)
    assert result.items
    assert result.notes == [
        "main model failed (TimeoutError)",
        "using fallback model backup-model",
    ]
    assert prompts(fallback) == [extract_messages(POSTINGS)]


def test_batch_without_any_valid_answer_returns_no_items():
    result = extract_batch(
        model(answer("1"), answer("1")), model(RuntimeError("down")), POSTINGS
    )
    assert result.items is None
    # LangChain adds a help link to these messages, so only their start is compared.
    missing = "(OutputParserException: missing posting_ids: ['2']"
    assert result.notes[0].startswith(f"main model failed {missing}")
    assert result.notes[1].startswith(f"main model retry failed {missing}")
    assert result.notes[2:] == [
        "using fallback model backup-model",
        "fallback failed (RuntimeError: down)",
    ]


def test_notes_hold_googles_own_message():
    error = ServerError(503, {"error": {"message": "The model is overloaded."}})
    result = extract_batch(model(error), model(answer("1", "2")), POSTINGS)
    assert result.notes[0] == "main model failed (ServerError: 503 The model is overloaded.)"


def test_daily_quota_switch_is_noted_only_once():
    main = model(DailyQuotaError("main", first=True), DailyQuotaError("main", first=False))
    fallback = model(answer("1", "2"), answer("1", "2"))
    results = [extract_batch(main, fallback, POSTINGS) for _ in range(2)]
    assert all(result.items for result in results)
    assert [result.notes for result in results] == [
        ["main model daily quota exceeded; using backup-model for this run"],
        [],
    ]
    # One call per batch: the main model gets no retry.
    assert len(prompts(main)) == 2


def test_fallback_out_of_quota_is_noted_as_a_failure():
    main = model(DailyQuotaError("main", first=False))
    result = extract_batch(main, model(DailyQuotaError("backup", first=True)), POSTINGS)
    assert result.items is None
    assert result.notes == [
        "fallback failed (DailyQuotaError: daily quota of backup exceeded)"
    ]
