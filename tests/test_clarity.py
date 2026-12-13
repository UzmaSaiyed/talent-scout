import pytest
from pydantic import ValidationError

from src.clarity import SYSTEM_PROMPT, ClarityCheck, build_messages, merge_requests
from src.state import HiringRequest


@pytest.mark.parametrize("is_clear, count", [(False, 0), (False, 4), (True, 4)])
def test_clarity_check_rejects_wrong_number_of_questions(is_clear, count):
    with pytest.raises(ValidationError):
        ClarityCheck(
            is_clear=is_clear, questions=["?"] * count, reasons=[], request=HiringRequest()
        )


@pytest.mark.parametrize("is_clear, count", [(True, 0), (False, 1), (False, 3)])
def test_clarity_check_accepts_valid_number_of_questions(is_clear, count):
    ClarityCheck(is_clear=is_clear, questions=["?"] * count, reasons=[], request=HiringRequest())


def test_build_messages_has_examples_and_all_context():
    system, human = build_messages(
        {
            "raw_request": "Engineer, Austin",
            "request": HiringRequest(role="Engineer"),
            "clarification_questions": ["Which discipline?", "Seniority?"],
            "clarification_answers": ["Civil", " "],
        }
    )
    assert "Engineer, Texas" in system.content
    assert "Data Analyst, Bangalore" in system.content
    assert "Request: Engineer, Austin" in human.content
    assert '{"role":"Engineer"}' in human.content
    assert "Question: Which discipline?\nAnswer: Civil" in human.content
    assert "Question: Seniority?\nAnswer: (no answer)" in human.content


def test_prompt_covers_vague_answers():
    for text in ('"texas city"', '"any"', '"not sure"', "one sharper follow-up"):
        assert text in SYSTEM_PROMPT
    assert "Which city: Houston, Dallas, Austin, or all of Texas?" in SYSTEM_PROMPT


def test_merge_requests_keeps_known_country():
    known = HiringRequest(location="Texas", country="us")
    merged = merge_requests(known, HiringRequest(location="Houston"))
    assert merged == HiringRequest(location="Houston", country="us")


def test_merge_requests_updates_without_erasing():
    known = HiringRequest(role="Engineer", location="Texas", remote=True)
    new = HiringRequest(role="Civil Engineer", remote=False)
    merged = merge_requests(known, new)
    assert merged == HiringRequest(role="Civil Engineer", location="Texas", remote=False)


def test_prompt_covers_preferences():
    for text in ("in USD, last 60 days", '"max_days_old": 60', "default_country: null"):
        assert text in SYSTEM_PROMPT


def test_unusable_default_country_does_not_fail_the_check():
    check = ClarityCheck(
        is_clear=True, reasons=[], request=HiringRequest(), default_country="India"
    )
    assert check.default_country == "India"
