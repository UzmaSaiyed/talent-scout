import pytest
from pydantic import ValidationError

from src.planning import (
    BroadenDraft,
    PlanDraft,
    add_titles,
    broaden_messages,
    build_plan,
    plan_messages,
    widen_plan,
    widen_where,
)
from src.state import HiringRequest, SearchPlan

PLAN = SearchPlan(title_variants=["data analyst"], country="in", where="Bangalore")


def draft(**changes):
    return PlanDraft(**({"title_variants": ["data analyst", "bi analyst"]} | changes))


@pytest.mark.parametrize("count", [1, 5])
def test_plan_draft_rejects_wrong_number_of_titles(count):
    with pytest.raises(ValidationError):
        draft(title_variants=["x"] * count)


def test_plan_draft_normalises_country():
    assert draft(country="UK").country == "gb"


def test_build_plan_uses_fixed_limits():
    plan, assumptions = build_plan(HiringRequest(country="in"), draft(where="Bangalore"))
    assert plan == SearchPlan(
        title_variants=["data analyst", "bi analyst"],
        country="in",
        where="Bangalore",
        max_days_old=30,
        target_count=40,
    )
    assert assumptions == []


@pytest.mark.parametrize(
    "known, guessed, expected, assumed",
    [("us", "in", "us", 0), (None, "gb", "gb", 0), (None, None, "in", 1)],
)
def test_build_plan_country(known, guessed, expected, assumed):
    plan, assumptions = build_plan(HiringRequest(country=known), draft(country=guessed))
    assert plan.country == expected
    assert len(assumptions) == assumed
    assert all(text.startswith("assumption:") for text in assumptions)


def test_build_plan_treats_empty_where_as_whole_country():
    assert build_plan(HiringRequest(), draft(where=""))[0].where is None


def test_add_titles_skips_repeats_and_blanks():
    extra = ["Data Analyst", " bi analyst ", "BI Analyst", " "]
    assert add_titles(["data analyst"], extra) == ["data analyst", "bi analyst"]


@pytest.mark.parametrize(
    "current, suggested, expected",
    [
        ("Bangalore", "Karnataka", "Karnataka"),
        ("Bangalore", None, None),
        ("Bangalore", "", None),
        ("Bangalore", " bangalore", None),  # same place, so go wider
        (None, "Karnataka", None),  # must not narrow a country-wide search
    ],
)
def test_widen_where(current, suggested, expected):
    assert widen_where(current, suggested) == expected


def test_widen_plan():
    wider = widen_plan(PLAN, BroadenDraft(extra_titles=["bi analyst"], where="Karnataka"))
    assert wider.title_variants == ["data analyst", "bi analyst"]
    assert (wider.where, wider.country, wider.max_days_old) == ("Karnataka", "in", 60)
    assert wider.target_count == PLAN.target_count


def test_widen_plan_without_draft_searches_whole_country():
    wider = widen_plan(PLAN, None)
    assert (wider.title_variants, wider.where, wider.max_days_old) == (["data analyst"], None, 60)


def test_messages_contain_request_and_plan():
    assert '"role":"Nurse"' in plan_messages(HiringRequest(role="Nurse"))[-1].content
    text = broaden_messages(PLAN, 7)[-1].content
    assert "Bangalore" in text and "Postings found: 7" in text
