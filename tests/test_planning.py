import pytest
from pydantic import ValidationError

from src.planning import (
    BroadenDraft,
    PlanDraft,
    PlanEdit,
    add_titles,
    apply_edit,
    broaden_messages,
    build_plan,
    describe_changes,
    edit_messages,
    move_request,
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


@pytest.mark.parametrize("days, expected", [(1, 1), (60, 60), (90, 90)])
def test_build_plan_uses_the_requested_age_limit(days, expected):
    plan, assumptions = build_plan(HiringRequest(country="in", max_days_old=days), draft())
    assert (plan.max_days_old, assumptions) == (expected, [])


@pytest.mark.parametrize("days", [0, 365])
def test_build_plan_rejects_an_impossible_age_limit(days):
    plan, assumptions = build_plan(HiringRequest(country="in", max_days_old=days), draft())
    assert plan.max_days_old == 30
    assert assumptions == [
        f"assumption: max_days_old must be 1 to 90, not {days}; searching 30 days"
    ]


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


def test_widen_plan_keeps_a_longer_approved_period():
    plan = PLAN.model_copy(update={"max_days_old": 90})
    assert widen_plan(plan, None).max_days_old == 90


def edit(**changes):
    """Return an edit that repeats PLAN except for the given changes."""
    return PlanEdit(**(PLAN.model_dump() | changes))


def test_apply_edit_changes_the_plan_and_tidies_the_titles():
    titles = ["data analyst", " bi analyst ", "BI Analyst", " "]
    plan, problems = apply_edit(PLAN, edit(title_variants=titles, where=" "), "add BI analyst")
    assert problems == []
    assert plan == SearchPlan(title_variants=["data analyst", "bi analyst"], country="in")


@pytest.mark.parametrize(
    "changes, problem",
    [
        ({"title_variants": []}, "the number of titles must be 1 to 5, not 0"),
        ({"title_variants": ["a"]}, None),
        ({"title_variants": list("abcde")}, None),
        ({"title_variants": list("abcdef")}, "the number of titles must be 1 to 5, not 6"),
        ({"max_days_old": 0}, "max_days_old must be 1 to 90, not 0"),
        ({"max_days_old": 1}, None),
        ({"max_days_old": 90}, None),
        ({"max_days_old": 91}, "max_days_old must be 1 to 90, not 91"),
        ({"target_count": 9}, "target_count must be 10 to 200, not 9"),
        ({"target_count": 10}, None),
        ({"target_count": 200}, None),
        ({"target_count": 201}, "target_count must be 10 to 200, not 201"),
    ],
)
def test_apply_edit_checks_the_limits(changes, problem):
    plan, problems = apply_edit(PLAN, edit(**changes), "x")
    assert problems == ([problem] if problem else [])
    assert (plan == PLAN) == bool(problem)


def test_apply_edit_is_all_or_nothing():
    changes = {"title_variants": ["bi analyst"], "max_days_old": 365, "target_count": 1}
    plan, problems = apply_edit(PLAN, edit(**changes), "x")
    assert plan == PLAN
    assert len(problems) == 2


@pytest.mark.parametrize(
    "country, quote, text, problem",
    [
        ("UK", "in  london", "Search in London", None),
        ("gb", None, "use 60 days", "the country would change to 'gb', which was not asked for"),
        ("gb", " ", "use 60 days", "the country would change to 'gb', which was not asked for"),
        ("gb", "the UK", "use 60 days", "the country would change to 'gb', which was not asked for"),
        ("ae", "Dubai", "try Dubai", "Adzuna has no data for country 'ae'"),
        ("India", None, "x", "country must be a two-letter ISO code, got 'India'"),
    ],
)
def test_apply_edit_changes_the_country_only_if_asked(country, quote, text, problem):
    changed = edit(country=country, country_quote=quote, where=None)
    plan, problems = apply_edit(PLAN, changed, text)
    assert problems == ([problem] if problem else [])
    assert plan.country == ("in" if problem else "gb")


def test_apply_edit_without_a_country_keeps_it():
    # Also for a country Adzuna lacks: the user did not choose it in this edit.
    plan = PLAN.model_copy(update={"country": "ae"})
    assert apply_edit(plan, edit(country=None), "x") == (plan, [])


def test_describe_changes():
    new = PLAN.model_copy(
        update={"title_variants": ["data analyst", "bi analyst"], "where": None, "max_days_old": 60}
    )
    assert describe_changes(PLAN, new) == (
        "title_variants: data analyst → data analyst, bi analyst; "
        "where: Bangalore → the whole country; max_days_old: 30 → 60"
    )
    assert describe_changes(PLAN, PLAN) == ""


def test_move_request_follows_an_edited_place():
    request = HiringRequest(role="Data Analyst", location="Bengaluru")
    longer = PLAN.model_copy(update={"max_days_old": 60})
    assert move_request(request, PLAN, longer) == request
    moved = PLAN.model_copy(update={"where": "London", "country": "gb"})
    assert move_request(request, PLAN, moved) == HiringRequest(
        role="Data Analyst", location="London", country="gb"
    )


def test_edit_messages_contain_plan_and_changes():
    text = edit_messages(PLAN, "use 60 days")[-1].content
    assert PLAN.model_dump_json() in text and "Changes: use 60 days" in text
