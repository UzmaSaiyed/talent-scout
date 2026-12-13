import json

import pytest

from src.brief import (
    BRIEF_PROMPT,
    DEFAULT_ASSUMPTIONS,
    FILLER,
    REQUIRED,
    MarketBrief,
    Outlook,
    all_dropped_text,
    brief_messages,
    build_brief,
    choose_texts,
    choose_title,
    data_source,
    demand_text,
    describe_area,
    describe_place,
    describe_search,
    dominant_employer,
    drafted_texts,
    fill,
    fixed_texts,
    hiring_outlook,
    insight_ratings,
    job_titles,
    known_names,
    length_problem,
    list_assumptions,
    llm_text_names,
    make_run_notes,
    missing_problem,
    no_dominance_text,
    no_postings_text,
    notes_after,
    partial_pay_text,
    pay_evidence,
    pay_is_clear,
    placeholder_values,
    rate_share,
    recent_share,
    recent_text,
    required_placeholders,
    salary_band,
    share_text,
    signal_sentence,
    skew_text,
    skill_share_text,
    standard_texts,
    text_problem,
    time_window,
    top_employer,
    top_skill_text,
)
from src.skills import SHARE_CAVEAT
from src.state import HiringRequest, Posting, SearchPlan
from src.stats import NO_DOMINANT_EMPLOYER
from tests.conftest import DEFAULT_DRAFT, NOW

UNKNOWN_NUMBER = "it contained a number not found in the stats"

ALL_INSIGHTS = ["demand", "salary", "recency", "employers", "skills"]


def skill(name, share=0.5, confidence="Medium"):
    return {
        "skill": name, "label": name, "count": 20, "share": share, "confidence": confidence
    }


NOT_ENOUGH = (
    "Not enough postings to judge the market; this label is a default, not a finding."
)


def tool_call(source, results=50, used_api=None, what="data analyst"):
    """Return a search from this source; None means that it failed."""
    used_api = source == "API" if used_api is None else used_api
    return {
        "source": source, "result_count": results, "used_api": used_api, "args": {"what": what}
    }


def make_stats(total=632, sample=40, last_14=12, last_30=40, share=0.5, spread=0.4, **salary):
    """Return stats with a median of 1,000,000 and the given signals."""
    has_pay = spread is not None
    return {
        "demand": {
            "market_total_count": total,
            "search": {
                "what": "Data Analyst",
                "where": "Bangalore",
                "country": "in",
                "max_days_old": 30,
            },
            "sample_size": sample,
        },
        "salary": {
            "median": 1_000_000.0 if has_pay else None,
            "p25": 1_000_000 - 500_000 * spread if has_pay else None,
            "p75": 1_000_000 + 500_000 * spread if has_pay else None,
            "n_with_salary": 20 if has_pay else 2,
            "n_missing_end": 0,
            "n_disclosed": round((share or 0) * sample),
            "disclosure_share": share,
            "currency": "INR",
            "confidence": "Medium",
            "confidence_reason": "20 usable salaries",
            "disclosure_confidence": "High",
            "disclosure_confidence_reason": "40 postings",
        }
        | salary,
        "recency": {
            "last_7_days": 0,
            "last_14_days": last_14,
            "last_30_days": last_30,
            "newest": "2026-12-12" if sample else None,
            "oldest": "2026-11-13" if sample else None,
        },
        "top_employers": [{"company": "3M", "count": 4}],
    }


def make_state(stats=None, skills=("sql", "aws s3", "excel"), **changes):
    """Return the state as it is when write_brief starts."""
    return {
        "request": HiringRequest(role="Data Analyst", location="Bangalore"),
        "search_plan": SearchPlan(title_variants=["data analyst", "bi analyst"], country="in"),
        "stats": stats or make_stats(),
        "analysis": {
            "posting_count": 40,
            "analysed_count": 38,
            "failed_batches": [],
            "top_skills": [skill(name) for name in skills],
            "skill_share_caveat": SHARE_CAVEAT,
        },
        "questions_asked": ["Which city?"],
        "answers_given": ["Bangalore"],
        "plan_review": ["plan approved by the user"],
        "preferences_used": ["currency=USD"],
        "tool_calls": [tool_call("API"), tool_call(None, 0, True)],
        "fetch_attempts": 1,
        "dropped": {"8": "irrelevant title", "9": "irrelevant title"},
        "run_notes": [
            "intake: request received",
            "saved preference: max_days_old=45",
            "used saved preference: currency=USD",
            "assumption: country unknown; searching 'in'",
        ],
        "errors": ["fetch_postings: one search failed"],
    } | changes


def no_data_state():
    """Return the state of a run that found nothing."""
    stats = make_stats(None, 0, 0, 0, None, None, n_with_salary=0, confidence="Low")
    stats["demand"]["search"] = None
    stats["top_employers"] = []
    return make_state(stats, skills=(), dropped={})


def draft_with(**texts):
    """Return the default draft with some of its texts replaced."""
    draft = DEFAULT_DRAFT.model_copy(deep=True)
    draft.summary = texts.get("summary", draft.summary)
    draft.hiring_outlook.reason = texts.get("reason", draft.hiring_outlook.reason)
    for insight in draft.insights:
        insight.text = texts.get(insight.evidence, insight.text)
    return draft


def insight(brief, evidence):
    return next(item for item in brief.insights if item.evidence == evidence)


def test_python_overwrites_everything_but_the_text():
    brief, problems = build_brief(make_state(), DEFAULT_DRAFT, [])
    assert problems == []
    rated = [(item.evidence, item.n_postings, item.confidence) for item in brief.insights]
    assert rated == [
        ("demand", 632, "Medium"),
        ("salary", 20, "Medium"),
        ("recency", 40, "High"),
        ("employers", 40, "High"),
        ("skills", 38, "Medium"),
    ]
    assert brief.recommendations.model_dump() == {
        "job_title": "Data Analyst",
        "salary_band": {"min": 800_000, "max": 1_200_000, "currency": "INR", "period": "year"},
        "top_skills": ["sql", "aws s3", "excel"],
    }
    # The draft says "Hard to fill" and High.
    outlook = brief.hiring_outlook
    assert (outlook.label, outlook.confidence) == ("Favourable", "Medium")
    assert brief.run_notes.model_dump() == {
        "questions_asked": ["Which city?"],
        "answers_given": ["Bangalore"],
        "plan_review": ["plan approved by the user"],
        "preferences_saved": ["max_days_old=45"],
        "preferences_used": ["currency=USD"],
        "data_source": "Adzuna job postings, the whole country (IN)",
        "time_window": "last 30 days (postings dated 2026-11-13 to 2026-12-12)",
        "postings_analysed": 40,
        "postings_dropped": ["2 irrelevant titles"],
        "api_calls": 2,
        "served_from_cache": False,
        "assumptions": ["country unknown; searching 'in'", *DEFAULT_ASSUMPTIONS],
        "problems": ["fetch_postings: one search failed"],
    }


def test_valid_text_is_kept_with_its_placeholders_filled():
    draft = draft_with(
        summary="{role} in {place}: {sample_size},\n{window}. Outlook: {outlook}.",
        salary="Half-hearted offers fail below {salary_median} ({salary_base}).",
        reason="3M wants AWS S3: {market_total}, {recent_postings} in {recent_window}, "
        "{pay_evidence}.",
        employers="{top_employer} leads.",
    )
    brief, problems = build_brief(make_state(), draft, [])
    # "Half" counts as a number word, so this one text is replaced.
    assert problems == [
        "Replaced LLM text for 'salary': it contained a number not found in the stats."
    ]
    assert brief.summary == (
        "Data Analyst in Bangalore: 40 postings, the last 30 days. Outlook: Favourable."
    )
    assert brief.hiring_outlook.reason == (
        "3M wants AWS S3: 632 postings for 'Data Analyst' in Bangalore, 12 of 40 postings (30%) in "
        "the last 14 days, 20 of 40 postings (50%) give pay and the middle half of salaries spans "
        "40% of the median."
    )
    assert insight(brief, "employers").text == "3M with 4 of 40 postings (10%) leads."
    assert insight(brief, "salary").text == (
        "20 of 40 postings (50%) disclose a usable salary, with a median of INR 1,000,000 a year. "
        "The middle half of advertised salaries is INR 800,000 to 1,200,000 a year."
    )


def test_an_insight_the_llm_left_out_gets_standard_text():
    draft = draft_with()
    draft.insights = [item for item in draft.insights if item.evidence != "recency"]
    brief, problems = build_brief(make_state(), draft, [])
    assert problems == ["Replaced LLM text for 'recency': it is missing."]
    assert insight(brief, "recency").text == (
        "12 of 40 postings (30%) were posted in the last 14 days."
    )


def test_without_a_draft_every_text_is_standard():
    brief, problems = build_brief(make_state(), None, ["the LLM call failed"])
    assert problems == ["the LLM call failed"]
    assert brief.run_notes.problems[-1] == "the LLM call failed"
    assert length_problem("summary", brief.summary) is None
    assert [item.evidence for item in brief.insights] == ALL_INSIGHTS
    texts = [brief.summary, brief.hiring_outlook.reason, *(item.text for item in brief.insights)]
    assert not any("{" in text or "}" in text for text in texts)
    assert brief.summary == (
        "This brief covers 40 postings for Data Analyst in Bangalore from the last 30 days. The "
        "middle half of advertised salaries is INR 800,000 to 1,200,000 a year, based on 20 of "
        "40 postings (50%). The hiring outlook is Favourable."
    )
    # Every insight gives a number and its base.
    bases = ("of 40 postings", "of 38", "40 of them")
    assert all(any(base in item.text for base in bases) for item in brief.insights)


def test_low_salary_confidence_is_stated():
    stats = make_stats(confidence="Low", confidence_reason="5 usable salaries, fewer than 10")
    brief, _ = build_brief(make_state(stats), DEFAULT_DRAFT, [])
    assert insight(brief, "salary").confidence == "Low"
    assert insight(brief, "salary").text == (
        "LLM: INR 1,000,000 from 20 of 40 postings (50%). "
        "Salary confidence is Low: 5 usable salaries, fewer than 10."
    )


def test_skills_insight_shows_the_caveat():
    brief, _ = build_brief(make_state(), DEFAULT_DRAFT, [])
    assert insight(brief, "skills").text == (
        f"sql is among the most requested skills (20 of 38, 50%). Note: {SHARE_CAVEAT}"
    )


@pytest.mark.parametrize(
    "second_count, text",
    [
        (None, "SQL is the most requested skill (4 of 49, 8%)."),
        (3, "SQL is the most requested skill (4 of 49, 8%)."),
        (4, "SQL is among the most requested skills (4 of 49, 8%)."),
    ],
)
def test_top_skill_text(second_count, text):
    skills = [{"skill": "sql", "label": "SQL", "count": 4, "share": 4 / 49}]
    if second_count:
        skills.append({"skill": "python", "label": "Python", "count": second_count})
    assert top_skill_text({"top_skills": skills, "analysed_count": 49}) == text


def test_skill_share_text():
    assert skill_share_text({"count": 4, "share": 4 / 49}, {"analysed_count": 49}) == "4 of 49, 8%"


def test_brief_without_any_data():
    draft = draft_with(salary="{salary_base} give usable pay.")
    brief, problems = build_brief(no_data_state(), draft, [])
    assert [item.evidence for item in brief.insights] == ["salary"]
    assert brief.recommendations.salary_band.min is None
    assert brief.recommendations.top_skills == []
    # The LLM's reason and summary are not used, because there is nothing to base them on.
    assert brief.hiring_outlook.model_dump() == {
        "label": "Competitive", "confidence": "Low", "reason": NOT_ENOUGH
    }
    assert brief.summary == "No postings found for Data Analyst in Bangalore over 30 days."
    assert problems == [
        "not enough data for a hiring outlook",
        "skills found: 0, fewer than the 3 wanted",
    ]


def test_recommended_skills_use_their_display_names():
    state = make_state()
    for item, label in zip(state["analysis"]["top_skills"], ("SQL", "AWS S3", "Excel")):
        item["label"] = label
    brief, _ = build_brief(state, DEFAULT_DRAFT, [])
    assert brief.recommendations.top_skills == ["SQL", "AWS S3", "Excel"]


def test_only_five_skills_are_recommended():
    brief, _ = build_brief(make_state(skills="abcdefg"), DEFAULT_DRAFT, [])
    assert brief.recommendations.top_skills == list("abcde")


@pytest.mark.parametrize(
    "text, problem",
    [
        ("Pay is {salary_median}.", None),
        ("3M hires for AWS S3.", None),
        ("One third-party agency is active.", None),
        ("", "missing"),
        ("Pay is {salary_mean}.", "unknown placeholder 'salary_mean'"),
        ("Pay is {salary median}.", "malformed placeholder"),
        ("There are 44 postings.", UNKNOWN_NUMBER),
        ("S3M hires.", UNKNOWN_NUMBER),
        ("Most pay, or 5%, is hidden.", UNKNOWN_NUMBER),
        ("Two in ten say so.", UNKNOWN_NUMBER),
        ("Nearly half disclose pay.", UNKNOWN_NUMBER),
        ("About fifty employers.", UNKNOWN_NUMBER),
        ("This has high confidence.", "mentions confidence"),
        ("{salary_median} is a solid baseline.", "filler phrase 'solid baseline'"),
        ("{salary_median}, helping to benchmark pay.", "filler phrase 'helping to benchmark'"),
        ("This helps benchmark pay.", "filler phrase"),
        ("This gives a baseline for pay.", "filler phrase 'baseline'"),
        ("Skills, guiding sourcing.", "filler phrase 'guiding sourcing'"),
        ("Skills, guiding targeted sourcing.", "filler phrase"),
    ],
)
def test_text_problem(text, problem):
    result = text_problem(text, {"salary_median": "INR 1"}, ["3M", "aws s3"])
    assert result is None if problem is None else problem in result


@pytest.mark.parametrize("count, valid", [(1, False), (2, True), (3, True), (4, False)])
def test_summary_needs_two_to_three_sentences(count, valid):
    text = " ".join(["Node.js is popular."] * count)
    assert (length_problem("summary", text) is None) == valid


@pytest.mark.parametrize("count, valid", [(0, False), (1, True), (2, False)])
def test_insights_need_one_sentence(count, valid):
    text = " ".join(["Node.js is popular."] * count)
    assert (length_problem("skills", text) is None) == valid


def test_choose_texts_returns_only_the_wanted_ones():
    outlook = Outlook("Competitive", ["pay is unclear"], "Medium")
    texts, problems = choose_texts(make_state(), DEFAULT_DRAFT, outlook, ["reason"])
    assert (texts, problems) == (
        {"reason": fill(DEFAULT_DRAFT.hiring_outlook.reason, placeholder_values(make_state()))},
        [],
    )


def test_drafted_texts_keeps_the_first_of_two_insights():
    draft = draft_with()
    draft.insights.append(draft.insights[0].model_copy(update={"text": "second"}))
    assert drafted_texts(draft)["salary"] == DEFAULT_DRAFT.insights[0].text


def test_fill_leaves_braces_in_values_alone():
    assert fill("{a}\n and  {b}", {"a": "{b}", "b": "x"}) == "{b} and x"


def test_known_names_need_a_letter():
    stats = make_stats()
    stats["top_employers"] = [{"company": "360", "count": 2}, {"company": "3M", "count": 2}]
    names = known_names(make_state(stats))
    assert "3M" in names and "aws s3" in names and "360" not in names


def test_known_names_without_a_dominant_employer():
    stats = make_stats() | {"top_employers": NO_DOMINANT_EMPLOYER}
    assert "Bangalore" in known_names(make_state(stats))


# Total, share of new postings, disclosure and spread, on both sides of each limit.
@pytest.mark.parametrize(
    "total, last_14, share, spread, label",
    [
        (99, 23, 0.3, 0.5, "Favourable"),  # 0 points
        (100, 23, 0.3, 0.5, "Favourable"),  # demand 1
        (99, 24, 0.3, 0.5, "Favourable"),  # recency 1
        (99, 23, 0.29, 0.5, "Favourable"),  # pay 1
        (100, 24, 0.3, 0.5, "Competitive"),  # demand 1, recency 1
        (99, 24, 0.3, 0.51, "Competitive"),  # recency 1, pay 1
        (999, 24, 0.29, 0.5, "Competitive"),  # demand 1, recency 1, pay 1
        (1000, 23, 0.3, 0.5, "Competitive"),  # demand 2
        (1000, 24, 0.3, 0.5, "Competitive"),  # demand 2, recency 1
        (1000, 24, 0.3, None, "Hard to fill"),  # demand 2, recency 1, pay 1
    ],
)
def test_hiring_outlook_rule(total, last_14, share, spread, label):
    stats = make_stats(total, last_14=last_14, share=share, spread=spread)
    outlook = hiring_outlook(stats)
    assert (outlook.label, outlook.enough_data) == (label, True)
    assert f"({total:,})" in outlook.signals[0]


@pytest.mark.parametrize("total, sample", [(None, 40), (632, 0), (None, 0)])
def test_hiring_outlook_is_neutral_without_data(total, sample):
    outlook = hiring_outlook(make_stats(total, sample))
    assert (outlook.label, outlook.confidence, outlook.enough_data) == ("Competitive", "Low", False)
    # With 40 postings the count is what is missing, so "not enough postings" would be wrong.
    assert (signal_sentence(outlook) == NOT_ENOUGH) == (sample == 0)


@pytest.mark.parametrize(
    "sample, label, rating",
    [(4, "Competitive", "Low"), (9, "Competitive", "Low"), (10, "Hard to fill", "Medium")],
)
def test_fewer_than_ten_postings_give_the_default_outlook(sample, label, rating):
    # These signals are worth 4 points, so the rule alone would say "Hard to fill".
    stats = make_stats(5000, sample, last_14=sample, last_30=sample, share=0.1, spread=None)
    brief, problems = build_brief(make_state(stats), DEFAULT_DRAFT, [])
    outlook = brief.hiring_outlook
    assert (outlook.label, outlook.confidence) == (label, rating)
    assert (outlook.reason == NOT_ENOUGH) == (sample < 10)
    assert ("not enough data for a hiring outlook" in problems) == (sample < 10)


def test_outlook_confidence_is_never_high():
    assert hiring_outlook(make_stats(sample=500, last_30=500)).confidence == "Medium"


WIDER_PLAN = SearchPlan(title_variants=["data analyst"], country="in", max_days_old=60)


@pytest.mark.parametrize(
    "location, where, text",
    [
        ("Shimla", None, "in Shimla, even after widening to the whole country (IN) over 60 days."),
        ("Shimla", "Himachal", "in Shimla, even after widening to Himachal over 60 days."),
        (None, None, "in the whole country (IN) over 60 days."),
    ],
)
def test_no_postings_text(location, where, text):
    state = make_state(
        request=HiringRequest(role="Marine Biologist", location=location),
        search_plan=WIDER_PLAN.model_copy(update={"where": where}),
        fetch_attempts=3,
        dropped={},
    )
    assert no_postings_text(state) == f"No postings found for Marine Biologist {text}"
    state["dropped"] = {"1": "irrelevant title"}
    assert no_postings_text(state) == (
        f"No usable postings found for Marine Biologist {text} "
        "Adzuna returned 1 posting; it was dropped (1 irrelevant title)."
    )


@pytest.mark.parametrize(
    "reasons, text",
    [
        (["malformed"], "1 posting; it was dropped (1 malformed)."),
        (
            ["older than 60 days", "irrelevant title"],
            "2 postings; both were dropped (1 irrelevant title, 1 older than 60 days).",
        ),
        (
            ["irrelevant title", "older than 60 days", "older than 60 days"],
            "3 postings; all were dropped (2 older than 60 days, 1 irrelevant title).",
        ),
    ],
)
def test_all_dropped_text(reasons, text):
    assert all_dropped_text(dict(enumerate(reasons))) == f"Adzuna returned {text}"


def test_hiring_outlook_without_recent_postings():
    outlook = hiring_outlook(make_stats(last_14=0, last_30=0))
    assert outlook.signals[1] == "no postings from the last 30 days"


def test_signal_sentence():
    outlook = Outlook("Competitive", ["many postings", "pay in INR"], "Medium")
    assert signal_sentence(outlook) == "Many postings; pay in INR."


@pytest.mark.parametrize("month, expected", [(40, 0.25), (0, None)])
def test_recent_share(month, expected):
    assert recent_share({"last_14_days": 10, "last_30_days": month}) == expected


@pytest.mark.parametrize(
    "share, spread, clear", [(0.3, 0.5, True), (0.2, 0.5, False), (0.3, 0.6, False), (None, None, False)]
)
def test_pay_is_clear(share, spread, clear):
    assert pay_is_clear(make_stats(share=share, spread=spread)["salary"]) == clear


def test_insight_ratings_use_the_top_skill():
    state = make_state()
    state["analysis"]["top_skills"][0]["confidence"] = "Low"
    assert insight_ratings(state["stats"], state["analysis"])["skills"] == (38, "Low")


def test_rate_share_depends_on_the_sample():
    assert [rate_share(0.1, n) for n in (9, 10, 40)] == [(9, "Low"), (10, "Medium"), (40, "High")]


@pytest.mark.parametrize(
    "top, expected", [(NO_DOMINANT_EMPLOYER, None), ([], None), ([{"company": "A"}], {"company": "A"})]
)
def test_top_employer(top, expected):
    assert top_employer({"top_employers": top}) == expected


@pytest.mark.parametrize("where, area", [("Texas", "Texas"), ("", "the whole country (US)")])
def test_describe_search(where, area):
    search = {"what": "nurse", "where": where, "country": "us"}
    assert describe_search(search) == f"'nurse' in {area}"


def test_placeholders_leave_out_unknown_values():
    assert placeholder_values(no_data_state()) == {
        "role": "Data Analyst",
        "place": "Bangalore",
        "window": "the last 30 days",
        "sample_size": "0 postings",
        "outlook": "Competitive",
        "salary_base": "0 postings",
    }


def test_job_titles_without_a_role():
    assert job_titles(make_state(request=HiringRequest())) == ["data analyst", "bi analyst"]


@pytest.mark.parametrize(
    "drafted, title", [("BI  Analyst", "bi analyst"), ("10x Wizard", "Data Analyst")]
)
def test_choose_title_accepts_only_known_titles(drafted, title):
    draft = draft_with()
    draft.recommendations.job_title = drafted
    assert choose_title(make_state(), draft) == title


def test_salary_band_is_rounded():
    band = salary_band({"p25": 10.4, "p75": 20.6, "currency": "USD"})
    assert (band.min, band.max, band.currency, band.period) == (10, 21, "USD", "year")


def test_list_assumptions_names_a_wider_search_and_another_currency():
    request = HiringRequest(role="Data Analyst", currency="USD")
    calls = [
        tool_call("API"), tool_call("API", what="Data  Analyst"), tool_call(None, 0, what="bi analyst")
    ]
    found = list_assumptions(make_state(request=request, fetch_attempts=3, tool_calls=calls))
    assert "widened to the whole country and the last 30 days" in found[1]
    # Neither repeated titles nor the one whose search failed.
    assert found[1].endswith(
        "titles searched: data analyst (this wider plan was not sent for approval)"
    )
    assert found[2] == "salaries are in INR, not converted to the requested USD"
    assert found[3:] == list(DEFAULT_ASSUMPTIONS)


def test_list_assumptions_when_every_search_failed():
    found = list_assumptions(make_state(fetch_attempts=3, tool_calls=[tool_call(None, 0)]))
    assert "titles searched: none (every search failed)" in found[1]


def test_default_assumptions_are_always_listed():
    assert list_assumptions(make_state(run_notes=[])) == list(DEFAULT_ASSUMPTIONS)
    text = " ".join(DEFAULT_ASSUMPTIONS)
    assert all(word in text for word in ("annualised", "lower bound", "only source", "predicted"))


def test_notes_after():
    state = {"run_notes": ["saved preference: a=1", "used saved preference: b=2", "other"]}
    assert notes_after(state, "saved preference: ") == ["a=1"]


@pytest.mark.parametrize(
    "calls, api_calls, cached",
    [
        ([tool_call("cache"), tool_call(None, 0)], 0, True),
        ([tool_call(None, 0)], 0, False),  # nothing was served at all
        ([], 0, False),
        ([tool_call("cache"), tool_call("API")], 1, False),
    ],
)
def test_run_notes_say_when_results_came_from_the_cache(calls, api_calls, cached):
    notes = make_run_notes(make_state(tool_calls=calls), ["x"])
    assert (notes.api_calls, notes.served_from_cache) == (api_calls, cached)
    assert notes.problems[-1] == "x"


def test_data_source_and_time_window():
    plan = SearchPlan(title_variants=["a"], country="in", where="Karnataka", max_days_old=60)
    assert data_source(make_state(search_plan=plan)) == "Adzuna job postings, Karnataka"
    assert time_window(make_state(search_plan=plan)).startswith("last 60 days (postings dated ")
    assert time_window(no_data_state()) == "last 30 days"


@pytest.mark.parametrize(
    "count, total, text", [(31, 49, "31 of 49 postings (63%)"), (0, 0, "0 postings")]
)
def test_share_text(count, total, text):
    assert share_text(count, total) == text


def test_recent_text_names_the_window_when_the_sample_is_older():
    assert recent_text(make_stats(last_14=12, last_30=40)) == "12 of 40 postings (30%)"
    text = recent_text(make_stats(sample=49, last_14=31, last_30=40))
    assert text == "31 of 40 postings from the last 30 days (78%)"


def test_pay_evidence_without_a_median():
    assert pay_evidence(make_stats(spread=None, share=0.1)) == (
        "4 of 40 postings (10%) give pay and usable salaries number 2, too few for a median"
    )


@pytest.mark.parametrize(
    "disclosed, text",
    [(20, ""), (26, " Some pay information is given in 26 of 40 postings (65%).")],
)
def test_partial_pay_text(disclosed, text):
    stats = make_stats(n_disclosed=disclosed)
    assert partial_pay_text(stats) == text
    brief, _ = build_brief(make_state(stats), DEFAULT_DRAFT, [])
    assert insight(brief, "salary").text == f"LLM: INR 1,000,000 from 20 of 40 postings (50%).{text}"


@pytest.mark.parametrize("draft", [DEFAULT_DRAFT, None])
def test_only_the_salary_insight_tells_how_many_postings_disclose_pay(draft):
    stats = make_stats(sample=49, last_30=49, share=6 / 49, n_with_salary=6)
    brief, _ = build_brief(make_state(stats), draft, [])
    assert [i.evidence for i in brief.insights if "6 of 49" in i.text] == ["salary"]


def test_demand_text_for_one_search():
    state = make_state(make_stats(212, 49))
    assert demand_text(state) == (
        "Adzuna lists 212 postings in the last 30 days; this brief analyses 49 of them."
    )


def test_demand_text_for_several_searches():
    state = make_state(tool_calls=[tool_call("API"), tool_call("cache")])
    assert demand_text(state) == (
        "Adzuna's largest search lists 632 postings for 'Data Analyst' in Bangalore in the last "
        "30 days; this brief analyses 40 postings from 2 searches."
    )


def test_demand_text_uses_the_final_window():
    stats = make_stats(212, 49)
    stats["demand"]["search"]["max_days_old"] = 60
    text = demand_text(make_state(stats, search_plan=WIDER_PLAN))
    assert text == "Adzuna lists 212 postings in the last 60 days; this brief analyses 49 of them."


def test_demand_text_does_not_claim_the_final_window_for_an_older_count():
    # The count comes from a 30-day search, because no search with 60 days succeeded.
    assert demand_text(make_state(make_stats(212, 49), search_plan=WIDER_PLAN)) == (
        "Adzuna lists 212 postings for 'Data Analyst' in Bangalore; "
        "this brief analyses 49 postings from the last 60 days."
    )


@pytest.mark.parametrize("count, dominates", [(4, False), (5, True)])
def test_employer_needs_ten_percent_to_dominate(count, dominates):
    stats = make_stats(sample=49)
    stats["top_employers"] = [{"company": "Acme", "count": count}]
    assert bool(dominant_employer(stats)) == dominates
    state = make_state(stats)
    assert ("employers" in fixed_texts(state)) != dominates
    assert ("employers" in llm_text_names(state)) == dominates
    assert ("top_employer" in placeholder_values(state)) == dominates


def test_no_dominance_text():
    stats = make_stats(sample=49) | {"top_employers": [{"company": "X", "count": 3}]}
    assert no_dominance_text(stats) == "No employer dominates: top is X with 3 of 49 (6%)."
    stats["top_employers"] = NO_DOMINANT_EMPLOYER
    assert no_dominance_text(stats) == (
        "No employer dominates: none has more than 1 of 49 postings (2%)."
    )


def employer_stats(top, sample=49):
    return make_stats(sample=sample, last_30=sample) | {"top_employers": top}


@pytest.mark.parametrize(
    "count, sample, share", [(9, 49, None), (10, 50, "20%"), (12, 49, "24%"), (39, 196, None)]
)
def test_skew_text_starts_at_twenty_percent(count, sample, share):
    # 39 of 196 is 19.9%: it would be shown as 20%, but is still below the limit.
    text = skew_text(employer_stats([{"company": "Elastic", "count": count}], sample))
    expected = (
        f"Sample skewed: Elastic posts {count} of {sample} ({share}), "
        "so skills and pay may reflect that employer"
    )
    assert text == (expected if share else None)


@pytest.mark.parametrize("top", [[], NO_DOMINANT_EMPLOYER])
def test_skew_text_without_a_top_employer(top):
    assert skew_text(employer_stats(top)) is None
    assert skew_text(no_data_state()["stats"]) is None


def test_skewed_sample_replaces_the_employer_insight():
    # Braces in the name must not be taken for a placeholder.
    state = make_state(employer_stats([{"company": "Elastic {x}", "count": 12}]))
    brief, problems = build_brief(state, DEFAULT_DRAFT, [])
    text = (
        "Sample skewed: Elastic {x} posts 12 of 49 (24%), "
        "so skills and pay may reflect that employer"
    )
    assert problems == []
    assert [item.evidence for item in brief.insights] == ["demand", "salary", "recency", "skew", "skills"]
    skew = insight(brief, "skew")
    assert (skew.text, skew.n_postings, skew.confidence) == (f"{text}.", 49, "High")
    assert text in brief.run_notes.assumptions
    # A warning only: no posting is dropped, and the LLM does not write it.
    assert brief.run_notes.postings_analysed == state["analysis"]["posting_count"]
    assert not {"skew", "employers"} & set(llm_text_names(state))


def test_balanced_sample_has_no_skew_warning():
    state = make_state(employer_stats([{"company": "Elastic", "count": 9}]))
    brief, _ = build_brief(state, DEFAULT_DRAFT, [])
    assert [item.evidence for item in brief.insights] == ALL_INSIGHTS
    assert not any("skewed" in text for text in brief.run_notes.assumptions)


def test_fixed_texts_replace_what_the_llm_wrote():
    stats = make_stats(sample=49) | {"top_employers": [{"company": "X {y}", "count": 3}]}
    brief, problems = build_brief(make_state(stats), DEFAULT_DRAFT, [])
    assert "top is X {y} with" in insight(brief, "employers").text
    assert problems == []


def test_values_the_llm_wrote_out_are_accepted_only_if_exact():
    exact = "12 of 40 postings (30%) were posted in the last 14 days."
    brief, problems = build_brief(make_state(), draft_with(recency=exact), [])
    assert (insight(brief, "recency").text, problems) == (exact, [])
    for changed in (exact.replace("12", "13"), exact.replace("30%", "31%"), f"{exact} So 5 hire."):
        _, problems = build_brief(make_state(), draft_with(recency=changed), [])
        assert len(problems) == 1 and UNKNOWN_NUMBER in problems[0]


def test_missing_problem_names_what_was_left_out():
    values = {"salary_median": "INR 1", "salary_base": "6 of 49 postings (12%)"}
    assert missing_problem("salary", "{salary_median}.", values) == "it leaves out salary_base"
    assert missing_problem("salary", "{salary_base} pay {salary_median}.", values) is None
    # A value this run does not have cannot be required.
    assert required_placeholders("salary", {"salary_base": "x"}) == ["salary_base"]


@pytest.mark.parametrize("spread", [0.4, None])
def test_standard_texts_pass_the_checks_for_llm_texts(spread):
    state = make_state(make_stats(spread=spread))
    values = placeholder_values(state)
    texts = standard_texts(values, hiring_outlook(state["stats"]))
    # The standard reason is built from the signals, so it has no placeholders.
    for name in REQUIRED.keys() - {"reason"}:
        assert not FILLER.search(texts[name])
        assert missing_problem(name, texts[name], values) is None
    assert length_problem("summary", texts["summary"]) is None


@pytest.mark.parametrize("spread, detail", [(0.6, "spans 60%"), (None, "number 2")])
def test_standard_reason_cites_the_numbers(spread, detail):
    reason = signal_sentence(hiring_outlook(make_stats(spread=spread)))
    for number in ("(632)", "12 of 40 postings (30%)", "20 of 40 postings (50%)", detail):
        assert number in reason


def test_describe_place_names_the_wider_area():
    assert describe_place(make_state()) == "Bangalore"
    assert describe_place(make_state(fetch_attempts=2)) == (
        "Bangalore and, after widening, the whole country (IN)"
    )
    assert describe_place(make_state(request=HiringRequest())) == "the whole country (IN)"


@pytest.mark.parametrize("where, area", [("Texas", "Texas"), (None, "the whole country (US)")])
def test_describe_area(where, area):
    assert describe_area(where, "us") == area


def test_prompt_holds_stats_but_no_postings():
    posting = Posting(
        id="SECRET-ID",
        title="SECRET TITLE",
        created=NOW,
        description="SECRET DESCRIPTION",
        redirect_url="https://example.com/SECRET",
    )
    system, human = brief_messages(make_state(postings=[posting]))
    assert "SECRET" not in system.content + human.content
    data = json.loads(human.content)
    assert data["stats"]["demand"]["market_total_count"] == 632
    assert data["outlook"]["label"] == "Favourable"
    # Python writes the demand and skills insights alone.
    assert data["insights"] == ALL_INSIGHTS[1:-1]
    assert data["required"]["salary"] == ["salary_median", "salary_base"]
    assert data["placeholders"]["skill_1"] == "sql (20 of 38, 50%)"


def test_prompt_bans_filler_and_shows_examples():
    for phrase in ("solid baseline", "helping to benchmark", "guiding sourcing"):
        assert f'"{phrase}"' in BRIEF_PROMPT
    values = placeholder_values(make_state())
    good, summary, reason, bad = (
        BRIEF_PROMPT.split(f'{kind}: "')[1].split('"')[0]
        for kind in ("Good insight", "Good summary", "Good reason", "Bad insight")
    )
    # An example that breaks the rules would teach the LLM to write rejected text.
    for name, text in (("recency", good), ("summary", summary), ("reason", reason)):
        assert text_problem(text, values, []) is None
        assert missing_problem(name, text, values) is None
    assert length_problem("summary", summary) is None
    assert text_problem(bad, values, []) and FILLER.search(bad)


def test_run_notes_are_optional_for_the_llm():
    schema = MarketBrief.model_json_schema()
    assert "run_notes" not in schema["required"]


def test_brief_prompt_leaves_out_the_requested_age_limit():
    # After broadening it can differ from {window}, which holds the final limit.
    request = HiringRequest(role="Nurse", currency="USD", max_days_old=45)
    _, human = brief_messages(make_state(request=request))
    assert json.loads(human.content)["request"] == {"role": "Nurse", "currency": "USD"}
