import pytest

from src.brief import Insight, MarketBrief, RunNotes, SalaryBand
from src.render import (
    format_advice,
    format_api_calls,
    format_band,
    format_tag,
    nested_list,
    save_brief,
    slugify,
    to_markdown,
)
from src.state import HiringRequest
from tests.conftest import DEFAULT_DRAFT


@pytest.mark.parametrize(
    "role, location, slug",
    [
        ("Data Analyst", "Bangalore", "data-analyst-bangalore"),
        ("Ingénieur", "Zürich", "ingenieur-zurich"),
        ("C++ Developer", None, "c-plus-plus-developer"),
        ("C# Developer", None, "c-sharp-developer"),
        ("../../etc", "C:\\x", "etc-c-x"),
        (None, None, "brief"),
        ("技術者", "東京", "brief"),
    ],
)
def test_slugify(role, location, slug):
    assert slugify(HiringRequest(role=role, location=location)) == slug


def test_slugify_limits_the_length():
    slug = slugify(HiringRequest(role="a " * 100))
    assert len(slug) <= 60 and not slug.endswith("-")


def test_format_tag():
    insight = Insight(text="x", confidence="Medium", n_postings=1632, evidence="demand")
    assert format_tag(insight) == "**[Medium · n=1,632 · demand]**"


@pytest.mark.parametrize(
    "band, text",
    [
        (SalaryBand(min=1000, max=2000, currency="USD"), "USD 1,000 – 2,000 per year"),
        (SalaryBand(currency="USD"), "not enough data"),
    ],
)
def test_format_band(band, text):
    assert format_band(band) == text


@pytest.mark.parametrize(
    "items, lines", [([], ["- Problems: none"]), (["a"], ["- Problems:", "  - a"])]
)
def test_nested_list(items, lines):
    assert nested_list("Problems", items) == lines


@pytest.mark.parametrize(
    "calls, cached, text", [(0, True, "0 (served from cache)"), (0, False, "0"), (2, False, "2")]
)
def test_format_api_calls(calls, cached, text):
    assert format_api_calls(RunNotes(api_calls=calls, served_from_cache=cached)) == text


def test_markdown_shows_every_part():
    notes = RunNotes(
        questions_asked=["Which city?", "Level?"],
        answers_given=["Austin", " "],
        plan_review=["plan approved by the user"],
        data_source="Adzuna job postings, Austin",
        time_window="last 30 days",
        postings_analysed=44,
        postings_dropped=["2 irrelevant titles", "1 duplicate"],
        api_calls=2,
        preferences_saved=["max_days_old=45"],
        preferences_used=["currency=USD"],
        assumptions=["country unknown"],
    )
    text = to_markdown(DEFAULT_DRAFT.model_copy(update={"run_notes": notes}))
    for line in (
        "# Market brief: Wizard",
        "## Hiring outlook: Hard to fill **[High]**",
        "- **[High · n=999 · salary]** LLM: {salary_median} from {salary_base}.",
        "- Salary band: XXX 1 – 2 per hour **[High]**",
        "- Top skills: cobol",
        "- Data source: Adzuna job postings, Austin",
        "- Time window: last 30 days",
        "- Postings analysed: 44",
        "- Postings dropped: 2 irrelevant titles, 1 duplicate",
        "- API calls: 2",
        "  - Which city? → Austin",
        "  - Level? → (no answer)",
        "- Plan review:",
        "  - plan approved by the user",
        "- Saved preferences:",
        "  - saved: max_days_old=45",
        "  - used: currency=USD",
        "  - country unknown",
        "- Problems: none",
    ):
        assert line in text.splitlines()


def test_markdown_without_postings_says_what_to_try():
    lines = to_markdown(DEFAULT_DRAFT).splitlines()
    assert "- Postings dropped: none" in lines
    start = lines.index("## Recommendations")
    assert lines[start + 2 : start + 5] == [
        "- Job title: Wizard",
        "- No market data. Consider nearby markets, remote roles, or a related title",
        "",
    ]
    assert "not enough data" not in "\n".join(lines)


def test_advice_with_postings_but_without_pay_or_skills():
    brief = DEFAULT_DRAFT.model_copy(deep=True)
    brief.run_notes.postings_analysed = 5
    brief.recommendations.salary_band = SalaryBand()
    brief.recommendations.top_skills = []
    assert format_advice(brief) == [
        "- Salary band: not enough data **[High]**",
        "- Top skills: not enough data",
    ]


def test_save_brief_writes_both_files_and_replaces_old_ones(output_dir, samples_dir):
    request = HiringRequest(role="Data Analyst", location="Zürich")
    save_brief(DEFAULT_DRAFT.model_copy(update={"summary": "old"}), request)
    folder = save_brief(DEFAULT_DRAFT, request)
    assert folder == output_dir / "data-analyst-zurich"
    assert not samples_dir.exists()
    saved = (folder / "brief.json").read_text(encoding="utf-8")
    assert MarketBrief.model_validate_json(saved) == DEFAULT_DRAFT
    assert (folder / "brief.md").read_text(encoding="utf-8") == to_markdown(DEFAULT_DRAFT)


def test_save_brief_uses_the_sample_name_if_given(output_dir, samples_dir):
    folder = save_brief(DEFAULT_DRAFT, HiringRequest(role="Data Analyst"), "my_sample")
    assert folder == samples_dir / "my_sample"
    assert (folder / "brief.json").exists() and (folder / "brief.md").exists()
    assert not output_dir.exists()
