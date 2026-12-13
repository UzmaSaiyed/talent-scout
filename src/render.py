"""Save the market brief as JSON and as readable Markdown."""

import re
import unicodedata
from pathlib import Path

from src.brief import Insight, MarketBrief, RunNotes, SalaryBand
from src.state import HiringRequest

ROOT = Path(__file__).resolve().parent.parent
# Not in git. Only briefs that are worth keeping go to samples/.
OUTPUT_DIR = ROOT / "output"
SAMPLES_DIR = ROOT / "samples"
MAX_SLUG_LENGTH = 60
NO_MARKET_DATA = "No market data. Consider nearby markets, remote roles, or a related title"


def slugify(request: HiringRequest) -> str:
    """Return a folder name for the request, e.g. "data-analyst-bangalore"."""
    text = " ".join(part for part in (request.role, request.location) if part).lower()
    # Otherwise C, C++ and C# would share a folder.
    text = text.replace("+", " plus ").replace("#", " sharp ")
    # Splits "ü" into "u" and its accent, and then drops the accent.
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    # Only these characters, so the request cannot point to another folder.
    slug = "-".join(re.findall(r"[a-z0-9]+", text))[:MAX_SLUG_LENGTH].strip("-")
    return slug or "brief"


def format_tag(insight: Insight) -> str:
    """Show an insight's confidence, sample size and source."""
    return f"**[{insight.confidence} · n={insight.n_postings:,} · {insight.evidence}]**"


def format_band(band: SalaryBand) -> str:
    """Show the salary band, or say that there is none."""
    if band.min is None or band.max is None:
        return "not enough data"
    return f"{band.currency} {band.min:,} – {band.max:,} per {band.period}"


def format_advice(brief: MarketBrief) -> list[str]:
    """List the recommended pay and skills, or say what to try if nothing was found."""
    if brief.run_notes.postings_analysed == 0:
        return [f"- {NO_MARKET_DATA}"]
    advice = brief.recommendations
    # The band comes from the same salaries as this insight, so it has the same confidence.
    band_tag = next(
        (f" **[{item.confidence}]**" for item in brief.insights if item.evidence == "salary"), ""
    )
    return [
        f"- Salary band: {format_band(advice.salary_band)}{band_tag}",
        f"- Top skills: {', '.join(advice.top_skills) or 'not enough data'}",
    ]


def nested_list(heading: str, items: list[str]) -> list[str]:
    """Return a heading with its items below it, or "none"."""
    return [f"- {heading}:" + ("" if items else " none"), *(f"  - {item}" for item in items)]


def format_api_calls(notes: RunNotes) -> str:
    """Show the number of API calls, and why there may be none."""
    return f"{notes.api_calls}{' (served from cache)' if notes.served_from_cache else ''}"


def to_markdown(brief: MarketBrief) -> str:
    """Write the brief as Markdown."""
    advice, outlook, notes = brief.recommendations, brief.hiring_outlook, brief.run_notes
    questions = [
        f"{question} → {answer.strip() or '(no answer)'}"
        for question, answer in zip(notes.questions_asked, notes.answers_given)
    ]
    preferences = [
        *(f"saved: {text}" for text in notes.preferences_saved),
        *(f"used: {text}" for text in notes.preferences_used),
    ]
    lines = [
        f"# Market brief: {advice.job_title}",
        "",
        brief.summary,
        "",
        f"## Hiring outlook: {outlook.label} **[{outlook.confidence}]**",
        "",
        outlook.reason,
        "",
        "## Insights",
        "",
        "Tags show the confidence, the number of postings behind the finding, and its source.",
        "",
        *(f"- {format_tag(item)} {item.text}" for item in brief.insights),
        "",
        "## Recommendations",
        "",
        f"- Job title: {advice.job_title}",
        *format_advice(brief),
        "",
        "## Run notes",
        "",
        f"- Data source: {notes.data_source}",
        f"- Time window: {notes.time_window}",
        f"- Postings analysed: {notes.postings_analysed:,}",
        f"- Postings dropped: {', '.join(notes.postings_dropped) or 'none'}",
        f"- API calls: {format_api_calls(notes)}",
        *nested_list("Questions and answers", questions),
        *nested_list("Plan review", notes.plan_review),
        *nested_list("Saved preferences", preferences),
        *nested_list("Assumptions", notes.assumptions),
        *nested_list("Problems", notes.problems),
    ]
    return "\n".join(lines) + "\n"


def save_brief(
    brief: MarketBrief, request: HiringRequest, sample_name: str | None = None
) -> Path:
    """Write brief.json and brief.md, and return their folder.

    This is samples/<sample_name>/ if a name is given, and otherwise output/<slug>/.
    The same name or request always uses the same folder, so a new run replaces the old brief.
    """
    folder = SAMPLES_DIR / sample_name if sample_name else OUTPUT_DIR / slugify(request)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "brief.json").write_text(brief.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (folder / "brief.md").write_text(to_markdown(brief), encoding="utf-8")
    return folder
