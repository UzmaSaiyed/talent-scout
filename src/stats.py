"""Numbers for the brief, computed from the postings. Pure functions, no LLM."""

import math
import re
from collections import Counter
from datetime import datetime, timedelta
from statistics import quantiles
from typing import Any, Literal

from src.fetch import clean
from src.state import Posting

Period = Literal["hour", "day", "month", "year"]

PERIODS_PER_YEAR: dict[Period, int] = {"hour": 2080, "day": 260, "month": 12, "year": 1}

# Adzuna gives pay in the currency of the country searched, but does not name it.
COUNTRY_CURRENCY = {
    **dict.fromkeys(("at", "be", "de", "es", "fr", "it", "nl"), "EUR"),
    "au": "AUD",
    "br": "BRL",
    "ca": "CAD",
    "ch": "CHF",
    "gb": "GBP",
    "in": "INR",
    "mx": "MXN",
    "nz": "NZD",
    "pl": "PLN",
    "sg": "SGD",
    "us": "USD",
    "za": "ZAR",
}

# Pay below these limits is read as hourly, daily or monthly; anything higher is annual.
# They are rough: very high hourly pay looks like low daily pay. That is why the posting's
# own wording is checked first.
SIZE_LIMITS: dict[str, tuple[float, float, float]] = {
    **dict.fromkeys(("AUD", "CAD", "EUR", "GBP", "NZD", "USD"), (150, 1_500, 10_000)),
    "BRL": (150, 1_200, 18_000),
    "CHF": (150, 1_500, 20_000),
    "INR": (1_000, 10_000, 100_000),
    "MXN": (300, 3_000, 60_000),
    "PLN": (200, 2_500, 35_000),
    "SGD": (150, 1_000, 18_000),
    "ZAR": (500, 4_000, 50_000),
}
# Annual pay above this many times the lowest believable salary means the period is wrong.
MAX_TIMES_LOWEST_SALARY = 50

# An amount followed by its period, e.g. "1,50,000 per month", "25/hr" or "50k p.a.".
AMOUNT_WITH_PERIOD = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)\s*(k)?\s*(?:[a-z]{3}\s+|[€£]\s*)?"
    r"(?:(?:/|per\s|an?\s|p\.?)\s*(hour|hr|h|day|d|month|mo|m|year|yr|annum|a)"
    r"|(hourly|daily|monthly|yearly|annually))\b",
    re.IGNORECASE,
)
PERIOD_BY_LETTER: dict[str, Period] = {
    "h": "hour",
    "d": "day",
    "m": "month",
    "y": "year",
    "a": "year",
}
# Words about pay in general. A bare "daily" or "monthly" is left out, because it usually
# describes the work, e.g. "monthly reports".
PERIOD_WORDS: dict[Period, re.Pattern[str]] = {
    "hour": re.compile(r"\bper hour\b|/\s?(hour|hr)\b|\bhourly (rate|pay|wage)", re.I),
    "day": re.compile(r"\bper day\b|/\s?day\b|\b(day|daily) (rate|pay|wage)", re.I),
    "month": re.compile(r"\bper month\b|/\s?month\b|\bmonthly (salary|rate|pay|wage)", re.I),
}

# Returned instead of a ranking when no employer has more than one posting.
NO_DOMINANT_EMPLOYER = "no_dominant_employer"

# Fewer salaries than this say nothing about a market, so no median is given.
MIN_SALARIES = 3
# Postings needed for Medium and High confidence; see confidence().
MEDIUM_MIN_N = 10
HIGH_MIN_N = 30
MAX_PAY_SPREAD = 0.5
MAX_SHARE_MARGIN = 0.15
# Number of standard errors on each side of a 95% interval.
Z_95 = 1.96


def period_next_to_amount(posting: Posting) -> Period | None:
    """Return the period the posting's text gives for its own salary_min or salary_max."""
    for text in (posting.title, posting.description):
        for amount, thousands, unit, adverb in AMOUNT_WITH_PERIOD.findall(text):
            value = float(amount.replace(",", "")) * (1000 if thousands else 1)
            # Other amounts in the text, such as an allowance, say nothing about this one.
            if value in (posting.salary_min, posting.salary_max):
                return PERIOD_BY_LETTER[(unit or adverb)[0].lower()]
    return None


def detect_period(posting: Posting, amount: float, currency: str) -> Period:
    """Work out what period the pay covers, because Adzuna has no field for it."""
    stated = period_next_to_amount(posting)
    if stated:
        return stated

    hourly_limit, daily_limit, monthly_limit = SIZE_LIMITS[currency]
    # Checked before the general wording, which may describe the work instead of the pay.
    if amount >= monthly_limit:
        return "year"

    text = f"{posting.title} {posting.description}"
    for period, words in PERIOD_WORDS.items():
        annual = amount * PERIODS_PER_YEAR[period]
        # Rejects "8 hours per day" as the period of an hourly salary.
        believable = monthly_limit <= annual <= monthly_limit * MAX_TIMES_LOWEST_SALARY
        if believable and words.search(text):
            return period

    if amount < hourly_limit:
        return "hour"
    return "day" if amount < daily_limit else "month"


def normalize_salary(posting: Posting, currency: str | None) -> float | None:
    """Return the midpoint of the salary range as annual pay, or None if not usable.

    Predicted salaries are skipped, because they are Adzuna's estimates. A range with a
    missing end is skipped too: Adzuna sends 0 for an unstated minimum, and a midpoint
    with 0 would halve the pay. Without a known currency the period cannot be judged.
    """
    if currency not in SIZE_LIMITS:
        return None
    if posting.salary_is_predicted or not posting.salary_min or not posting.salary_max:
        return None
    midpoint = (posting.salary_min + posting.salary_max) / 2
    return midpoint * PERIODS_PER_YEAR[detect_period(posting, midpoint, currency)]


def discloses_salary(posting: Posting) -> bool:
    """Tell whether the employer gave at least one end of the salary range."""
    return not posting.salary_is_predicted and bool(posting.salary_min or posting.salary_max)


def salary_summary(postings: list[Posting], currency: str | None) -> dict[str, Any]:
    """Summarise annual pay. Median and percentiles are None under 3 usable salaries.

    n_with_salary counts the salaries behind the median. n_missing_end counts the postings
    left out of it because one end of the range is 0 or missing. They still count in
    n_disclosed and disclosure_share, because the employer did give some pay information.
    """
    midpoints = [normalize_salary(posting, currency) for posting in postings]
    salaries = [salary for salary in midpoints if salary is not None]
    p25 = median = p75 = None
    if len(salaries) >= MIN_SALARIES:
        # "inclusive" keeps the percentiles within the salaries seen.
        p25, median, p75 = quantiles(salaries, n=4, method="inclusive")
    disclosed = [posting for posting in postings if discloses_salary(posting)]
    missing_end = [job for job in disclosed if not (job.salary_min and job.salary_max)]
    return {
        "median": median,
        "p25": p25,
        "p75": p75,
        "n_with_salary": len(salaries),
        "n_missing_end": len(missing_end),
        "n_disclosed": len(disclosed),
        "disclosure_share": len(disclosed) / len(postings) if postings else None,
    }


def recency(postings: list[Posting], now: datetime) -> dict[str, Any]:
    """Count recent postings. The windows overlap: 30 days includes the last 7."""
    dates = [posting.created for posting in postings]
    counts = {
        f"last_{days}_days": sum(date >= now - timedelta(days=days) for date in dates)
        for days in (7, 14, 30)
    }
    return counts | {
        "newest": max(dates).date().isoformat() if dates else None,
        "oldest": min(dates).date().isoformat() if dates else None,
    }


def top_employers(
    postings: list[Posting], n: int = 5
) -> list[dict[str, Any]] | Literal["no_dominant_employer"]:
    """Return the employers with the most postings, or a flag if none has more than one.

    Unnamed employers are left out. The list is empty when no posting names its employer.
    """
    counts: Counter[str] = Counter()
    names: dict[str, str] = {}
    for posting in postings:
        key = clean(posting.company)
        if key:
            counts[key] += 1
            names.setdefault(key, posting.company)
    # With one posting each, a "top 5" would only be the first five names in the alphabet.
    if counts and max(counts.values()) == 1:
        return NO_DOMINANT_EMPLOYER
    # Ties are sorted by name, so the result does not depend on the search order.
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [{"company": names[key], "count": count} for key, count in ranked[:n]]


def pay_spread(summary: dict[str, Any]) -> float | None:
    """Return IQR/median: how wide the middle half of salaries is."""
    if summary["median"] is None:
        return None
    return (summary["p75"] - summary["p25"]) / summary["median"]


def pay_is_consistent(summary: dict[str, Any]) -> bool:
    """Tell whether the middle half of salaries is close together: IQR/median <= 0.5."""
    spread = pay_spread(summary)
    return spread is not None and spread <= MAX_PAY_SPREAD


def share_interval(share: float | None, n: int) -> tuple[float, float] | None:
    """Return the 95% Wilson score interval of a share of n postings.

    The normal margin of error is 0 for a share of 0% or 100%, as if even 3 postings
    proved it. The Wilson interval still has a width there, and stays within 0 to 1.
    """
    if share is None or n == 0:
        return None
    z2 = Z_95**2
    centre = (share + z2 / (2 * n)) / (1 + z2 / n)
    half_width = Z_95 * math.sqrt(share * (1 - share) / n + z2 / (4 * n**2)) / (1 + z2 / n)
    # Rounding can put the ends just outside the possible values.
    return max(0.0, centre - half_width), min(1.0, centre + half_width)


def share_margin(share: float | None, n: int) -> float | None:
    """Return half the width of the share's 95% Wilson interval.

    The interval is not centred on the share, so this measures precision only: share ±
    margin is not the interval.
    """
    interval = share_interval(share, n)
    return None if interval is None else (interval[1] - interval[0]) / 2


def share_is_consistent(share: float | None, n: int) -> bool:
    """Tell whether the share's 95% Wilson interval has a half-width of at most 15 points."""
    margin = share_margin(share, n)
    return margin is not None and margin <= MAX_SHARE_MARGIN


def confidence(n: int, consistency: bool) -> Literal["High", "Medium", "Low"]:
    """Rate how far a number based on n postings can be trusted.

    - Low: n < 10. One or two unusual postings can change the result.
    - Medium: n is 10 to 29, or n >= 30 but the data is not consistent.
    - High: n >= 30, a common rule of thumb for a stable average, and consistent data.

    Consistency is checked separately, because a large sample can still disagree:
    - pay (pay_is_consistent): IQR/median <= 0.5, so the middle half of salaries spans at
      most half the median.
    - shares (share_is_consistent): half the width of the 95% Wilson score interval is at
      most 15 points. A share near 50% needs 39 postings for that. Unlike the normal margin
      of error, Wilson also works for shares of 0% and 100%, where the normal one is always 0.
    """
    if n < MEDIUM_MIN_N:
        return "Low"
    return "High" if n >= HIGH_MIN_N and consistency else "Medium"


def size_reason(n: int, unit: str) -> str:
    """Explain what the sample size means for the confidence rating."""
    if n < MEDIUM_MIN_N:
        return f"{n} {unit}, fewer than the {MEDIUM_MIN_N} needed for Medium"
    if n < HIGH_MIN_N:
        return f"{n} {unit}, fewer than the {HIGH_MIN_N} needed for High"
    return f"{n} {unit}, enough for High"


def pay_confidence_reason(summary: dict[str, Any]) -> str:
    """Explain the pay confidence rating: sample size and spread."""
    size = size_reason(summary["n_with_salary"], "usable salaries")
    spread = pay_spread(summary)
    if spread is None:
        return f"{size}; too few for a median"
    verdict = "within" if pay_is_consistent(summary) else "above"
    return f"{size}; IQR/median is {spread:.3f}, {verdict} the {MAX_PAY_SPREAD} limit"


def share_confidence_reason(share: float | None, n: int) -> str:
    """Explain the confidence rating of a share: sample size and Wilson interval."""
    size = size_reason(n, "postings")
    interval = share_interval(share, n)
    if interval is None:
        return f"{size}; no share to rate"
    low, high = interval
    verdict = "within" if share_is_consistent(share, n) else "above"
    half_width, limit = share_margin(share, n) * 100, MAX_SHARE_MARGIN * 100
    return (
        f"{size}; 95% Wilson interval is {low:.1%} to {high:.1%}, "
        f"half-width {half_width:.1f} points, {verdict} the {limit:.0f} limit"
    )
