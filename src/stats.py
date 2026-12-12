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

# Fewer salaries than this say nothing about a market, so no median is given.
MIN_SALARIES = 3
MAX_PAY_SPREAD = 0.5
MAX_SHARE_MARGIN = 0.15
# Number of standard errors in a 95% margin of error.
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

    n_with_salary counts the salaries behind the median. disclosure_share also includes
    postings that give only one end of the range, so it can cover more postings.
    """
    midpoints = [normalize_salary(posting, currency) for posting in postings]
    salaries = [salary for salary in midpoints if salary is not None]
    p25 = median = p75 = None
    if len(salaries) >= MIN_SALARIES:
        # "inclusive" keeps the percentiles within the salaries seen.
        p25, median, p75 = quantiles(salaries, n=4, method="inclusive")
    disclosed = sum(discloses_salary(posting) for posting in postings)
    return {
        "median": median,
        "p25": p25,
        "p75": p75,
        "n_with_salary": len(salaries),
        "disclosure_share": disclosed / len(postings) if postings else None,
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


def top_employers(postings: list[Posting], n: int = 5) -> list[dict[str, Any]]:
    """Return the employers with the most postings. Unnamed employers are left out."""
    counts: Counter[str] = Counter()
    names: dict[str, str] = {}
    for posting in postings:
        key = clean(posting.company)
        if key:
            counts[key] += 1
            names.setdefault(key, posting.company)
    # Ties are sorted by name, so the result does not depend on the search order.
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [{"company": names[key], "count": count} for key, count in ranked[:n]]


def pay_is_consistent(summary: dict[str, Any]) -> bool:
    """Tell whether the middle half of salaries is close together: IQR/median <= 0.5."""
    if summary["median"] is None:
        return False
    return (summary["p75"] - summary["p25"]) / summary["median"] <= MAX_PAY_SPREAD


def share_is_consistent(share: float | None, n: int) -> bool:
    """Tell whether a share of n postings has a 95% margin of error within 15 points."""
    if share is None or n == 0:
        return False
    return Z_95 * math.sqrt(share * (1 - share) / n) <= MAX_SHARE_MARGIN


def confidence(n: int, consistency: bool) -> Literal["High", "Medium", "Low"]:
    """Rate how far a number based on n postings can be trusted.

    - Low: n < 10. One or two unusual postings can change the result.
    - Medium: n is 10 to 29, or n >= 30 but the data is not consistent.
    - High: n >= 30, a common rule of thumb for a stable average, and consistent data.

    Consistency is checked separately, because a large sample can still disagree:
    - pay (pay_is_consistent): IQR/median <= 0.5, so the middle half of salaries spans at
      most half the median.
    - shares (share_is_consistent): the 95% margin of error is at most 15 points. A share
      near 50% needs about 43 postings for that.
    """
    if n < 10:
        return "Low"
    return "High" if n >= 30 and consistency else "Medium"
