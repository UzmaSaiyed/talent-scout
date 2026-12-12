from datetime import datetime, timedelta, timezone

import pytest

from src.fetch import parse_postings
from src.state import Posting
from src.stats import (
    NO_DOMINANT_EMPLOYER,
    COUNTRY_CURRENCY,
    SIZE_LIMITS,
    confidence,
    detect_period,
    discloses_salary,
    normalize_salary,
    pay_confidence_reason,
    pay_is_consistent,
    pay_spread,
    period_next_to_amount,
    recency,
    salary_summary,
    share_confidence_reason,
    share_interval,
    share_is_consistent,
    share_margin,
    size_reason,
    top_employers,
)
from src.tools import SUPPORTED_COUNTRIES

NOW = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)
NO_PAY = {"median": None, "p25": None, "p75": None}


def job(low=None, high=None, **changes):
    """Build a posting with this salary range."""
    values = {
        "id": "1",
        "title": "Data Analyst",
        "created": NOW,
        "description": "SQL",
        "redirect_url": "https://example.com/1",
        "salary_min": low,
        "salary_max": high,
    }
    return Posting(**(values | changes))


def test_summary_without_postings():
    expected = NO_PAY | {"n_with_salary": 0, "n_missing_end": 0, "n_disclosed": 0}
    expected["disclosure_share"] = None
    assert salary_summary([], "USD") == expected


def test_summary_without_salaries():
    expected = NO_PAY | {"n_with_salary": 0, "n_missing_end": 0, "n_disclosed": 0}
    expected["disclosure_share"] = 0
    assert salary_summary([job()] * 5, "USD") == expected


def test_summary_of_one_posting():
    expected = NO_PAY | {"n_with_salary": 1, "n_missing_end": 0, "n_disclosed": 1}
    expected["disclosure_share"] = 1
    assert salary_summary([job(50_000, 70_000)], "USD") == expected


def test_summary_needs_three_salaries():
    assert salary_summary([job(50_000, 50_000)] * 2, "USD")["median"] is None
    assert salary_summary([job(50_000, 50_000)] * 3, "USD")["median"] == 50_000


def test_summary_of_hourly_pay_only():
    summary = salary_summary([job(20, 20), job(25, 35), job(40, 40)], "USD")
    assert summary == {
        "median": 30 * 2080,
        "p25": 25 * 2080,
        "p75": 35 * 2080,
        "n_with_salary": 3,
        "n_missing_end": 0,
        "n_disclosed": 3,
        "disclosure_share": 1,
    }


def test_summary_of_mixed_pay():
    # Hourly, daily, monthly and annual.
    paid = [job(amount, amount) for amount in (25, 250, 5_000, 70_000)]
    summary = salary_summary([*paid, job()], "USD")
    # Annual values: 52,000, 65,000, 60,000 and 70,000.
    assert summary["median"] == 62_500
    assert (summary["n_with_salary"], summary["disclosure_share"]) == (4, 0.8)


def test_summary_excludes_predicted_salaries():
    predicted = job(500_000, 500_000, salary_is_predicted=True)
    summary = salary_summary([job(50_000, 50_000)] * 3 + [predicted], "USD")
    assert summary["median"] == summary["p75"] == 50_000
    assert (summary["n_with_salary"], summary["disclosure_share"]) == (3, 0.75)


def test_summary_of_fixture(adzuna_response):
    postings = parse_postings(adzuna_response["results"])[0]
    summary = salary_summary(postings, "INR")
    # 26 of 50 give a salary, but 5 of those have 0 as their minimum.
    assert (summary["n_with_salary"], summary["disclosure_share"]) == (21, 0.52)
    assert (summary["n_missing_end"], summary["n_disclosed"]) == (5, 26)
    assert summary["p25"] < summary["median"] < summary["p75"]


@pytest.mark.parametrize(
    "low, high, disclosed",
    [(0, 500_000, True), (None, 500_000, True), (500_000, None, True), (0, 0, False)],
)
def test_salary_with_an_end_missing_has_no_midpoint(low, high, disclosed):
    assert normalize_salary(job(low, high), "INR") is None
    assert discloses_salary(job(low, high)) is disclosed
    assert salary_summary([job(low, high)], "INR")["n_missing_end"] == int(disclosed)


def test_predicted_salary_is_not_counted_as_missing_an_end():
    predicted = job(0, 500_000, salary_is_predicted=True)
    assert salary_summary([predicted], "INR")["n_missing_end"] == 0


def test_normalize_salary_needs_a_known_currency():
    assert normalize_salary(job(50_000, 50_000), None) is None


@pytest.mark.parametrize(
    "amount, currency, period",
    [
        (149, "USD", "hour"),
        (150, "USD", "day"),
        (1_500, "USD", "month"),
        (10_000, "USD", "year"),
        (500, "INR", "hour"),
        (5_000, "INR", "day"),
        (50_000, "INR", "month"),
        (100_000, "INR", "year"),
    ],
)
def test_period_from_size(amount, currency, period):
    assert detect_period(job(amount, amount), amount, currency) == period


@pytest.mark.parametrize(
    "text, low, high, period",
    [
        ("Pay: ₹1,50,000 per month", 150_000, 150_000, "month"),
        ("$25 - $30/hr", 25, 30, "hour"),
        ("£200 a day", 200, 200, "day"),
        ("50k p.a.", 50_000, 60_000, "year"),
        ("INR 80000 INR per month", 80_000, 80_000, "month"),
        ("300 daily", 300, 300, "day"),
        ("Allowance of 100 per day", 50_000, 60_000, None),
        ("30 people, paid per hour", 30, 30, None),
        ("30 annual events", 30, 30, None),
    ],
)
def test_period_next_to_amount(text, low, high, period):
    assert period_next_to_amount(job(low, high, description=text)) == period
    assert period_next_to_amount(job(low, high, title=text)) == period


def test_stated_period_beats_size():
    posting = job(150_000, 150_000, description="Salary 1,50,000 per month")
    assert normalize_salary(posting, "INR") == 1_800_000


@pytest.mark.parametrize(
    "text, amount, period",
    [
        ("We serve 100M daily ad impressions, paid per hour", 60_000, "year"),
        ("Competitive hourly rate", 160, "hour"),
        ("Great day rate", 140, "day"),
        ("8 hours per day", 25, "hour"),  # 25 a day would be unbelievably low
        ("Prepare monthly reports", 1_000, "day"),
        ("Monthly salary", 1_000, "month"),
        ("Handle 20 calls per hour", 3_000, "month"),  # 3,000 an hour would be too high
    ],
)
def test_period_from_general_wording(text, amount, period):
    assert detect_period(job(amount, amount, description=text), amount, "USD") == period


def test_every_supported_country_has_a_currency_and_limits():
    assert set(COUNTRY_CURRENCY) == SUPPORTED_COUNTRIES
    assert set(COUNTRY_CURRENCY.values()) == set(SIZE_LIMITS)


def test_recency_windows_overlap_and_include_the_limit():
    ages = [0, 7, 8, 14, 30, 31]
    postings = [job(created=NOW - timedelta(days=age)) for age in ages]
    assert recency(postings, NOW) == {
        "last_7_days": 2,
        "last_14_days": 4,
        "last_30_days": 5,
        "newest": "2026-12-12",
        "oldest": "2026-11-11",
    }


def test_recency_of_one_and_no_postings():
    one = recency([job()], NOW)
    assert (one["last_7_days"], one["newest"], one["oldest"]) == (1, "2026-12-12", "2026-12-12")
    none = recency([], NOW)
    assert (none["last_30_days"], none["newest"], none["oldest"]) == (0, None, None)


def test_top_employers_groups_spellings_and_skips_unnamed():
    names = ["Zeta", "Acme", "ACME ", None, "Beta", " "]
    postings = [job(company=name) for name in names]
    assert top_employers(postings, n=2) == [
        {"company": "Acme", "count": 2},
        {"company": "Beta", "count": 1},
    ]
    assert len(top_employers(postings)) == 3


@pytest.mark.parametrize(
    "names, expected",
    [
        (["Zeta"], NO_DOMINANT_EMPLOYER),
        (["Zeta", "Acme", None, None], NO_DOMINANT_EMPLOYER),
        (["Zeta", "Zeta"], [{"company": "Zeta", "count": 2}]),
        # Nobody is named, which is missing data rather than an even spread.
        ([None, " "], []),
        ([], []),
    ],
)
def test_top_employers_flags_when_none_has_two_postings(names, expected):
    assert top_employers([job(company=name) for name in names]) == expected


@pytest.mark.parametrize(
    "p25, median, p75, expected",
    [(75, 100, 125, True), (74, 100, 125, False), (None, None, None, False)],
)
def test_pay_is_consistent(p25, median, p75, expected):
    assert pay_is_consistent({"p25": p25, "median": median, "p75": p75}) is expected


@pytest.mark.parametrize(
    "share, n, expected",
    [
        (0.5, 38, False),
        (0.5, 39, True),
        (0.1, 30, True),
        (1, 3, False),  # all of 3 postings prove little; the normal margin would be 0
        (None, 0, False),
        (0.5, 0, False),
    ],
)
def test_share_is_consistent(share, n, expected):
    assert share_is_consistent(share, n) is expected


@pytest.mark.parametrize(
    "n, consistent, expected",
    [
        (0, False, "Low"),
        (9, True, "Low"),
        (10, False, "Medium"),
        (29, True, "Medium"),
        (30, True, "High"),
        (30, False, "Medium"),
    ],
)
def test_confidence(n, consistent, expected):
    assert confidence(n, consistent) == expected


def test_pay_spread_and_share_margin():
    assert pay_spread({"p25": 75, "median": 100, "p75": 125}) == 0.5
    assert pay_spread(NO_PAY) is None
    assert share_margin(0.5, 100) == pytest.approx(0.0962, abs=1e-4)
    assert share_margin(1, 30) == pytest.approx(0.0568, abs=1e-4)
    assert share_margin(None, 0) is None


@pytest.mark.parametrize(
    "share, n, low, high",
    [(0, 30, 0, 0.1135), (1, 30, 0.8865, 1), (0.5, 100, 0.4038, 0.5962), (0.1, 30, 0.0346, 0.2562)],
)
def test_share_interval(share, n, low, high):
    assert share_interval(share, n) == pytest.approx((low, high), abs=1e-4)


@pytest.mark.parametrize("share", [0, 1])
def test_share_interval_stays_between_0_and_1(share):
    for n in range(1, 200):
        low, high = share_interval(share, n)
        assert 0 <= low < high <= 1


@pytest.mark.parametrize("share, n", [(None, 0), (None, 5), (0.5, 0)])
def test_share_interval_without_data(share, n):
    assert share_interval(share, n) is None


@pytest.mark.parametrize(
    "n, expected",
    [
        (9, "9 jobs, fewer than the 10 needed for Medium"),
        (10, "10 jobs, fewer than the 30 needed for High"),
        (30, "30 jobs, enough for High"),
    ],
)
def test_size_reason(n, expected):
    assert size_reason(n, "jobs") == expected


@pytest.mark.parametrize(
    "pay, n, expected",
    [
        (NO_PAY, 2, "too few for a median"),
        ({"p25": 75, "median": 100, "p75": 125}, 30, "IQR/median is 0.500, within the 0.5 limit"),
        ({"p25": 50, "median": 100, "p75": 130}, 30, "IQR/median is 0.800, above the 0.5 limit"),
    ],
)
def test_pay_confidence_reason(pay, n, expected):
    assert pay_confidence_reason(pay | {"n_with_salary": n}).endswith(expected)


@pytest.mark.parametrize(
    "share, n, expected",
    [
        (None, 0, "no share to rate"),
        (0.5, 30, "interval is 33.2% to 66.8%, half-width 16.8 points, above the 15 limit"),
        (0.5, 100, "interval is 40.4% to 59.6%, half-width 9.6 points, within the 15 limit"),
        (1, 44, "interval is 92.0% to 100.0%, half-width 4.0 points, within the 15 limit"),
    ],
)
def test_share_confidence_reason(share, n, expected):
    assert share_confidence_reason(share, n).endswith(expected)
