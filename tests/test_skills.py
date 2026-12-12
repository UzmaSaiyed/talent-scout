import pytest

from src.skills import ALIASES, normalise_skill, top_skills
from src.stats import share_confidence_reason


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Postgres", "postgresql"),
        ("PowerBI", "power bi"),
        ("Power  BI ", "power bi"),
        ("MS Excel", "excel"),
        ("py", "python"),
        ("MySQL", "mysql"),  # a different product from SQL
        ("C++", "c++"),
        ("  ", ""),
    ],
)
def test_normalise_skill(name, expected):
    assert normalise_skill(name) == expected


def test_aliases_are_lowercase_and_never_chained():
    for alias, target in ALIASES.items():
        assert alias == alias.lower()
        # Only one lookup is made, so a target must not be an alias itself.
        assert target not in ALIASES


def test_top_skills_counts_each_skill_once_per_posting():
    skills = [["Postgres", "PostgreSQL", "postgres", " "], ["PostgreSQL", "SQL"], [], []]
    result = top_skills(skills)
    counted = [(item["skill"], item["count"], item["share"]) for item in result]
    assert counted == [("postgresql", 2, 0.5), ("sql", 1, 0.25)]


def test_top_skills_keeps_fifteen_and_sorts_ties_by_name():
    names = [f"skill {number:02}" for number in range(20)]
    result = top_skills([names[::-1], ["skill 19"]])
    assert [item["skill"] for item in result] == ["skill 19", *names[:14]]


@pytest.mark.parametrize(
    "count, total, expected",
    [
        (5, 9, "Low"),
        (10, 20, "Medium"),
        (15, 30, "Medium"),  # enough postings, but the half-width is 17 points
        (3, 30, "High"),  # half-width of 11 points
        (30, 30, "High"),
        (50, 100, "High"),
    ],
)
def test_share_confidence_uses_the_wilson_interval(count, total, expected):
    item = top_skills([["SQL"]] * count + [[]] * (total - count))[0]
    assert item["confidence"] == expected
    assert item["confidence_reason"] == share_confidence_reason(count / total, total)


@pytest.mark.parametrize("skills", [[], [[], []]])
def test_top_skills_without_skills(skills):
    assert top_skills(skills) == []
