from collections import Counter

import pytest

from src.skills import (
    ALIASES,
    DISPLAY_NAMES,
    STOPLIST,
    normalise_skill,
    skill_label,
    top_skills,
)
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
        ("C/C++", "c++"),
        ("C / C++", "c++"),
        ("cpp", "c++"),
        ("C", "c"),  # a different language from C++
        ("CSharp", "c#"),
        ("C Sharp", "c#"),
        ("dotnet", ".net"),
        ("JS", "javascript"),
        ("ts", "typescript"),
        ("K8s", "kubernetes"),
        ("Golang", "go"),
        ("Node", "node.js"),
        ("NodeJS", "node.js"),
        ("Node JS", "node.js"),
        ("NextJS", "next.js"),
        ("React JS", "react"),
        ("VueJS", "vue"),
        ("Vue.js", "vue"),
        ("AWS Services", "aws"),
        ("AWS Cloud", "aws"),
        ("Amazon AWS", "aws"),
        ("Azure Cloud", "azure"),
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


def test_display_names_cover_every_alias_target():
    assert set(ALIASES.values()) <= DISPLAY_NAMES.keys()
    # A name that normalise_skill() changes would never be looked up.
    assert all(normalise_skill(name) == name for name in DISPLAY_NAMES)


def test_top_skills_counts_each_skill_once_per_posting():
    skills = [["Postgres", "PostgreSQL", "postgres", " "], ["PostgreSQL", "SQL"], [], []]
    result = top_skills(skills)
    counted = [(item["skill"], item["count"], item["share"]) for item in result]
    assert counted == [("postgresql", 2, 0.5), ("sql", 1, 0.25)]


def test_top_skills_merges_c_and_cpp_spellings():
    result = top_skills([["C/C++", "C++"], ["C/C++"], ["C"]])
    assert [(item["skill"], item["count"]) for item in result] == [("c++", 2), ("c", 1)]


def test_top_skills_keeps_fifteen_and_sorts_ties_by_name():
    names = [f"skill {number:02}" for number in range(20)]
    result = top_skills([names[::-1], ["skill 19"]])
    assert [item["skill"] for item in result] == ["skill 19", *names[:14]]


@pytest.mark.parametrize(
    "count, total, expected, capped",
    [
        (5, 9, "Low", False),
        (9, 9, "Low", False),
        (10, 20, "Medium", False),
        (15, 30, "Medium", False),  # enough postings, but the half-width is 17 points
        (3, 30, "Medium", True),  # half-width of 11 points
        (30, 30, "Medium", True),
        (50, 100, "Medium", True),
    ],
)
def test_share_confidence_is_capped_at_medium(count, total, expected, capped):
    item = top_skills([["SQL"]] * count + [[]] * (total - count))[0]
    assert item["confidence"] == expected
    reason = share_confidence_reason(count / total, total)
    assert item["confidence_reason"] == reason + ("; capped at Medium" if capped else "")


def test_top_skills_leaves_out_generic_words():
    generic = ["AI", "api", "Data", "Analytics", "ERP", "UPI", " Communication "]
    result = top_skills([[*generic, "SQL"], generic])
    # The second posting names nothing concrete, but still counts towards the share.
    assert [(item["skill"], item["share"]) for item in result] == [("sql", 0.5)]


def test_generic_words_do_not_use_up_places():
    names = [f"skill {number:02}" for number in range(15)]
    assert len(top_skills([["ai", "api", *names]])) == 15


def test_stoplist_matches_normalised_names():
    # An entry that normalise_skill() changes would never match anything.
    assert all(normalise_skill(word) == word for word in STOPLIST)


@pytest.mark.parametrize("skills", [[], [[], []]])
def test_top_skills_without_skills(skills):
    assert top_skills(skills) == []


@pytest.mark.parametrize(
    "skill, spellings, label",
    [
        ("sql", {"sql": 5}, "SQL"),
        ("python", {"PYTHON": 5}, "Python"),
        ("java", {"java": 1}, "Java"),
        ("c++", {"C/C++": 5}, "C++"),  # named only by an alias
        ("power bi", {"PowerBI": 2}, "Power BI"),
        # Not in DISPLAY_NAMES, so the postings decide.
        ("dbt", {"dbt": 2, "DBT": 1}, "dbt"),
        ("dbt", {"dbt": 1, "DBT": 1}, "DBT"),
        ("dbt", {"dbt Labs": 5}, "dbt"),  # another name, not a spelling of this one
    ],
)
def test_skill_label(skill, spellings, label):
    assert skill_label(skill, Counter(spellings)) == label


def test_top_skills_have_display_names():
    result = top_skills([["Power  BI", "MS Excel"], ["Power BI"], ["PowerBI"]])
    assert [item["label"] for item in result] == ["Power BI", "Excel"]
