"""Merge and count the extracted skills. Pure functions, no LLM."""

from collections import Counter
from typing import Any

from src.fetch import clean
from src.stats import confidence, share_confidence_reason, share_is_consistent

TOP_SKILLS = 15

# Other spellings of the same skill, in lowercase. Only true synonyms belong here: "mysql"
# is not "sql", for example.
ALIASES = {
    "postgres": "postgresql",
    "postgre sql": "postgresql",
    "powerbi": "power bi",
    "power-bi": "power bi",
    "ms power bi": "power bi",
    "microsoft power bi": "power bi",
    "ms excel": "excel",
    "ms-excel": "excel",
    "microsoft excel": "excel",
    "ms word": "word",
    "microsoft word": "word",
    "ms powerpoint": "powerpoint",
    "microsoft powerpoint": "powerpoint",
    "ms office": "microsoft office",
    "ms sql": "sql server",
    "ms sql server": "sql server",
    "mssql": "sql server",
    "microsoft sql server": "sql server",
    "py": "python",
    "python3": "python",
    "python 3": "python",
    "js": "javascript",
    "ts": "typescript",
    "golang": "go",
    "nodejs": "node.js",
    "node": "node.js",
    "reactjs": "react",
    "react.js": "react",
    "k8s": "kubernetes",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "amazon web services": "aws",
    "google cloud platform": "gcp",
    "google cloud": "gcp",
    "microsoft azure": "azure",
}


def normalise_skill(name: str) -> str:
    """Return one spelling for a skill, so that its variants are counted together."""
    key = clean(name)
    return ALIASES.get(key, key)


def top_skills(skills_by_posting: list[list[str]], n: int = TOP_SKILLS) -> list[dict[str, Any]]:
    """Return the skills named in the most postings, with count, share and confidence.

    Takes one list of skills per analysed posting, including empty lists: those postings
    count towards the share.
    """
    total = len(skills_by_posting)
    counts: Counter[str] = Counter()
    for skills in skills_by_posting:
        # A set, so "Postgres" and "PostgreSQL" in one posting count once.
        counts.update({normalise_skill(skill) for skill in skills} - {""})
    # Ties are sorted by name, so the result does not depend on the search order.
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [describe_skill(skill, count, total) for skill, count in ranked[:n]]


def describe_skill(skill: str, count: int, total: int) -> dict[str, Any]:
    """Return a skill's count, its share of all analysed postings, and the confidence."""
    share = count / total
    return {
        "skill": skill,
        "count": count,
        "share": share,
        "confidence": confidence(total, share_is_consistent(share, total)),
        "confidence_reason": share_confidence_reason(share, total),
    }
