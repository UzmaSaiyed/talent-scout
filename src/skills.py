"""Merge and count the extracted skills. Pure functions, no LLM."""

from collections import Counter
from typing import Any

from src.fetch import clean
from src.stats import confidence, share_confidence_reason, share_is_consistent

TOP_SKILLS = 15
# A skill named only in the part Adzuna cuts off is never counted.
SHARE_CAVEAT = "descriptions are truncated, so shares are a lower bound."

# Other spellings of the same skill, in lowercase. Only true synonyms belong here: "mysql"
# is not "sql", for example. "c" is not "c++" either, but "c/c++" asks for C++ as well.
ALIASES = {
    "c/c++": "c++",
    "c / c++": "c++",
    "cpp": "c++",
    "c sharp": "c#",
    "csharp": "c#",
    "dotnet": ".net",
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
    "node js": "node.js",
    "nextjs": "next.js",
    "reactjs": "react",
    "react.js": "react",
    "react js": "react",
    "vuejs": "vue",
    "vue.js": "vue",
    "k8s": "kubernetes",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "amazon web services": "aws",
    "amazon aws": "aws",
    "aws services": "aws",
    "aws cloud": "aws",
    "google cloud platform": "gcp",
    "google cloud": "gcp",
    "microsoft azure": "azure",
    "azure cloud": "azure",
}

# The proper way to write common skills, by their normalised name. Every target in ALIASES is
# here, because postings may use only an alias, which gives no spelling to copy.
DISPLAY_NAMES = {
    name.lower(): name
    for name in (
        ".NET",
        "AWS",
        "Azure",
        "C",
        "C#",
        "C++",
        "CSS",
        "Databricks",
        "DAX",
        "Docker",
        "Excel",
        "GCP",
        "Git",
        "Go",
        "HTML",
        "Java",
        "JavaScript",
        "Kafka",
        "Kubernetes",
        "Linux",
        "Looker",
        "Microsoft Office",
        "MongoDB",
        "MySQL",
        "Next.js",
        "Node.js",
        "NoSQL",
        "NumPy",
        "Oracle",
        "pandas",
        "PL/SQL",
        "PostgreSQL",
        "Power BI",
        "Power Query",
        "PowerPoint",
        "PySpark",
        "Python",
        "R",
        "React",
        "Ruby",
        "Rust",
        "Salesforce",
        "SAP",
        "SAS",
        "Scala",
        "scikit-learn",
        "Snowflake",
        "Spark",
        "SQL",
        "SQL Server",
        "Tableau",
        "Terraform",
        "TypeScript",
        "VBA",
        "Vue",
        "Word",
    )
}

# Words too general to advertise or search for. The extraction prompt already excludes them;
# this catches the ones the model returns anyway. Compared after normalise_skill().
STOPLIST = frozenset(
    (
        "ai",
        "analysis",
        "analytics",
        "api",
        "apis",
        "artificial intelligence",
        "communication",
        "communication skills",
        "data",
        "data analysis",
        "data analytics",
        "erp",
        "leadership",
        "problem solving",
        "problem-solving",
        "teamwork",
        "upi",
    )
)


def normalise_skill(name: str) -> str:
    """Return one spelling for a skill, so that its variants are counted together."""
    key = clean(name)
    return ALIASES.get(key, key)


def top_skills(skills_by_posting: list[list[str]], n: int = TOP_SKILLS) -> list[dict[str, Any]]:
    """Return the skills named in the most postings, with count, share, confidence and label.

    Takes one list of skills per analysed posting, including empty lists: those postings
    count towards the share. Words on the STOPLIST are left out, so every later step sees
    only concrete skills.
    """
    total = len(skills_by_posting)
    counts: Counter[str] = Counter()
    spellings: Counter[str] = Counter()
    for skills in skills_by_posting:
        # A set, so "Postgres" and "PostgreSQL" in one posting count once.
        counts.update({normalise_skill(skill) for skill in skills} - STOPLIST - {""})
        spellings.update({" ".join(skill.split()) for skill in skills})
    # Ties are sorted by name, so the result does not depend on the search order.
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [
        describe_skill(skill, count, total) | {"label": skill_label(skill, spellings)}
        for skill, count in ranked[:n]
    ]


def skill_label(skill: str, spellings: Counter[str]) -> str:
    """Return the proper way to write a skill, e.g. "SQL" for "sql".

    A skill that is not in DISPLAY_NAMES is written the way most postings write it.
    """
    if skill in DISPLAY_NAMES:
        return DISPLAY_NAMES[skill]
    # Aliases do not count: "Postgres" is not a spelling of "postgresql".
    found = [name for name in spellings if clean(name) == skill]
    # Ties go to the first in sort order, which puts capitals before lowercase.
    return min(found, key=lambda name: (-spellings[name], name), default=skill)


def describe_skill(skill: str, count: int, total: int) -> dict[str, Any]:
    """Return a skill's count, its share of all analysed postings, and the confidence.

    The confidence is never High; see SHARE_CAVEAT.
    """
    share = count / total
    rating = confidence(total, share_is_consistent(share, total))
    reason = share_confidence_reason(share, total)
    # More postings make the share more precise, but do not bring back the missing text.
    if rating == "High":
        rating, reason = "Medium", f"{reason}; capped at Medium"
    return {
        "skill": skill,
        "count": count,
        "share": share,
        "confidence": rating,
        "confidence_reason": reason,
    }
