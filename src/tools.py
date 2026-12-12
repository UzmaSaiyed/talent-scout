"""The Adzuna job search tool, with a disk cache and an offline mode."""

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from langchain_core.tools import tool
from pydantic import ValidationError

from src.llm import ENV_PATH
from src.state import normalise_country

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "cache"
FIXTURES_DIR = ROOT / "tests" / "fixtures"
ADZUNA_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
# Every country Adzuna has job data for.
SUPPORTED_COUNTRIES = frozenset(
    "at au be br ca ch de es fr gb in it mx nl nz pl sg us za".split()
)
RESULTS_PER_PAGE = 50
TIMEOUT_SECONDS = 20
# One wait per retry, so this also sets the limit of 3 retries.
RETRY_DELAYS_SECONDS = (2, 4, 8)


class SearchError(Exception):
    """A search failure whose message is safe to show to the model and the user."""


class ApiError(SearchError):
    """A failure after a request was sent, so the search still used the API quota."""


def normalise_params(
    what: str, where: str, country: str, max_days_old: int, page: int
) -> dict[str, Any]:
    """Tidy the search values, so trivially different searches share a cache entry."""
    try:
        code = normalise_country(country)
    except ValueError as error:
        raise SearchError(str(error)) from error
    if code not in SUPPORTED_COUNTRIES:
        supported = ", ".join(sorted(SUPPORTED_COUNTRIES))
        raise SearchError(f"Adzuna has no data for country {code!r}. Supported: {supported}")
    return {
        "what": " ".join(what.lower().split()),
        "where": " ".join(where.lower().split()),
        "country": code,
        "max_days_old": max_days_old,
        "page": page,
    }


def cache_path(params: dict[str, Any]) -> Path:
    """Return the cache file for these search values."""
    # Hashed because the values can hold characters that are not allowed in file names.
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
    return CACHE_DIR / f"{key}.json"


def read_cache(params: dict[str, Any]) -> dict | None:
    """Return the saved response for this search, or None."""
    try:
        return json.loads(cache_path(params).read_text(encoding="utf-8"))["response"]
    # A damaged file counts as a miss, so it is fetched again and replaced.
    except (OSError, ValueError, KeyError, TypeError):
        return None


def write_cache(params: dict[str, Any], response: dict) -> None:
    """Save a response with its search values, which make the file readable by people."""
    path = cache_path(params)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"params": params, "response": response}, ensure_ascii=False)
    path.write_text(text, encoding="utf-8")


def read_fixture(params: dict[str, Any]) -> dict | None:
    """Return the saved test response recorded for this search, or None."""
    index = json.loads((FIXTURES_DIR / "index.json").read_text(encoding="utf-8"))
    for name, recorded in index.items():
        # Only the recorded values are compared. Fixtures saved without an age limit
        # leave out max_days_old, so they match any value.
        if all(params[key] == value for key, value in recorded.items()):
            return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))
    return None


def get_credentials() -> dict[str, str]:
    """Return the Adzuna keys in the form the API expects."""
    credentials = {
        "app_id": os.getenv("ADZUNA_APP_ID", "").strip(),
        "app_key": os.getenv("ADZUNA_APP_KEY", "").strip(),
    }
    if not all(credentials.values()):
        raise SearchError("ADZUNA_APP_ID or ADZUNA_APP_KEY is not set (add them to .env)")
    return credentials


def request_with_retry(url: str, query: dict[str, Any]) -> httpx.Response:
    """Call the API, retrying problems that often clear on their own."""
    # httpx puts the full URL, keys included, in its error messages, so every error
    # here gets a message of our own ("from None" also hides the original).
    # The final None marks the last attempt, which has no retry after it.
    for delay in (*RETRY_DELAYS_SECONDS, None):
        try:
            response = httpx.get(
                url,
                params=query,
                headers={"Accept": "application/json"},
                timeout=TIMEOUT_SECONDS,
            )
        except httpx.TimeoutException:
            problem = "Adzuna timed out"
        except httpx.HTTPError as error:
            raise ApiError(f"could not reach Adzuna ({type(error).__name__})") from None
        else:
            if response.is_success:
                return response
            problem = f"Adzuna returned HTTP {response.status_code}"
            if response.status_code != 429 and response.status_code < 500:
                raise ApiError(problem)
        if delay is not None:
            time.sleep(delay)
    raise ApiError(f"{problem} (gave up after {len(RETRY_DELAYS_SECONDS)} retries)")


def fetch_from_api(params: dict[str, Any]) -> dict:
    """Fetch one page of results from Adzuna."""
    credentials = get_credentials()
    query = credentials | {
        "what": params["what"],
        "max_days_old": params["max_days_old"],
        "results_per_page": RESULTS_PER_PAGE,
    }
    # Leaving "where" out searches the whole country.
    if params["where"]:
        query["where"] = params["where"]
    url = ADZUNA_URL.format(country=params["country"], page=params["page"])
    try:
        data = request_with_retry(url, query).json()
    except ValueError:
        raise ApiError("Adzuna sent a response that is not JSON") from None
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ApiError("Adzuna sent a response without a results list")
    for job in data["results"]:
        # These links carry our app ID and end up in the brief.
        if isinstance(job, dict) and isinstance(job.get("redirect_url"), str):
            job["redirect_url"] = job["redirect_url"].replace(credentials["app_id"], "REDACTED")
    return data


def find_jobs(params: dict[str, Any]) -> tuple[dict, str]:
    """Return the response for a search and its source: "cache", "fixture" or "API"."""
    cached = read_cache(params)
    if cached is not None:
        return cached, "cache"
    if os.getenv("ADZUNA_OFFLINE", "").strip() == "1":
        saved = read_fixture(params)
        if saved is None:
            raise SearchError("offline mode is on and this search is not saved")
        return saved, "fixture"
    response = fetch_from_api(params)
    write_cache(params, response)
    return response, "API"


def failed_search(used_api: bool) -> dict[str, Any]:
    """Return the artifact of a search that gave no results."""
    return {"source": None, "results": [], "total": None, "used_api": used_api}


# The model reads only the summary. The postings travel in the artifact, because
# 50 of them per call would fill the prompt.
@tool(response_format="content_and_artifact")
def search_jobs(
    what: str, where: str, country: str, max_days_old: int, page: int = 1
) -> tuple[str, dict[str, Any]]:
    """Search Adzuna job postings. Returns up to 50 postings per page.

    Args:
        what: One job title, e.g. "data analyst". Every word must match.
        where: City, state or region, e.g. "Bangalore". Use "" for the whole country.
        country: Two-letter country code, e.g. "in", "us" or "gb".
        max_days_old: Ignore postings older than this many days.
        page: Results page, starting at 1.
    """
    load_dotenv(ENV_PATH)
    try:
        params = normalise_params(what, where, country, max_days_old, page)
        response, source = find_jobs(params)
    except SearchError as error:
        return f"Error: {error}", failed_search(used_api=isinstance(error, ApiError))
    # Returned rather than raised, so one bad search cannot end the whole run.
    # Only the type is shown, because the message could contain anything.
    except Exception as error:
        # It may have happened after a request, so count it rather than exceed the limit.
        return f"Error: search failed ({type(error).__name__})", failed_search(used_api=True)
    total = response.get("count", "unknown")
    # Without the source: it changes from "API" to "cache" in a repeated run, and the changed
    # prompt would then miss the LLM cache.
    summary = f"{len(response['results'])} postings on page {page} of {total} matches"
    # None rather than 0 when missing, because 0 would mean there is no demand.
    count = response.get("count")
    return summary, {
        "source": source,
        "results": response["results"],
        "total": count if isinstance(count, int) else None,
        "used_api": source == "API",
    }


def describe_bad_arguments(error: ValidationError) -> str:
    """Tell the model which arguments to fix."""
    problems = [
        f"{'.'.join(map(str, item['loc']))}: {item['msg']}" for item in error.errors()
    ]
    return f"Error: invalid arguments ({'; '.join(problems)})"


# The decorator has no option for this. Without it, bad arguments would raise.
search_jobs.handle_validation_error = describe_bad_arguments
