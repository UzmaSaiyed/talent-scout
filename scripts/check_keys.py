"""Check the API keys in .env with a small call to each Gemini model and one Adzuna call.

Run with: python scripts/check_keys.py
Also saves the Adzuna response as a fixture so tests never need the real API.
Adzuna is skipped once that fixture exists; delete the file to fetch it again.
"""

import json
import os
import sys
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

ROOT = Path(__file__).resolve().parent.parent
FIXTURE_PATH = ROOT / "tests" / "fixtures" / "adzuna_in_data_analyst.json"
ADZUNA_URL = "https://api.adzuna.com/v1/api/jobs/in/search/1"
MODEL_NAMES = ("LLM_MODEL", "LLM_FALLBACK_MODEL")
SECRET_NAMES = ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "GOOGLE_API_KEY")
ADZUNA_TIMEOUT_SECONDS = 30
GEMINI_TIMEOUT_SECONDS = 60
# Rate limited, overloaded, and timed out: the errors that often clear on their own.
RETRY_STATUS_CODES = {429, 503, 504}
# One wait per retry, so this also sets the limit of 3 retries.
RETRY_DELAYS_SECONDS = (2, 4, 8)
MAX_ERROR_LENGTH = 100


def require_env(name: str) -> str:
    """Return an environment variable, or raise if it is missing or blank."""
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is not set (add it to .env)")
    return value


def redact(text: str, secrets: list[str]) -> str:
    """Replace every secret value in the text."""
    for secret in secrets:
        # An empty string matches everywhere, so it must be skipped.
        if secret:
            text = text.replace(secret, "REDACTED")
    return text


def describe_error(error: Exception, secrets: list[str]) -> str:
    """Return the error's type and the first 100 characters of its message, on one line."""
    # Redacted before the cut, which could otherwise leave part of a key behind.
    message = " ".join(redact(str(error), secrets).split())
    if len(message) > MAX_ERROR_LENGTH:
        # Not "…", which some Windows consoles cannot print.
        message = message[:MAX_ERROR_LENGTH] + "..."
    name = type(error).__name__
    return f"{name}: {message}" if message else name


def status_code(error: BaseException | None) -> int | None:
    """Return the HTTP status code of an error or of whatever caused it."""
    # LangChain's rate-limit error has no code itself; the Google error behind it does.
    while error is not None:
        code = getattr(error, "code", None)
        if isinstance(code, int):
            return code
        error = error.__cause__
    return None


def check_gemini(model: str) -> None:
    """Make one small Gemini call, retrying temporary errors; raises if it fails."""
    llm = ChatGoogleGenerativeAI(
        model=model,
        google_api_key=require_env("GOOGLE_API_KEY"),
        timeout=GEMINI_TIMEOUT_SECONDS,
        # 1 means a single attempt. The loop below does the retrying, because the
        # built-in retries also cover status codes we want to fail on immediately.
        max_retries=1,
    )
    # The final None marks the last attempt, which has no retry after it.
    for delay in (*RETRY_DELAYS_SECONDS, None):
        try:
            llm.invoke("Reply with the single word OK.")
            return
        except Exception as error:
            code = status_code(error)
            if delay is None or code not in RETRY_STATUS_CODES:
                raise
            print(f"Gemini: got {code}, retrying in {delay}s")
            time.sleep(delay)


def fetch_adzuna() -> dict:
    """Fetch one page of Bangalore data analyst postings."""
    response = httpx.get(
        ADZUNA_URL,
        params={
            "app_id": require_env("ADZUNA_APP_ID"),
            "app_key": require_env("ADZUNA_APP_KEY"),
            "what": "data analyst",
            "where": "bangalore",
            "results_per_page": 50,
        },
        headers={"Accept": "application/json"},
        timeout=ADZUNA_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()


def save_fixture(data: dict, path: Path, secrets: list[str]) -> int:
    """Save the response without secrets and return the number of postings."""
    count = len(data.get("results", []))
    # An empty response is useless as a fixture and must not replace a good one.
    if count == 0:
        raise RuntimeError("Adzuna returned no postings; fixture not saved")
    # Adzuna's redirect links may carry the app ID, and this file is committed.
    text = redact(json.dumps(data, indent=2, ensure_ascii=False), secrets)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return count


def main() -> int:
    """Run all the checks and return the process exit code."""
    load_dotenv(ROOT / ".env")
    secrets = [os.getenv(name, "").strip() for name in SECRET_NAMES]
    failed = False

    # Each check has its own handler so one bad key does not hide the other result.
    # Errors are redacted because httpx puts the full URL, keys included, in them.
    for name in MODEL_NAMES:
        try:
            model = require_env(name)
            print(f"Gemini: using {name} {model}")
            check_gemini(model)
            print(f"Gemini: {name} OK")
        except Exception as error:
            failed = True
            print(f"Gemini: {name} ERROR - {describe_error(error, secrets)}")

    if FIXTURE_PATH.exists():
        print(f"Adzuna: SKIPPED ({FIXTURE_PATH.name} already exists)")
        return int(failed)

    try:
        count = save_fixture(fetch_adzuna(), FIXTURE_PATH, secrets)
        print(f"Adzuna: OK ({count} postings saved)")
    except Exception as error:
        failed = True
        print(f"Adzuna: ERROR - {describe_error(error, secrets)}")

    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
