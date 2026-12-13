"""Run the real command line in a process of its own, with a fake LLM and no network.

Usage: python -m tests.cli_process FOLDER [arguments of src.cli]
Everything is saved in FOLDER, so two processes with the same folder share a store.
"""

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from src import cli, tools
from src.clarity import ClarityCheck
from src.state import HiringRequest
from tests.conftest import install_llm


def check_for(text: str) -> ClarityCheck:
    """Return what the LLM would: the currency only if the request names it."""
    request = HiringRequest(
        role="Data Analyst",
        location="Bangalore",
        country="in",
        currency="USD" if "in USD" in text else None,
    )
    return ClarityCheck(is_clear=True, reasons=["ok"], request=request)


def main(folder: Path, arguments: list[str]) -> int:
    """Redirect every file and network access, and run the command."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("src.store.STORE_PATH", folder / "store.sqlite")
        patch.setattr("src.render.OUTPUT_DIR", folder / "output")
        patch.setattr(tools, "CACHE_DIR", folder / "cache")
        patch.setattr(tools, "load_dotenv", Mock())
        patch.setenv("ADZUNA_OFFLINE", "1")
        install_llm(patch, check_for(arguments[0]))
        return cli.main(arguments)


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), sys.argv[2:]))
