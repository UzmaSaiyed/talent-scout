from unittest.mock import Mock

import pytest


@pytest.fixture
def mock_llm(monkeypatch):
    """Replace the LLM with one that returns the given results in order."""

    def install(*results):
        structured = Mock()
        structured.invoke.side_effect = list(results)
        llm = Mock()
        llm.with_structured_output.return_value = structured
        monkeypatch.setattr("src.graph.get_llm", lambda: llm)
        return structured

    return install
