"""Tests for the arXiv search tool of the research agent."""
import json

from agent import tools


def test_tool_returns_the_papers_as_json(monkeypatch):
    fake_papers = [{"arxiv_id": "2401.00001", "title": "A paper"}]
    monkeypatch.setattr(tools.SEARCH_MODULE, "search_arxiv", lambda query, max_results: fake_papers)

    result = tools.search_arxiv.invoke({"query": "graphs", "max_results": 2})

    assert json.loads(result) == fake_papers


def test_tool_returns_an_error_object_when_the_search_fails(monkeypatch):
    def failing_search(query: str, max_results: int) -> None:
        """Fail with the same message the real search gives for a bad count.

        Parameters
        ----------
        query : str
            Words to search for, ignored.
        max_results : int
            Papers requested, ignored.
        """
        raise ValueError("max_results must be between 1 and 25")

    monkeypatch.setattr(tools.SEARCH_MODULE, "search_arxiv", failing_search)

    result = json.loads(tools.search_arxiv.invoke({"query": "graphs", "max_results": 99}))

    assert result == {"error": "max_results must be between 1 and 25"}


def test_skill_script_is_loaded_from_the_skill_folder():
    assert tools.SEARCH_SCRIPT.name == "arxiv_search.py"
    assert tools.SEARCH_SCRIPT.parent.name == "scripts"
    assert tools.SEARCH_SCRIPT.exists()
