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


def test_literature_tool_shortens_long_abstracts(monkeypatch):
    long_text = "x" * 2000
    result = {"papers": [{"title": "T", "abstract": long_text}], "errors": {}, "sources_queried": []}
    monkeypatch.setattr(tools.LITERATURE_MODULE, "search_literature", lambda q, s, n: result)

    payload = json.loads(tools.search_literature.invoke({"question": "graphs", "limit": 1}))

    assert len(payload["papers"][0]["abstract"]) == tools.ABSTRACT_PREVIEW_LENGTH + 3
    assert payload["papers"][0]["abstract"].endswith("...")


def test_literature_tool_reports_invalid_input(monkeypatch):
    def invalid(question: str, sources: list[str] | None, limit: int) -> None:
        """Fail as the real search does for an out-of-range limit.

        Parameters
        ----------
        question : str
            Ignored.
        sources : list[str] | None
            Ignored.
        limit : int
            Ignored.
        """
        raise ValueError("limit must be between 1 and 10")

    monkeypatch.setattr(tools.LITERATURE_MODULE, "search_literature", invalid)

    payload = json.loads(tools.search_literature.invoke({"question": "graphs", "limit": 99}))

    assert payload == {"error": "limit must be between 1 and 10"}


def test_citations_tool_returns_the_total_and_the_dois(monkeypatch):
    fake = {"doi": "10.1/a", "direction": "citations", "total": 2, "dois": ["10.2/b"]}
    monkeypatch.setattr(tools.LITERATURE_MODULE, "get_citations", lambda doi, direction, limit: fake)

    payload = json.loads(tools.get_citations.invoke({"doi": "10.1/a"}))

    assert payload == fake
