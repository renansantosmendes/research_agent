"""Tests for the arXiv search script of the arxiv-research skill."""
import pytest
from skills_path import SEARCH_SCRIPT

from agent.tools import load_search_module

search = load_search_module(SEARCH_SCRIPT)

ATOM_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v2</id>
    <published>2024-01-02T10:00:00Z</published>
    <title>Graph Neural
      Networks for Forecasting</title>
    <summary>  We study graph models for time series.  </summary>
    <author><name>Ana Silva</name></author>
    <author><name>Bruno Lima</name></author>
    <link href="http://arxiv.org/pdf/2401.00001v2" rel="related" title="pdf"/>
  </entry>
</feed>
"""


def test_query_url_encodes_the_query_and_limits():
    url = search.build_query_url("graph neural networks", 3)

    assert url.startswith(search.ARXIV_API_URL + "?")
    assert "search_query=all%3Agraph+neural+networks" in url
    assert "max_results=3" in url


def test_arxiv_id_drops_the_version_suffix():
    assert search.arxiv_id_from_url("http://arxiv.org/abs/2401.00001v2") == "2401.00001"
    assert search.arxiv_id_from_url("http://arxiv.org/abs/2401.00001") == "2401.00001"


def test_parse_feed_returns_the_paper_fields():
    papers = search.parse_feed(ATOM_FEED)

    assert len(papers) == 1
    paper = papers[0]
    assert paper["arxiv_id"] == "2401.00001"
    assert paper["title"] == "Graph Neural Networks for Forecasting"
    assert paper["authors"] == ["Ana Silva", "Bruno Lima"]
    assert paper["published"] == "2024-01-02"
    assert paper["summary"] == "We study graph models for time series."
    assert paper["pdf_url"] == "http://arxiv.org/pdf/2401.00001v2"


def test_search_uses_the_fetch_function_and_parses_the_result():
    requested = []

    def fake_fetch(url: str) -> str:
        """Return the sample feed for any URL.

        Parameters
        ----------
        url : str
            The URL requested by the search.

        Returns
        -------
        str
            The sample Atom feed.
        """
        requested.append(url)
        return ATOM_FEED

    papers = search.search_arxiv("  graph   neural networks ", 2, fetch=fake_fetch)

    assert len(papers) == 1
    assert "all%3Agraph+neural+networks" in requested[0]


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query_is_rejected(query):
    with pytest.raises(ValueError, match="must not be empty"):
        search.search_arxiv(query, 5, fetch=lambda url: ATOM_FEED)


def test_long_query_is_rejected():
    with pytest.raises(ValueError, match="characters"):
        search.search_arxiv("x" * (search.MAX_QUERY_LENGTH + 1), 5, fetch=lambda url: ATOM_FEED)


@pytest.mark.parametrize("max_results", [0, search.MAX_RESULTS + 1])
def test_max_results_out_of_range_is_rejected(max_results):
    with pytest.raises(ValueError, match="max_results"):
        search.search_arxiv("graphs", max_results, fetch=lambda url: ATOM_FEED)


def test_network_errors_are_raised_to_the_caller():
    def failing_fetch(url: str) -> str:
        """Fail as if the network were down.

        Parameters
        ----------
        url : str
            The URL requested by the search.

        Returns
        -------
        str
            Never returns.
        """
        raise OSError("timed out")

    with pytest.raises(OSError, match="timed out"):
        search.search_arxiv("graphs", 5, fetch=failing_fetch)


def test_command_line_reports_an_invalid_query(capsys):
    code = search.main(["   "])

    assert code == 1
    assert "must not be empty" in capsys.readouterr().err


def test_fetch_refuses_non_https_urls():
    with pytest.raises(ValueError, match="HTTPS"):
        search.fetch_feed("http://export.arxiv.org/api/query")
