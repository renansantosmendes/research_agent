"""Tests for the scientific literature search script of the skill."""

import io
from collections.abc import Callable
from typing import Any

import pytest
from skills_path import ROOT

from agent.tools import load_module

LITERATURE_SCRIPT = ROOT / "skills" / "scientific-literature" / "scripts" / "literature_search.py"
search = load_module("literature_search", LITERATURE_SCRIPT)

OPENALEX_PAYLOAD = {
    "results": [
        {
            "id": "https://openalex.org/W1",
            "doi": "https://doi.org/10.1000/ABC",
            "display_name": "Graph Models for Forecasting",
            "publication_year": 2024,
            "authorships": [{"author": {"display_name": "Ana Silva"}}],
            "abstract_inverted_index": {"graphs": [1], "Deep": [0]},
            "best_oa_location": {"pdf_url": "https://example.org/paper.pdf"},
            "cited_by_count": 42,
        }
    ]
}
CROSSREF_PAYLOAD = {
    "message": {
        "items": [
            {
                "DOI": "10.1000/abc",
                "title": ["Graph Models for Forecasting"],
                "author": [{"given": "Ana", "family": "Silva"}],
                "issued": {"date-parts": [[2024, 3]]},
                "abstract": "<jats:p>Graphs help  forecasting.</jats:p>",
                "URL": "https://doi.org/10.1000/abc",
                "is-referenced-by-count": 40,
            }
        ]
    }
}
EUROPE_PMC_PAYLOAD = {
    "resultList": {
        "result": [
            {
                "id": "PMC9",
                "source": "PMC",
                "title": "Biomedical Graphs",
                "authorString": "Lima B, Costa C",
                "pubYear": "2023",
                "doi": "10.1000/xyz",
                "abstractText": "A study.",
                "citedByCount": 3,
                "fullTextUrlList": {
                    "fullTextUrl": [{"documentStyle": "pdf", "url": "https://example.org/p.pdf"}]
                },
            }
        ]
    }
}
DBLP_PAYLOAD = {
    "result": {
        "hits": {
            "hit": [
                {
                    "info": {
                        "title": "A Computer Science Paper.",
                        "authors": {"author": {"text": "Dee Costa"}},
                        "year": "2022",
                        "ee": "https://example.org/dblp",
                    }
                }
            ]
        }
    }
}
PUBMED_IDS = {"esearchresult": {"idlist": ["111"]}}
PUBMED_SUMMARY = {
    "result": {
        "111": {
            "title": "A Clinical Study.",
            "authors": [{"name": "Eva Rocha"}],
            "pubdate": "2021 Jan",
            "elocationid": "doi: 10.1000/clin",
        }
    }
}
OPENCITATIONS_CITING = [
    {"citing": "omid:br/1 doi:10.2000/citing-one openalex:W9", "cited": "doi:10.1000/abc"},
    {"citing": "omid:br/2 doi:10.2000/citing-two", "cited": "doi:10.1000/abc"},
]


def fake_fetch(responses: dict[str, Any]) -> Callable[[str], Any]:
    """Build a download function that answers from a table of URL fragments.

    Parameters
    ----------
    responses : dict[str, Any]
        Maps a fragment of the URL to the payload returned for it. A value
        that is an Exception is raised instead.

    Returns
    -------
    Callable[[str], Any]
        The download function.
    """

    def fetch(url: str) -> Any:
        """Return the payload registered for the URL, or fail.

        Parameters
        ----------
        url : str
            The URL requested.

        Returns
        -------
        Any
            The registered payload.

        Raises
        ------
        OSError
            When no fragment matches, to mimic a failed request.
        """
        for fragment, payload in responses.items():
            if fragment in url:
                if isinstance(payload, Exception):
                    raise payload
                return payload
        raise OSError(f"no fake answer for {url}")

    return fetch


ALL_RESPONSES = {
    "api.openalex.org": OPENALEX_PAYLOAD,
    "api.crossref.org": CROSSREF_PAYLOAD,
    "ebi.ac.uk/europepmc": EUROPE_PMC_PAYLOAD,
    "dblp.org": DBLP_PAYLOAD,
    "esearch.fcgi": PUBMED_IDS,
    "esummary.fcgi": PUBMED_SUMMARY,
}


def test_doi_prefixes_are_removed_and_lowercased():
    assert search.strip_doi_prefix("https://doi.org/10.1000/ABC") == "10.1000/abc"
    assert search.strip_doi_prefix("doi:10.1000/x") == "10.1000/x"
    assert search.strip_doi_prefix(None) is None


def test_markup_is_removed_from_abstracts():
    assert search.strip_markup("<jats:p>Graphs  <i>help</i></jats:p>") == "Graphs help"
    assert search.strip_markup(None) == ""


def test_openalex_abstract_is_rebuilt_in_order():
    assert search.rebuild_abstract({"graphs": [1], "Deep": [0]}) == "Deep graphs"
    assert search.rebuild_abstract(None) == ""


def test_openalex_record_has_its_fields():
    record = search.search_openalex("graphs", 1, fake_fetch(ALL_RESPONSES))[0]

    assert record["title"] == "Graph Models for Forecasting"
    assert record["doi"] == "10.1000/abc"
    assert record["abstract"] == "Deep graphs"
    assert record["pdf_url"] == "https://example.org/paper.pdf"
    assert record["citations"] == 42


def test_crossref_record_joins_author_names_and_cleans_the_abstract():
    record = search.search_crossref("graphs", 1, fake_fetch(ALL_RESPONSES))[0]

    assert record["authors"] == ["Ana Silva"]
    assert record["abstract"] == "Graphs help forecasting."
    assert record["year"] == "2024"


def test_europe_pmc_record_picks_the_pdf_link():
    record = search.search_europe_pmc("graphs", 1, fake_fetch(ALL_RESPONSES))[0]

    assert record["authors"] == ["Lima B", "Costa C"]
    assert record["pdf_url"] == "https://example.org/p.pdf"
    assert record["url"] == "https://europepmc.org/article/PMC/PMC9"


def test_dblp_accepts_a_single_author_and_drops_the_trailing_period():
    record = search.search_dblp("graphs", 1, fake_fetch(ALL_RESPONSES))[0]

    assert record["title"] == "A Computer Science Paper"
    assert record["authors"] == ["Dee Costa"]


def test_pubmed_takes_two_requests_and_reads_the_doi():
    record = search.search_pubmed("graphs", 1, fake_fetch(ALL_RESPONSES))[0]

    assert record["doi"] == "10.1000/clin"
    assert record["year"] == "2021"
    assert record["url"] == "https://pubmed.ncbi.nlm.nih.gov/111/"


def test_pubmed_without_results_returns_nothing():
    fetch = fake_fetch({"esearch.fcgi": {"esearchresult": {"idlist": []}}})

    assert search.search_pubmed("graphs", 1, fetch) == []


def test_records_of_the_same_paper_are_merged_by_doi():
    records = [
        search.make_record("openalex", title="Graphs", doi="10.1/a", citations=5),
        search.make_record("crossref", title="Graphs", doi="10.1/A", abstract="Text"),
    ]

    merged = search.deduplicate(records)

    assert len(merged) == 1
    assert merged[0]["source"] == "openalex, crossref"
    assert merged[0]["abstract"] == "Text"
    assert merged[0]["citations"] == 5


def test_records_without_doi_are_merged_by_title():
    records = [
        search.make_record("dblp", title="Same Title"),
        search.make_record("pubmed", title="same   title"),
    ]

    assert len(search.deduplicate(records)) == 1


def test_search_queries_every_source_and_sorts_by_citations():
    result = search.search_literature("graph neural networks", limit=2, fetch=fake_fetch(ALL_RESPONSES))

    assert result["errors"] == {}
    assert result["sources_queried"] == list(search.SOURCES)
    citations = [paper["citations"] or 0 for paper in result["papers"]]
    assert citations == sorted(citations, reverse=True)


def test_a_failing_source_does_not_stop_the_others():
    responses = dict(ALL_RESPONSES)
    responses["dblp.org"] = OSError("bot check")

    result = search.search_literature("graph neural networks", sources=["dblp", "crossref"], fetch=fake_fetch(responses))

    assert result["errors"] == {"dblp": "OSError: bot check"}
    assert len(result["papers"]) == 1


@pytest.mark.parametrize("question", ["", "ab", "x" * 301])
def test_question_length_is_checked(question):
    with pytest.raises(ValueError, match="characters"):
        search.search_literature(question, fetch=fake_fetch(ALL_RESPONSES))


def test_unknown_sources_and_bad_limits_are_rejected():
    with pytest.raises(ValueError, match="unknown sources"):
        search.search_literature("graphs", sources=["google"], fetch=fake_fetch(ALL_RESPONSES))
    with pytest.raises(ValueError, match="limit"):
        search.search_literature("graphs", limit=11, fetch=fake_fetch(ALL_RESPONSES))


def test_citations_are_listed_with_their_total():
    result = search.get_citations(
        "https://doi.org/10.1000/ABC", "citations", limit=1,
        fetch=fake_fetch({"opencitations": OPENCITATIONS_CITING}),
    )

    assert result == {
        "doi": "10.1000/abc",
        "direction": "citations",
        "total": 2,
        "dois": ["10.2000/citing-one"],
    }


def test_citation_direction_and_limit_are_checked():
    with pytest.raises(ValueError, match="direction"):
        search.get_citations("10.1/a", "cites", fetch=fake_fetch({}))
    with pytest.raises(ValueError, match="limit"):
        search.get_citations("10.1/a", "citations", limit=0, fetch=fake_fetch({}))
    with pytest.raises(ValueError, match="doi"):
        search.get_citations("", "citations", fetch=fake_fetch({}))


def test_fetch_refuses_plain_http():
    with pytest.raises(ValueError, match="HTTPS"):
        search.fetch_json("http://api.openalex.org/works")


def test_a_web_page_answer_is_reported_as_blocked(monkeypatch: pytest.MonkeyPatch):
    class PageResponse(io.BytesIO):
        """A response object that works as a context manager."""

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        search.urllib.request, "urlopen", lambda *args, **kwargs: PageResponse(b"<!doctype html>")
    )

    with pytest.raises(ValueError, match="web page"):
        search.fetch_json("https://dblp.org/search/publ/api?q=x")


def test_command_line_rejects_a_short_question(capsys):
    assert search.main(["ab"]) == 1
    assert "characters" in capsys.readouterr().err
