"""Search arXiv through its public Atom API and return simple paper records.

The module works as a library (``search_arxiv``) and as a command line tool::

    python skills/arxiv-research/scripts/arxiv_search.py "graph networks" --max-results 5
"""

import argparse
import json
import re
import sys
import urllib.parse
import urllib.request
from xml.etree import ElementTree
from typing import Callable, Optional

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NAMESPACE = {"atom": "http://www.w3.org/2005/Atom"}
MIN_RESULTS = 1
MAX_RESULTS = 25
REQUEST_TIMEOUT_SECONDS = 20
MAX_QUERY_LENGTH = 300
VERSION_SUFFIX = re.compile(r"v\d+$")


def build_query_url(query: str, max_results: int, start: int = 0) -> str:
    """Build the arXiv API URL for a free-text query.

    Parameters
    ----------
    query : str
        Words to search for in the title, abstract and other arXiv fields.
    max_results : int
        Number of records to ask for, between MIN_RESULTS and MAX_RESULTS.
    start : int
        Offset of the first record, used for paging.

    Returns
    -------
    str
        The full URL, with the query encoded.

    Example
    -------
    >>> build_query_url("graph neural networks", 2).startswith(ARXIV_API_URL)
    True
    """
    parameters = {
        "search_query": f"all:{query}",
        "start": start,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    return f"{ARXIV_API_URL}?{urllib.parse.urlencode(parameters)}"


def fetch_feed(url: str, timeout: float = REQUEST_TIMEOUT_SECONDS) -> str:
    """Download the Atom feed of an arXiv API URL.

    Parameters
    ----------
    url : str
        The URL built by ``build_query_url``.
    timeout : float
        Seconds to wait for the server before giving up.

    Returns
    -------
    str
        The feed as UTF-8 text.

    Raises
    ------
    ValueError
        If the URL does not use HTTPS.
    OSError
        If the network request fails or times out.
    """
    if not url.startswith("https://"):
        raise ValueError("only HTTPS URLs are allowed")
    request = urllib.request.Request(url, headers={"User-Agent": "research-agent/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8")


def arxiv_id_from_url(entry_url: str) -> str:
    """Extract the arXiv identifier from the abstract URL of an entry.

    Parameters
    ----------
    entry_url : str
        A value such as ``http://arxiv.org/abs/2401.00001v2``.

    Returns
    -------
    str
        The identifier without the version suffix, such as ``2401.00001``.

    Example
    -------
    >>> arxiv_id_from_url("http://arxiv.org/abs/2401.00001v2")
    '2401.00001'
    """
    identifier = entry_url.rsplit("/abs/", 1)[-1]
    return VERSION_SUFFIX.sub("", identifier)


def parse_feed(feed_text: str) -> list[dict]:
    """Turn an arXiv Atom feed into a list of paper records.

    Parameters
    ----------
    feed_text : str
        The XML returned by the arXiv API.

    Returns
    -------
    list[dict]
        One dict per paper, with the keys ``arxiv_id``, ``title``, ``authors``,
        ``published``, ``summary``, ``abs_url`` and ``pdf_url``.

    Raises
    ------
    ElementTree.ParseError
        If the text is not well-formed XML.
    """
    root = ElementTree.fromstring(feed_text)
    papers = []
    for entry in root.findall("atom:entry", ATOM_NAMESPACE):
        abs_url = _text(entry, "atom:id")
        papers.append(
            {
                "arxiv_id": arxiv_id_from_url(abs_url),
                "title": " ".join(_text(entry, "atom:title").split()),
                "authors": [
                    _text(author, "atom:name")
                    for author in entry.findall("atom:author", ATOM_NAMESPACE)
                ],
                "published": _text(entry, "atom:published")[:10],
                "summary": " ".join(_text(entry, "atom:summary").split()),
                "abs_url": abs_url,
                "pdf_url": _pdf_url(entry, abs_url),
            }
        )
    return papers


def search_arxiv(
    query: str,
    max_results: int = 5,
    fetch: Optional[Callable[[str], str]] = None,
) -> list[dict]:
    """Search arXiv and return the matching papers.

    Parameters
    ----------
    query : str
        Words describing the topic, in English for the best coverage. The
        query is limited to MAX_QUERY_LENGTH characters.
    max_results : int
        How many papers to return, between MIN_RESULTS and MAX_RESULTS.
    fetch : Optional[Callable[[str], str]]
        Function that downloads a URL. None uses ``fetch_feed``. Tests pass a
        fake function here.

    Returns
    -------
    list[dict]
        Paper records, as described in ``parse_feed``.

    Raises
    ------
    ValueError
        If the query is empty or too long, or ``max_results`` is out of range.
    OSError
        If arXiv cannot be reached.

    Example
    -------
    >>> search_arxiv("", 5)
    Traceback (most recent call last):
    ...
    ValueError: query must not be empty
    """
    cleaned = " ".join(query.split())
    if not cleaned:
        raise ValueError("query must not be empty")
    if len(cleaned) > MAX_QUERY_LENGTH:
        raise ValueError(f"query must have at most {MAX_QUERY_LENGTH} characters")
    if not MIN_RESULTS <= max_results <= MAX_RESULTS:
        raise ValueError(f"max_results must be between {MIN_RESULTS} and {MAX_RESULTS}")
    download = fetch or fetch_feed
    return parse_feed(download(build_query_url(cleaned, max_results)))


def _text(element: ElementTree.Element, path: str) -> str:
    """Return the text of a child element, or an empty string when it is missing.

    Parameters
    ----------
    element : ElementTree.Element
        The element to search.
    path : str
        The child path, using the Atom namespace prefix.

    Returns
    -------
    str
        The text of the first match, or an empty string.
    """
    found = element.find(path, ATOM_NAMESPACE)
    return found.text.strip() if found is not None and found.text else ""


def _pdf_url(entry: ElementTree.Element, abs_url: str) -> str:
    """Return the PDF link of an entry, building it from the abstract URL if needed.

    Parameters
    ----------
    entry : ElementTree.Element
        The Atom entry element.
    abs_url : str
        The abstract URL of the entry.

    Returns
    -------
    str
        The PDF URL.
    """
    for link in entry.findall("atom:link", ATOM_NAMESPACE):
        if link.get("title") == "pdf" and link.get("href"):
            return link.get("href", "")
    return abs_url.replace("/abs/", "/pdf/", 1)


def main(arguments: Optional[list[str]] = None) -> int:
    """Run the search from the command line and print the records as JSON.

    Parameters
    ----------
    arguments : Optional[list[str]]
        Command line arguments. None reads ``sys.argv``.

    Returns
    -------
    int
        0 on success, 1 when the query is invalid or arXiv cannot be reached.
    """
    parser = argparse.ArgumentParser(description="Search arXiv for papers.")
    parser.add_argument("query", help="topic to search for")
    parser.add_argument("--max-results", type=int, default=5, help="papers to return")
    options = parser.parse_args(arguments)
    try:
        papers = search_arxiv(options.query, options.max_results)
    except (ValueError, OSError) as error:
        print(f"Search failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(papers, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
