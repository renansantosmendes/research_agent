"""Search open scientific databases for a research question.

The module queries OpenAlex, Crossref, Europe PMC, DBLP and PubMed with their
public HTTP APIs, merges the results, and removes duplicates by DOI or title.
Citations and references of a paper come from OpenCitations. Each source is
independent: when one fails, the others still answer, and the failure is
reported in the result.

Command line::

    python skills/scientific-literature/scripts/literature_search.py \\
        "graph neural networks for time series forecasting" --limit 5
"""

import argparse
import json
import re
import ssl
import sys
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any, Optional

import certifi

REQUEST_TIMEOUT_SECONDS = 25
USER_AGENT = "research-agent/0.1"
MIN_QUESTION_LENGTH = 3
MAX_QUESTION_LENGTH = 300
MIN_LIMIT = 1
MAX_LIMIT = 10
MAX_CITATIONS_LIMIT = 100
DOI_PREFIX = "https://doi.org/"
RECORD_FIELDS = (
    "source",
    "title",
    "authors",
    "year",
    "doi",
    "abstract",
    "url",
    "pdf_url",
    "citations",
)
DOI_IN_TEXT = re.compile(r"doi:(\S+)")
TAG_PATTERN = re.compile(r"<[^>]+>")

Fetch = Callable[[str], Any]


def fetch_json(url: str, timeout: float = REQUEST_TIMEOUT_SECONDS) -> Any:
    """Download a URL and parse the JSON answer.

    Parameters
    ----------
    url : str
        An HTTPS URL of a JSON API.
    timeout : float
        Seconds to wait for the server before giving up.

    Returns
    -------
    Any
        The parsed JSON document.

    Raises
    ------
    ValueError
        If the URL does not use HTTPS, or the answer is a web page or not JSON.
    OSError
        If the network request fails or times out.
    """
    if not url.startswith("https://"):
        raise ValueError("only HTTPS URLs are allowed")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
        body = response.read()
    if body.lstrip().startswith(b"<"):
        raise ValueError(
            "the source answered with a web page, not JSON; it may be blocking "
            "automated requests"
        )
    return json.loads(body.decode("utf-8"))


def strip_doi_prefix(doi: Optional[str]) -> Optional[str]:
    """Return a DOI without its ``https://doi.org/`` or ``doi:`` prefix.

    Parameters
    ----------
    doi : Optional[str]
        A DOI in any of the usual forms, or None.

    Returns
    -------
    Optional[str]
        The bare DOI in lower case, or None when there is none.

    Example
    -------
    >>> strip_doi_prefix("https://doi.org/10.1038/NATURE14539")
    '10.1038/nature14539'
    """
    if not doi:
        return None
    cleaned = doi.strip()
    for prefix in (DOI_PREFIX, "doi:", "DOI:"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):]
    return cleaned.lower() or None


def strip_markup(text: Optional[str]) -> str:
    """Remove XML or HTML tags and collapse the whitespace of a text.

    Parameters
    ----------
    text : Optional[str]
        Text that may contain tags, such as JATS abstracts from Crossref.

    Returns
    -------
    str
        The plain text, or an empty string.

    Example
    -------
    >>> strip_markup("<jats:p>Graphs  <i>help</i></jats:p>")
    'Graphs help'
    """
    if not text:
        return ""
    return " ".join(TAG_PATTERN.sub(" ", text).split())


def rebuild_abstract(inverted_index: Optional[dict[str, list[int]]]) -> str:
    """Rebuild an abstract from OpenAlex's inverted index.

    Parameters
    ----------
    inverted_index : Optional[dict[str, list[int]]]
        Maps each word to the positions where it appears.

    Returns
    -------
    str
        The abstract, with the words in their original order.

    Example
    -------
    >>> rebuild_abstract({"graphs": [1], "Deep": [0]})
    'Deep graphs'
    """
    if not inverted_index:
        return ""
    positions = {}
    for word, indexes in inverted_index.items():
        for index in indexes:
            positions[index] = word
    return " ".join(positions[index] for index in sorted(positions))


def make_record(source: str, **fields: Any) -> dict[str, Any]:
    """Build a paper record with every field present.

    Parameters
    ----------
    source : str
        The database the record came from.
    **fields : Any
        Known fields of the record. Missing fields become empty values.

    Returns
    -------
    dict[str, Any]
        The record, with the keys listed in RECORD_FIELDS.
    """
    record = {key: None for key in RECORD_FIELDS}
    record["source"] = source
    record["authors"] = []
    record.update({key: value for key, value in fields.items() if key in RECORD_FIELDS})
    record["doi"] = strip_doi_prefix(record.get("doi"))
    return record


def search_openalex(question: str, limit: int, fetch: Fetch) -> list[dict[str, Any]]:
    """Search OpenAlex, a multidisciplinary index of works.

    Parameters
    ----------
    question : str
        The research question, used as the search text.
    limit : int
        Maximum number of works to return.
    fetch : Fetch
        Function that downloads a URL and returns the parsed JSON.

    Returns
    -------
    list[dict[str, Any]]
        Paper records from OpenAlex.
    """
    parameters = {
        "search": question,
        "per-page": limit,
        "select": "id,doi,display_name,publication_year,authorships,"
        "abstract_inverted_index,best_oa_location,cited_by_count",
    }
    data = fetch("https://api.openalex.org/works?" + urllib.parse.urlencode(parameters))
    records = []
    for work in data.get("results", []):
        location = work.get("best_oa_location") or {}
        records.append(
            make_record(
                "openalex",
                title=work.get("display_name"),
                authors=[
                    item.get("author", {}).get("display_name", "")
                    for item in work.get("authorships", [])
                ],
                year=work.get("publication_year"),
                doi=work.get("doi"),
                abstract=rebuild_abstract(work.get("abstract_inverted_index")),
                url=work.get("id"),
                pdf_url=location.get("pdf_url"),
                citations=work.get("cited_by_count"),
            )
        )
    return records


def search_crossref(question: str, limit: int, fetch: Fetch) -> list[dict[str, Any]]:
    """Search Crossref, the registry of DOIs and publisher metadata.

    Parameters
    ----------
    question : str
        The research question, used as a bibliographic query.
    limit : int
        Maximum number of works to return.
    fetch : Fetch
        Function that downloads a URL and returns the parsed JSON.

    Returns
    -------
    list[dict[str, Any]]
        Paper records from Crossref.
    """
    parameters = {"query.bibliographic": question, "rows": limit}
    data = fetch("https://api.crossref.org/works?" + urllib.parse.urlencode(parameters))
    records = []
    for item in data.get("message", {}).get("items", []):
        titles = item.get("title") or [""]
        authors = [
            " ".join(part for part in (author.get("given"), author.get("family")) if part)
            for author in item.get("author", [])
        ]
        date_parts = (item.get("issued", {}).get("date-parts") or [[None]])[0]
        records.append(
            make_record(
                "crossref",
                title=titles[0],
                authors=authors,
                year=str(date_parts[0]) if date_parts[0] else None,
                doi=item.get("DOI"),
                abstract=strip_markup(item.get("abstract")),
                url=item.get("URL"),
                citations=item.get("is-referenced-by-count"),
            )
        )
    return records


def search_europe_pmc(question: str, limit: int, fetch: Fetch) -> list[dict[str, Any]]:
    """Search Europe PMC, the index of biomedical and life-science articles.

    Parameters
    ----------
    question : str
        The research question, used as the search query.
    limit : int
        Maximum number of articles to return.
    fetch : Fetch
        Function that downloads a URL and returns the parsed JSON.

    Returns
    -------
    list[dict[str, Any]]
        Paper records from Europe PMC.
    """
    parameters = {"query": question, "format": "json", "pageSize": limit, "resultType": "core"}
    url = (
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search?"
        + urllib.parse.urlencode(parameters)
    )
    data = fetch(url)
    records = []
    for article in data.get("resultList", {}).get("result", []):
        full_texts = article.get("fullTextUrlList", {}).get("fullTextUrl", [])
        pdf_url = next(
            (item.get("url") for item in full_texts if item.get("documentStyle") == "pdf"),
            None,
        )
        records.append(
            make_record(
                "europe_pmc",
                title=article.get("title"),
                authors=[name for name in article.get("authorString", "").split(", ") if name],
                year=article.get("pubYear"),
                doi=article.get("doi"),
                abstract=strip_markup(article.get("abstractText")),
                url=f"https://europepmc.org/article/{article.get('source')}/{article.get('id')}",
                pdf_url=pdf_url,
                citations=article.get("citedByCount"),
            )
        )
    return records


def search_dblp(question: str, limit: int, fetch: Fetch) -> list[dict[str, Any]]:
    """Search DBLP, the bibliography of computer science publications.

    Parameters
    ----------
    question : str
        The research question, used as the search query.
    limit : int
        Maximum number of publications to return.
    fetch : Fetch
        Function that downloads a URL and returns the parsed JSON.

    Returns
    -------
    list[dict[str, Any]]
        Paper records from DBLP.
    """
    parameters = {"q": question, "format": "json", "h": limit}
    data = fetch("https://dblp.org/search/publ/api?" + urllib.parse.urlencode(parameters))
    hits = data.get("result", {}).get("hits", {}).get("hit", [])
    records = []
    for hit in hits:
        info = hit.get("info", {})
        authors = info.get("authors", {}).get("author", [])
        if isinstance(authors, dict):
            authors = [authors]
        records.append(
            make_record(
                "dblp",
                title=(info.get("title") or "").rstrip("."),
                authors=[author.get("text", "") for author in authors],
                year=info.get("year"),
                doi=info.get("doi"),
                url=info.get("ee") or info.get("url"),
            )
        )
    return records


def search_pubmed(question: str, limit: int, fetch: Fetch) -> list[dict[str, Any]]:
    """Search PubMed through the NCBI E-utilities, in two requests.

    Parameters
    ----------
    question : str
        The research question, used as the search term.
    limit : int
        Maximum number of articles to return.
    fetch : Fetch
        Function that downloads a URL and returns the parsed JSON.

    Returns
    -------
    list[dict[str, Any]]
        Paper records from PubMed. Abstracts are not in the summary, so they
        are left empty.
    """
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    search_params = {"db": "pubmed", "term": question, "retmax": limit, "retmode": "json"}
    ids = fetch(base + "esearch.fcgi?" + urllib.parse.urlencode(search_params))
    id_list = ids.get("esearchresult", {}).get("idlist", [])
    if not id_list:
        return []
    summary_params = {"db": "pubmed", "id": ",".join(id_list), "retmode": "json"}
    summaries = fetch(base + "esummary.fcgi?" + urllib.parse.urlencode(summary_params))
    result = summaries.get("result", {})
    records = []
    for pmid in id_list:
        article = result.get(pmid)
        if not article:
            continue
        location = article.get("elocationid", "")
        doi = location.replace("doi:", "").strip() if "doi" in location.lower() else None
        records.append(
            make_record(
                "pubmed",
                title=article.get("title", "").rstrip("."),
                authors=[author.get("name", "") for author in article.get("authors", [])],
                year=article.get("pubdate", "")[:4] or None,
                doi=doi,
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            )
        )
    return records


SOURCES: dict[str, Callable[[str, int, Fetch], list[dict[str, Any]]]] = {
    "openalex": search_openalex,
    "crossref": search_crossref,
    "europe_pmc": search_europe_pmc,
    "dblp": search_dblp,
    "pubmed": search_pubmed,
}


def deduplicate(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge records of the same paper, matched by DOI or by title.

    Parameters
    ----------
    records : list[dict[str, Any]]
        Records from all sources, in the order they were found.

    Returns
    -------
    list[dict[str, Any]]
        One record per paper. The first non-empty value of each field wins,
        and the sources that found the paper are listed in ``source``.
    """
    merged = {}
    for record in records:
        title_key = " ".join((record.get("title") or "").lower().split())
        key = record.get("doi") or f"title:{title_key}"
        if not title_key and not record.get("doi"):
            continue
        if key not in merged:
            merged[key] = dict(record)
            continue
        existing = merged[key]
        for field, value in record.items():
            if field == "source":
                existing["source"] = f"{existing['source']}, {value}"
            elif not existing.get(field) and value:
                existing[field] = value
    return list(merged.values())


def search_literature(
    question: str,
    sources: Optional[list[str]] = None,
    limit: int = 5,
    fetch: Optional[Fetch] = None,
) -> dict[str, Any]:
    """Search the chosen databases and return merged papers and any errors.

    Parameters
    ----------
    question : str
        The research question, in English for the best coverage.
    sources : Optional[list[str]]
        Databases to query, from the keys of SOURCES. None queries all of them.
    limit : int
        Papers requested from each database, between 1 and 10.
    fetch : Optional[Fetch]
        Function that downloads a URL. None uses ``fetch_json``.

    Returns
    -------
    dict[str, Any]
        ``papers``: merged records, most cited first. ``errors``: the message
        of each database that failed. ``sources_queried``: the databases asked.

    Raises
    ------
    ValueError
        If the question or the limit is out of range, or a source is unknown.

    Example
    -------
    >>> search_literature("", limit=3)
    Traceback (most recent call last):
    ...
    ValueError: question must have between 3 and 300 characters
    """
    cleaned = " ".join(question.split())
    if not MIN_QUESTION_LENGTH <= len(cleaned) <= MAX_QUESTION_LENGTH:
        raise ValueError(
            f"question must have between {MIN_QUESTION_LENGTH} and "
            f"{MAX_QUESTION_LENGTH} characters"
        )
    if not MIN_LIMIT <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be between {MIN_LIMIT} and {MAX_LIMIT}")
    chosen = list(SOURCES) if sources is None else sources
    unknown = [name for name in chosen if name not in SOURCES]
    if unknown:
        raise ValueError(f"unknown sources: {', '.join(unknown)}")

    download = fetch or fetch_json
    records = []
    errors = {}
    for name in chosen:
        try:
            records.extend(SOURCES[name](cleaned, limit, download))
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            errors[name] = f"{type(error).__name__}: {error}"
    papers = deduplicate(records)
    papers.sort(key=lambda paper: paper.get("citations") or 0, reverse=True)
    return {"papers": papers, "errors": errors, "sources_queried": chosen}


def get_citations(
    doi: str,
    direction: str = "citations",
    limit: int = 20,
    fetch: Optional[Fetch] = None,
) -> dict[str, Any]:
    """List the DOIs that cite a paper, or that a paper cites, via OpenCitations.

    Parameters
    ----------
    doi : str
        The DOI of the paper, in any usual form.
    direction : str
        ``citations`` for the papers that cite it, or ``references`` for the
        papers it cites.
    limit : int
        Maximum number of DOIs to return, between 1 and 100. The total is
        always reported, because popular papers have tens of thousands.
    fetch : Optional[Fetch]
        Function that downloads a URL. None uses ``fetch_json``.

    Returns
    -------
    dict[str, Any]
        ``doi``: the normalized DOI. ``direction``: the direction asked.
        ``total``: how many related DOIs exist. ``dois``: up to ``limit`` of
        them, without duplicates.

    Raises
    ------
    ValueError
        If the DOI is empty, the direction is neither citations nor
        references, or the limit is out of range.
    OSError
        If OpenCitations cannot be reached.

    Example
    -------
    >>> get_citations("", "citations")
    Traceback (most recent call last):
    ...
    ValueError: doi must not be empty
    """
    normalized = strip_doi_prefix(doi)
    if not normalized:
        raise ValueError("doi must not be empty")
    if direction not in ("citations", "references"):
        raise ValueError("direction must be 'citations' or 'references'")
    if not MIN_LIMIT <= limit <= MAX_CITATIONS_LIMIT:
        raise ValueError(f"limit must be between {MIN_LIMIT} and {MAX_CITATIONS_LIMIT}")
    download = fetch or fetch_json
    url = f"https://opencitations.net/index/api/v2/{direction}/doi:{normalized}"
    related = download(url)
    field = "citing" if direction == "citations" else "cited"
    dois = []
    for link in related:
        match = DOI_IN_TEXT.search(link.get(field, ""))
        if match:
            value = strip_doi_prefix(match.group(1))
            if value and value not in dois:
                dois.append(value)
    return {
        "doi": normalized,
        "direction": direction,
        "total": len(dois),
        "dois": dois[:limit],
    }


def main(arguments: Optional[list[str]] = None) -> int:
    """Run a search from the command line and print the result as JSON.

    Parameters
    ----------
    arguments : Optional[list[str]]
        Command line arguments. None reads ``sys.argv``.

    Returns
    -------
    int
        0 on success, 1 when the arguments are invalid.
    """
    parser = argparse.ArgumentParser(description="Search open scientific databases.")
    parser.add_argument("question", help="research question")
    parser.add_argument("--limit", type=int, default=5, help="papers per database, 1 to 10")
    parser.add_argument(
        "--sources", nargs="+", choices=sorted(SOURCES), help="databases to query"
    )
    options = parser.parse_args(arguments)
    try:
        result = search_literature(options.question, options.sources, options.limit)
    except ValueError as error:
        print(f"Search failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
