"""Search tool of the research agent, loaded from the arxiv-research skill."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

from langchain_core.tools import tool

from agent.config import PROJECT_ROOT

SEARCH_SCRIPT = PROJECT_ROOT / "skills" / "arxiv-research" / "scripts" / "arxiv_search.py"
LITERATURE_SCRIPT = (
    PROJECT_ROOT / "skills" / "scientific-literature" / "scripts" / "literature_search.py"
)
ABSTRACT_PREVIEW_LENGTH = 600


def load_module(module_name: str, path: Path) -> ModuleType:
    """Import a script of a skill from its file path.

    Skill folders have hyphens in their names, so they cannot be imported as
    packages. Their scripts are loaded from the file path instead.

    Parameters
    ----------
    module_name : str
        The name given to the loaded module.
    path : Path
        The file path of the script.

    Returns
    -------
    ModuleType
        The loaded module.

    Raises
    ------
    ImportError
        If the file cannot be loaded as a module.
    """
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the search script at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_search_module(path: Path = SEARCH_SCRIPT) -> ModuleType:
    """Import the arXiv search script of the arxiv-research skill.

    Parameters
    ----------
    path : Path
        The file path of ``arxiv_search.py``.

    Returns
    -------
    ModuleType
        The loaded module, with ``search_arxiv`` among its attributes.
    """
    return load_module("arxiv_search", path)


SEARCH_MODULE = load_search_module()


@tool
def search_arxiv(query: str, max_results: int = 5) -> str:
    """Search arXiv for papers matching a query and return them as JSON.

    Use English words for the query. The result is a JSON list of papers,
    each with arxiv_id, title, authors, published, summary, abs_url and
    pdf_url. On failure the result is a JSON object with an error message.

    Parameters
    ----------
    query : str
        Words describing the topic to search for, in English.
    max_results : int
        Number of papers to return, from 1 to 25.

    Returns
    -------
    str
        A JSON list of papers, or a JSON object with an ``error`` key.
    """
    try:
        papers = SEARCH_MODULE.search_arxiv(query, max_results)
    except (ValueError, OSError) as error:
        return json.dumps({"error": str(error)}, ensure_ascii=False)
    return json.dumps(papers, ensure_ascii=False)


LITERATURE_MODULE = load_module("literature_search", LITERATURE_SCRIPT)


def _shorten_abstracts(result: dict) -> dict:
    """Cut each abstract in a search result to a preview length.

    Parameters
    ----------
    result : dict
        The result of ``search_literature``, with a ``papers`` list.

    Returns
    -------
    dict
        The same result, with each abstract shortened.
    """
    for paper in result.get("papers", []):
        abstract = paper.get("abstract") or ""
        if len(abstract) > ABSTRACT_PREVIEW_LENGTH:
            paper["abstract"] = abstract[:ABSTRACT_PREVIEW_LENGTH] + "..."
    return result


@tool
def search_literature(
    question: str,
    sources: list[str] | None = None,
    limit: int = 5,
) -> str:
    """Search open scientific databases for papers answering a question.

    Use English words for the question. sources is a list from openalex,
    crossref, europe_pmc, dblp and pubmed; leave it empty to query all. limit
    is the number of papers per database, from 1 to 10. The result is a JSON
    object with papers (merged, most cited first), errors (the databases that
    failed and why) and sources_queried.

    Parameters
    ----------
    question : str
        The research question, in English for the best coverage.
    sources : list[str] | None
        Databases to query. None queries all of them.
    limit : int
        Papers per database, from 1 to 10.

    Returns
    -------
    str
        A JSON object with the search result, or with an ``error`` key.
    """
    try:
        result = LITERATURE_MODULE.search_literature(question, sources, limit)
    except (ValueError, OSError) as error:
        return json.dumps({"error": str(error)}, ensure_ascii=False)
    return json.dumps(_shorten_abstracts(result), ensure_ascii=False)


@tool
def get_citations(doi: str, direction: str = "citations", limit: int = 20) -> str:
    """List the DOIs that cite a paper, or that the paper cites.

    direction is citations (papers that cite the DOI) or references (papers the
    DOI cites). The result is a JSON object with the total number of related
    DOIs and up to limit of them. Popular papers can have tens of thousands.

    Parameters
    ----------
    doi : str
        The DOI of the paper, such as 10.1038/nature14539.
    direction : str
        citations or references.
    limit : int
        Maximum number of DOIs to return, from 1 to 100.

    Returns
    -------
    str
        A JSON object with the related DOIs, or with an ``error`` key.
    """
    try:
        result = LITERATURE_MODULE.get_citations(doi, direction, limit)
    except (ValueError, OSError) as error:
        return json.dumps({"error": str(error)}, ensure_ascii=False)
    return json.dumps(result, ensure_ascii=False)
