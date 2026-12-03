"""Search tool of the research agent, loaded from the arxiv-research skill."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

from langchain_core.tools import tool

from agent.config import PROJECT_ROOT

SEARCH_SCRIPT = PROJECT_ROOT / "skills" / "arxiv-research" / "scripts" / "arxiv_search.py"


def load_search_module(path: Path = SEARCH_SCRIPT) -> ModuleType:
    """Import the skill's search script from its file path.

    The skill folder has a hyphen in its name, so it cannot be imported as a
    package. The script is loaded from its path instead.

    Parameters
    ----------
    path : Path
        The file path of ``arxiv_search.py``.

    Returns
    -------
    ModuleType
        The loaded module, with ``search_arxiv`` among its attributes.
    """
    spec = importlib.util.spec_from_file_location("arxiv_search", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the search script at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
