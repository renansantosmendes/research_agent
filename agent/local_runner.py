"""Run the research agent from the terminal, with or without the HTTP server."""

import argparse
import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

from langchain_core.messages import HumanMessage
from langfuse import get_client
from langfuse.langchain import CallbackHandler
from langgraph.graph.state import CompiledStateGraph

from agent.api import MAX_PAPERS, message_text
from agent.config import PROJECT_ROOT
from agent.deep_agent import build_research_agent

REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_PORT = 8000
MIN_TOPIC_LENGTH = 3


def build_request(topic: str, max_results: int) -> str:
    """Build the user message sent to the agent.

    Parameters
    ----------
    topic : str
        The research topic.
    max_results : int
        Maximum number of papers the agent may use.

    Returns
    -------
    str
        The message text, the same one the HTTP endpoint sends.

    Example
    -------
    >>> build_request("graphs", 3).splitlines()[1]
    'Use at most 3 papers.'
    """
    return f"Research topic: {topic}\nUse at most {max_results} papers."


async def run_research(
    topic: str,
    max_results: int,
    agent: CompiledStateGraph | None = None,
) -> str:
    """Run the agent on a topic and return its final answer.

    Parameters
    ----------
    topic : str
        The research topic.
    max_results : int
        Maximum number of papers the agent may use.
    agent : CompiledStateGraph | None
        Agent to run. None builds the default research agent.

    Returns
    -------
    str
        The text of the agent's last message.
    """
    agent = agent or build_research_agent()
    handler = CallbackHandler()
    message = HumanMessage(content=build_request(topic, max_results))
    try:
        result = await agent.ainvoke({"messages": [message]}, config={"callbacks": [handler]})
    finally:
        get_client().flush()
    return message_text(result["messages"][-1].content)


def report_files(directory: Optional[Path] = None) -> list[Path]:
    """List the Markdown reports in the reports folder.

    Parameters
    ----------
    directory : Optional[Path]
        Folder to list. None uses the project's reports folder.

    Returns
    -------
    list[Path]
        The ``.md`` files, sorted by name.
    """
    folder = directory or REPORTS_DIR
    if not folder.exists():
        return []
    return sorted(folder.glob("*.md"))


def parse_arguments(arguments: Optional[Sequence[str]]) -> argparse.Namespace:
    """Read the command line options.

    Parameters
    ----------
    arguments : Optional[Sequence[str]]
        Arguments to parse. None reads ``sys.argv``.

    Returns
    -------
    argparse.Namespace
        The parsed options: topic, max_results, serve and port.
    """
    parser = argparse.ArgumentParser(description="Run the arXiv research agent locally.")
    parser.add_argument("topic", nargs="?", help="research topic, in any language")
    parser.add_argument(
        "--max-results", type=int, default=5, help=f"papers to use, from 1 to {MAX_PAPERS}"
    )
    parser.add_argument("--serve", action="store_true", help="start the HTTP server instead")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="port of the server")
    return parser.parse_args(arguments)


def main(arguments: Optional[Sequence[str]] = None) -> int:
    """Run a research from the terminal, or start the HTTP server.

    Parameters
    ----------
    arguments : Optional[Sequence[str]]
        Command line arguments. None reads ``sys.argv``.

    Returns
    -------
    int
        0 on success, 1 when the agent cannot start (for example, a missing
        OPENAI_API_KEY), and 2 when the arguments are invalid.
    """
    options = parse_arguments(arguments)
    if options.serve:
        import uvicorn

        uvicorn.run("agent.api:app", host="127.0.0.1", port=options.port)
        return 0
    if not options.topic or len(options.topic.strip()) < MIN_TOPIC_LENGTH:
        print("Give a topic with at least 3 characters, or use --serve.")
        return 2
    if not 1 <= options.max_results <= MAX_PAPERS:
        print(f"--max-results must be between 1 and {MAX_PAPERS}.")
        return 2

    reports_before = set(report_files())
    try:
        answer = asyncio.run(run_research(options.topic.strip(), options.max_results))
    except ValueError as error:
        print(f"Cannot start the agent: {error}")
        return 1

    print(answer)
    new_reports = [path for path in report_files() if path not in reports_before]
    for path in new_reports:
        print(f"Report saved: {path}")
    return 0
