"""Run the research agent from the terminal: one topic, or an interactive chat."""

import argparse
import asyncio
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, Optional

import uvicorn
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langfuse import get_client
from langfuse.langchain import CallbackHandler
from langgraph.graph.state import CompiledStateGraph

from agent.api import MAX_PAPERS, message_text
from agent.config import PROJECT_ROOT
from agent.deep_agent import build_research_agent

REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_PORT = 8000
MIN_TOPIC_LENGTH = 3
EXIT_COMMANDS = {"exit", "quit", "sair"}
ARGUMENT_PREVIEW_LENGTH = 60


def build_request(topic: str, max_results: int) -> str:
    """Build the user message for a one-shot research.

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


def format_tool_call(call: dict[str, Any]) -> str:
    """Describe one tool call the agent made, for the progress display.

    Parameters
    ----------
    call : dict[str, Any]
        A tool call, with a ``name`` and an ``args`` dict.

    Returns
    -------
    str
        A line such as ``  -> search_arxiv(query='graphs', max_results=5)``.

    Example
    -------
    >>> format_tool_call({"name": "write_file", "args": {"file_path": "/a.md"}})
    "  -> write_file(file_path='/a.md')"
    """
    arguments = ", ".join(
        f"{key}={_preview(value)}" for key, value in call.get("args", {}).items()
    )
    return f"  -> {call.get('name', 'tool')}({arguments})"


def _preview(value: Any) -> str:
    """Return the repr of a tool argument, shortened when it is long.

    Parameters
    ----------
    value : Any
        The argument value.

    Returns
    -------
    str
        The repr of the value, cut to ARGUMENT_PREVIEW_LENGTH characters.
    """
    text = repr(value)
    if len(text) > ARGUMENT_PREVIEW_LENGTH:
        return text[:ARGUMENT_PREVIEW_LENGTH] + "..."
    return text


def progress_lines(update: dict[str, Any]) -> list[str]:
    """List the progress lines of one streamed update.

    Parameters
    ----------
    update : dict[str, Any]
        One streamed update: a mapping from node name to its partial state.

    Returns
    -------
    list[str]
        One line for each tool call the agent made in this update.
    """
    lines: list[str] = []
    for node_update in update.values():
        if not isinstance(node_update, dict):
            continue
        for message in node_update.get("messages", []):
            for call in getattr(message, "tool_calls", None) or []:
                lines.append(format_tool_call(call))
    return lines


def new_messages(update: dict[str, Any]) -> list[BaseMessage]:
    """Collect the messages a streamed update adds to the conversation.

    Parameters
    ----------
    update : dict[str, Any]
        One streamed update: a mapping from node name to its partial state.

    Returns
    -------
    list[BaseMessage]
        The messages, in the order the nodes produced them.
    """
    messages: list[BaseMessage] = []
    for node_update in update.values():
        if isinstance(node_update, dict):
            messages.extend(node_update.get("messages", []))
    return messages


async def run_turn(
    agent: CompiledStateGraph,
    history: list[BaseMessage],
    on_progress: Callable[[str], None],
) -> str:
    """Run the agent on the conversation so far, and report its progress.

    The messages the agent produces are appended to ``history`` in place, so
    the next turn sees them. The Langfuse client is flushed at the end.

    Parameters
    ----------
    agent : CompiledStateGraph
        The research agent.
    history : list[BaseMessage]
        The conversation so far, ending with the user's new message.
    on_progress : Callable[[str], None]
        Receives one line for each tool call, as it happens.

    Returns
    -------
    str
        The text of the agent's final answer, or an empty string.
    """
    final_answer = ""
    handler = CallbackHandler()
    try:
        async for update in agent.astream(
            {"messages": history},
            stream_mode="updates",
            config={"callbacks": [handler]},
        ):
            for line in progress_lines(update):
                on_progress(line)
            for message in new_messages(update):
                history.append(message)
                if isinstance(message, AIMessage) and not message.tool_calls:
                    final_answer = message_text(message.content)
    finally:
        await asyncio.to_thread(get_client().flush)
    return final_answer


async def run_chat(
    agent: CompiledStateGraph,
    read_line: Callable[[], Awaitable[str]],
    write: Callable[[str], None],
) -> None:
    """Chat with the agent in the terminal until the user leaves.

    Every message in the conversation is kept, so follow-up questions use the
    earlier answers. Type ``exit``, ``quit`` or ``sair`` to leave.

    Parameters
    ----------
    agent : CompiledStateGraph
        The research agent.
    read_line : Callable[[], Awaitable[str]]
        Reads the next line the user typed.
    write : Callable[[str], None]
        Prints one line of output.
    """
    history: list[BaseMessage] = []
    write("Research agent. Type a topic or a question. Type 'exit' to leave.")
    while True:
        line = (await read_line()).strip()
        if not line:
            continue
        if line.lower() in EXIT_COMMANDS:
            break
        history.append(HumanMessage(content=line))
        write("Researching...")
        answer = await run_turn(agent, history, on_progress=write)
        write(f"\nagent> {answer or '(no answer)'}\n")
    write("Bye.")


async def ask_terminal(prompt: str = "you> ") -> str:
    """Read one line from the terminal without blocking the event loop.

    Parameters
    ----------
    prompt : str
        The text shown before the cursor.

    Returns
    -------
    str
        The line the user typed.
    """
    return await asyncio.to_thread(input, prompt)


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
    parser = argparse.ArgumentParser(
        description="Run the arXiv research agent. Without a topic, start a chat."
    )
    parser.add_argument("topic", nargs="?", help="research topic, in any language")
    parser.add_argument(
        "--max-results", type=int, default=5, help=f"papers to use, from 1 to {MAX_PAPERS}"
    )
    parser.add_argument("--serve", action="store_true", help="start the HTTP server instead")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="port of the server")
    return parser.parse_args(arguments)


def main(arguments: Optional[Sequence[str]] = None) -> int:
    """Start the chat, run one topic, or start the HTTP server.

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
        uvicorn.run("agent.api:app", host="127.0.0.1", port=options.port)
        return 0
    if options.topic is None:
        return _start_chat()
    if len(options.topic.strip()) < MIN_TOPIC_LENGTH:
        print("Give a topic with at least 3 characters.")
        return 2
    if not 1 <= options.max_results <= MAX_PAPERS:
        print(f"--max-results must be between 1 and {MAX_PAPERS}.")
        return 2
    return _run_one_topic(options.topic.strip(), options.max_results)


def _start_chat() -> int:
    """Build the agent and run the interactive chat.

    Returns
    -------
    int
        0 when the chat ends normally, 1 when the agent cannot start.
    """
    try:
        agent = build_research_agent()
    except ValueError as error:
        print(f"Cannot start the agent: {error}")
        return 1
    asyncio.run(run_chat(agent, ask_terminal, print))
    return 0


def _run_one_topic(topic: str, max_results: int) -> int:
    """Research one topic and print the answer and the new reports.

    Parameters
    ----------
    topic : str
        The research topic.
    max_results : int
        Maximum number of papers the agent may use.

    Returns
    -------
    int
        0 on success, 1 when the agent cannot start.
    """
    reports_before = set(report_files())
    try:
        agent = build_research_agent()
    except ValueError as error:
        print(f"Cannot start the agent: {error}")
        return 1
    history: list[BaseMessage] = [HumanMessage(content=build_request(topic, max_results))]
    answer = asyncio.run(run_turn(agent, history, on_progress=print))
    print(answer)
    for path in report_files():
        if path not in reports_before:
            print(f"Report saved: {path}")
    return 0
