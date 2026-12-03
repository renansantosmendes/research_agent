"""Tests for the terminal runner of the research agent."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import local_runner


class FlushRecorder:
    """Stand-in for the Langfuse client that counts flushes."""

    def __init__(self) -> None:
        """Start with no flushes."""
        self.count = 0

    def flush(self) -> None:
        """Count one flush."""
        self.count += 1


class FakeAgent:
    """Stand-in for the agent that streams one search, then answers."""

    def __init__(self, answer: str) -> None:
        """Remember the answer the fake gives.

        Parameters
        ----------
        answer : str
            The final text of the fake agent.
        """
        self.answer = answer
        self.inputs = []

    async def astream(self, payload: dict, stream_mode: str, config: dict) -> AsyncIterator[dict]:
        """Yield one tool-call update, one tool result, then the answer.

        Parameters
        ----------
        payload : dict
            The input, with the conversation so far.
        stream_mode : str
            Expected to be ``updates``.
        config : dict
            Run configuration, ignored by the fake.

        Yields
        ------
        dict
            Updates shaped like the graph's streamed updates.
        """
        self.inputs.append(list(payload["messages"]))
        call = {"name": "search_arxiv", "args": {"query": "graphs", "max_results": 2}, "id": "c1"}
        yield {"model": {"messages": [AIMessage(content="", tool_calls=[call])]}}
        yield {"tools": {"messages": [ToolMessage(content="[]", tool_call_id="c1")]}}
        yield {"model": {"messages": [AIMessage(content=self.answer)]}}


def _write_and_answer(folder: Path) -> FakeAgent:
    """Build a fake agent that saves a report before it answers.

    Parameters
    ----------
    folder : Path
        Folder where the fake agent writes its report.

    Returns
    -------
    FakeAgent
        A fake agent that writes ``graphs.md`` before streaming.
    """

    class WritingAgent(FakeAgent):
        """Fake agent that saves a report before it streams."""

        async def astream(self, payload: dict, stream_mode: str, config: dict) -> AsyncIterator[dict]:
            """Write the report, then stream as the base fake does.

            Parameters
            ----------
            payload : dict
                The input, with the conversation so far.
            stream_mode : str
                Expected to be ``updates``.
            config : dict
                Run configuration.

            Yields
            ------
            dict
                The streamed updates of the base fake.
            """
            (folder / "graphs.md").write_text("# Report", encoding="utf-8")
            async for update in super().astream(payload, stream_mode, config):
                yield update

    return WritingAgent("Summary of the report.")


@pytest.fixture
def flushes(monkeypatch: pytest.MonkeyPatch) -> FlushRecorder:
    """Replace the Langfuse client and the callback handler.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Used to replace the Langfuse names of the runner.

    Returns
    -------
    FlushRecorder
        The recorder that counts the flushes.
    """
    recorder = FlushRecorder()
    monkeypatch.setattr(local_runner, "get_client", lambda: recorder)
    monkeypatch.setattr(local_runner, "CallbackHandler", lambda: None)
    return recorder


def test_request_text_matches_the_http_message():
    assert local_runner.build_request("graphs", 4) == "Research topic: graphs\nUse at most 4 papers."


def test_tool_call_is_described_for_the_progress_display():
    line = local_runner.format_tool_call({"name": "search_arxiv", "args": {"query": "graphs"}})

    assert line == "  -> search_arxiv(query='graphs')"


def test_progress_lines_come_only_from_tool_calls():
    update = {"model": {"messages": [AIMessage(content="", tool_calls=[{"name": "ls", "args": {}, "id": "1"}])]}}

    assert local_runner.progress_lines(update) == ["  -> ls()"]
    assert not local_runner.progress_lines({"tools": {"messages": []}})


def test_run_turn_reports_progress_and_keeps_the_messages(flushes):
    agent = FakeAgent("Done.")
    history = [HumanMessage(content="graphs")]
    progress = []

    answer = asyncio.run(local_runner.run_turn(agent, history, on_progress=progress.append))

    assert answer == "Done."
    assert progress == ["  -> search_arxiv(query='graphs', max_results=2)"]
    assert [type(message).__name__ for message in history] == [
        "HumanMessage",
        "AIMessage",
        "ToolMessage",
        "AIMessage",
    ]
    assert flushes.count == 1


def test_chat_keeps_the_history_for_follow_up_questions(flushes):
    agent = FakeAgent("First answer.")
    lines = iter(["graphs", "and their applications", "exit"])
    written = []

    async def read_line() -> str:
        """Return the next scripted line.

        Returns
        -------
        str
            The next line of the script.
        """
        return next(lines)

    asyncio.run(local_runner.run_chat(agent, read_line, written.append))

    assert len(agent.inputs) == 2
    second_turn = agent.inputs[1]
    assert isinstance(second_turn[0], HumanMessage)
    assert second_turn[0].content == "graphs"
    assert second_turn[-1].content == "and their applications"
    assert any("agent> First answer." in line for line in written)
    assert written[-1] == "Bye."


def test_chat_skips_empty_lines_and_accepts_portuguese_exit(flushes):
    agent = FakeAgent("Answer.")
    lines = iter(["   ", "sair"])
    written = []

    async def read_line() -> str:
        """Return the next scripted line.

        Returns
        -------
        str
            The next line of the script.
        """
        return next(lines)

    asyncio.run(local_runner.run_chat(agent, read_line, written.append))

    assert not agent.inputs
    assert written[-1] == "Bye."


def test_reports_listing_keeps_only_markdown(tmp_path):
    (tmp_path / "a.md").write_text("x", encoding="utf-8")
    (tmp_path / "b.txt").write_text("x", encoding="utf-8")

    assert [p.name for p in local_runner.report_files(tmp_path)] == ["a.md"]
    assert local_runner.report_files(tmp_path / "missing") == []


def test_parse_arguments_defaults():
    options = local_runner.parse_arguments([])

    assert options.topic is None
    assert options.max_results == 5
    assert options.serve is False
    assert options.port == local_runner.DEFAULT_PORT


def test_serve_starts_the_uvicorn_server(monkeypatch: pytest.MonkeyPatch):
    import uvicorn

    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: calls.append((app, kwargs)))

    assert local_runner.main(["--serve", "--port", "9000"]) == 0
    assert calls == [("agent.api:app", {"host": "127.0.0.1", "port": 9000})]


def test_no_topic_starts_the_chat(monkeypatch: pytest.MonkeyPatch, flushes):
    monkeypatch.setattr(local_runner, "build_research_agent", lambda: FakeAgent("Hi."))
    monkeypatch.setattr("builtins.input", lambda prompt="": "exit")

    assert local_runner.main([]) == 0


def test_chat_reports_a_missing_key(monkeypatch: pytest.MonkeyPatch, capsys):
    def no_key() -> None:
        """Fail as if OPENAI_API_KEY were missing."""
        raise ValueError("OPENAI_API_KEY is not set")

    monkeypatch.setattr(local_runner, "build_research_agent", no_key)

    assert local_runner.main([]) == 1
    assert "OPENAI_API_KEY" in capsys.readouterr().out


@pytest.mark.parametrize("max_results", ["0", "26"])
def test_out_of_range_max_results_is_rejected(max_results: str, capsys):
    assert local_runner.main(["graphs", "--max-results", max_results]) == 2


def test_one_topic_prints_the_answer_and_the_new_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, flushes, capsys
):
    monkeypatch.setattr(local_runner, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(local_runner, "build_research_agent", lambda: _write_and_answer(tmp_path))

    assert local_runner.main(["graphs for forecasting", "--max-results", "2"]) == 0

    output = capsys.readouterr().out
    assert "search_arxiv(query='graphs'" in output
    assert "Summary of the report." in output
    assert "graphs.md" in output
