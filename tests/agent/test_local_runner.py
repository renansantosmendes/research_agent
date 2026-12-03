"""Tests for the terminal runner of the research agent."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import local_runner


class FakeAgent:
    """Stand-in for the agent that returns a preset final message."""

    def __init__(self, content):
        self.content = content

    async def ainvoke(self, payload: dict, config: dict | None = None) -> dict:
        """Return the preset message as the final state.

        Parameters
        ----------
        payload : dict
            The input sent to the agent, ignored by the fake.
        config : dict | None
            Run configuration, ignored by the fake.

        Returns
        -------
        dict
            A state with one message holding the preset content.
        """
        return {"messages": [SimpleNamespace(content=self.content)]}


class FlushRecorder:
    """Stand-in for the Langfuse client that counts flushes."""

    def __init__(self):
        self.count = 0

    def flush(self) -> None:
        """Count one flush."""
        self.count += 1


def test_request_text_matches_the_http_message():
    text = local_runner.build_request("graphs", 4)

    assert text == "Research topic: graphs\nUse at most 4 papers."


def test_run_research_returns_the_answer_and_flushes(monkeypatch):
    recorder = FlushRecorder()
    monkeypatch.setattr(local_runner, "get_client", lambda: recorder)

    import asyncio

    answer = asyncio.run(local_runner.run_research("graphs", 3, agent=FakeAgent("Done.")))

    assert answer == "Done."
    assert recorder.count == 1


def test_report_files_lists_only_markdown(tmp_path):
    (tmp_path / "a.md").write_text("x", encoding="utf-8")
    (tmp_path / "b.txt").write_text("x", encoding="utf-8")

    assert [p.name for p in local_runner.report_files(tmp_path)] == ["a.md"]
    assert local_runner.report_files(tmp_path / "missing") == []


def test_parse_arguments_defaults():
    options = local_runner.parse_arguments(["graphs"])

    assert options.topic == "graphs"
    assert options.max_results == 5
    assert options.serve is False
    assert options.port == local_runner.DEFAULT_PORT


def test_serve_starts_the_uvicorn_server(monkeypatch):
    calls = []
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: calls.append((app, kwargs)))

    assert local_runner.main(["--serve", "--port", "9000"]) == 0
    assert calls == [("agent.api:app", {"host": "127.0.0.1", "port": 9000})]


def test_missing_topic_returns_usage_error(capsys):
    assert local_runner.main([]) == 2
    assert "topic" in capsys.readouterr().out


@pytest.mark.parametrize("max_results", ["0", "26"])
def test_out_of_range_max_results_is_rejected(max_results, capsys):
    assert local_runner.main(["graphs", "--max-results", max_results]) == 2


def test_missing_key_is_reported_without_a_traceback(monkeypatch, capsys):
    def no_key() -> None:
        """Fail as if OPENAI_API_KEY were missing."""
        raise ValueError("OPENAI_API_KEY is not set")

    monkeypatch.setattr(local_runner, "build_research_agent", no_key)

    assert local_runner.main(["graphs"]) == 1
    assert "OPENAI_API_KEY" in capsys.readouterr().out


def test_main_prints_the_answer_and_the_new_report(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(local_runner, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(local_runner, "CallbackHandler", lambda: None)
    monkeypatch.setattr(local_runner, "get_client", lambda: FlushRecorder())
    monkeypatch.setattr(local_runner, "build_research_agent", lambda: _write_and_answer(tmp_path))

    assert local_runner.main(["graphs for forecasting", "--max-results", "2"]) == 0

    output = capsys.readouterr().out
    assert "Summary of the report." in output
    assert "graphs.md" in output


def _write_and_answer(folder: Path) -> FakeAgent:
    """Build a fake agent that saves a report before it answers.

    Parameters
    ----------
    folder : Path
        Folder where the fake agent writes its report.

    Returns
    -------
    FakeAgent
        The fake agent.
    """

    class WritingAgent(FakeAgent):
        async def ainvoke(self, payload: dict, config: dict | None = None) -> dict:
            """Write the report, then answer as the base fake does.

            Parameters
            ----------
            payload : dict
                The input sent to the agent.
            config : dict | None
                Run configuration.

            Returns
            -------
            dict
                The final state.
            """
            (folder / "graphs.md").write_text("# Report", encoding="utf-8")
            return await super().ainvoke(payload, config)

    return WritingAgent("Summary of the report.")
