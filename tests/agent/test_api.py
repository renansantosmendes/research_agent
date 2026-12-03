"""Tests for the FastAPI endpoints of the research agent."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent import api


class FakeAgent:
    """Stand-in for the compiled agent that returns a preset final message."""

    def __init__(self, content):
        self.content = content
        self.received = None

    async def ainvoke(self, payload: dict, config: dict | None = None) -> dict:
        """Record the payload and return the preset message.

        Parameters
        ----------
        payload : dict
            The input sent to the agent.
        config : dict | None
            Run configuration, ignored by the fake.

        Returns
        -------
        dict
            A state with one message holding the preset content.
        """
        self.received = payload
        return {"messages": [SimpleNamespace(content=self.content)]}


@pytest.fixture
def client() -> TestClient:
    """Return a test client for the API.

    Returns
    -------
    TestClient
        Client bound to the FastAPI application.
    """
    return TestClient(api.app)


@pytest.fixture
def fake_agent(monkeypatch: pytest.MonkeyPatch) -> FakeAgent:
    """Replace the agent of the API with a fake one.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Used to replace the agent getter.

    Returns
    -------
    FakeAgent
        The fake agent, which records what it receives.
    """
    agent = FakeAgent("Relatorio em /reports/graphs.md")
    monkeypatch.setattr(api, "get_agent", lambda: agent)
    return agent


def test_health_is_up(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_research_returns_the_agent_report(client, fake_agent):
    response = client.post("/research", json={"topic": "graph neural networks", "max_results": 3})

    assert response.status_code == 200
    assert response.json() == {
        "topic": "graph neural networks",
        "report": "Relatorio em /reports/graphs.md",
    }
    sent = fake_agent.received["messages"][0].content
    assert "graph neural networks" in sent
    assert "at most 3 papers" in sent


@pytest.mark.parametrize(
    "body",
    [
        {"topic": "ab"},
        {"topic": "graphs", "max_results": 0},
        {"topic": "graphs", "max_results": 26},
    ],
)
def test_invalid_requests_are_rejected_before_the_agent_runs(client, fake_agent, body):
    response = client.post("/research", json=body)

    assert response.status_code == 422
    assert fake_agent.received is None


def test_content_blocks_are_joined_into_text():
    blocks = [{"type": "text", "text": "First"}, {"type": "tool_use"}, {"type": "text", "text": "Second"}]

    assert api.message_text(blocks) == "First\n\nSecond"
    assert api.message_text("plain") == "plain"
