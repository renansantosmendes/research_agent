"""FastAPI service that runs the research agent for a topic."""

import asyncio
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI
from langchain_core.messages import HumanMessage
from langfuse import get_client
from langfuse.langchain import CallbackHandler
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from agent.config import PROJECT_ROOT
from agent.deep_agent import build_research_agent

load_dotenv(Path(PROJECT_ROOT) / ".env")

MAX_PAPERS = 25


class ResearchRequest(BaseModel):
    """Body of a research request.

    Attributes
    ----------
    topic : str
        The research topic, in any language. Between 3 and 300 characters.
    max_results : int
        Papers the agent may use, between 1 and 25.
    """

    topic: str = Field(min_length=3, max_length=300)
    max_results: int = Field(default=5, ge=1, le=MAX_PAPERS)


class ResearchResponse(BaseModel):
    """Result of a research request.

    Attributes
    ----------
    topic : str
        The topic that was researched.
    report : str
        The agent's final answer, which summarizes the report it wrote.
    """

    topic: str
    report: str


app = FastAPI(
    title="Research agent",
    version="0.1.0",
    description=(
        "Deep agent that searches arXiv for a topic, writes a report in the "
        "reports folder, and returns a summary. Every run is traced in Langfuse."
    ),
)


@lru_cache(maxsize=1)
def get_agent() -> CompiledStateGraph:
    """Build the agent once and reuse it for every request.

    Returns
    -------
    CompiledStateGraph
        The research agent.
    """
    return build_research_agent()


def message_text(content: Any) -> str:
    """Return the text of a message whose content may be a list of blocks.

    Parameters
    ----------
    content : Any
        The ``content`` of a LangChain message: a string or a list of blocks.

    Returns
    -------
    str
        The text, with the text blocks joined by blank lines.
    """
    if isinstance(content, str):
        return content
    texts = [
        block.get("text", "") for block in content if isinstance(block, dict)
    ]
    return "\n\n".join(text for text in texts if text)


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness check.

    Returns
    -------
    dict[str, str]
        ``{"status": "ok"}`` when the server is running.
    """
    return {"status": "ok"}


@app.post("/research", response_model=ResearchResponse)
async def research(request: ResearchRequest) -> ResearchResponse:
    """Research a topic on arXiv and return the agent's report summary.

    Parameters
    ----------
    request : ResearchRequest
        The topic and the number of papers the agent may use.

    Returns
    -------
    ResearchResponse
        The topic and the agent's final answer.
    """
    agent = get_agent()
    handler = CallbackHandler()
    message = HumanMessage(
        content=(
            f"Research topic: {request.topic}\n"
            f"Use at most {request.max_results} papers."
        )
    )
    try:
        result = await agent.ainvoke(
            {"messages": [message]},
            config={"callbacks": [handler]},
        )
    finally:
        await asyncio.to_thread(get_client().flush)
    return ResearchResponse(
        topic=request.topic,
        report=message_text(result["messages"][-1].content),
    )
