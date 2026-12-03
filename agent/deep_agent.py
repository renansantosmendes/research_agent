"""Build the research deep agent: model, search tool, skills and file permissions."""

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from deepagents.middleware.filesystem import FilesystemPermission
from langchain_openai import ChatOpenAI
from langgraph.graph.state import CompiledStateGraph

from agent.config import PROJECT_ROOT, AgentSettings, load_settings
from agent.tools import get_citations, read_paper_pdf, search_arxiv, search_literature

AGENT_NAME = "arxiv-research-agent"
SKILLS_SOURCES = ["/skills/"]
SYSTEM_PROMPT = (
    "You are a research assistant. For a research topic on arXiv, follow the "
    "arxiv-research skill. For a question that needs several databases, citations "
    "or DOIs, follow the scientific-literature skill with search_literature and "
    "get_citations, and read_paper_pdf for the full text of papers with a pdf_url. "
    "Save the report with write_file to "
    "/reports/<short-slug>.md before you answer. The write_file call is required; a "
    "report that exists only in the chat does not count. Cite only papers that "
    "search_arxiv returned. Your final answer is a short summary of the findings, "
    "followed by the path of the saved report. Answer in the language of the user's request."
)
PERMISSIONS = [
    FilesystemPermission(operations=["read"], paths=["/.env"], mode="deny"),
    FilesystemPermission(operations=["write"], paths=["/reports/**"], mode="allow"),
    FilesystemPermission(operations=["write"], paths=["/**"], mode="deny"),
]


def build_research_agent(
    settings: AgentSettings | None = None,
) -> CompiledStateGraph:
    """Create the research agent as a compiled LangGraph graph.

    The agent reads skills from the ``skills`` folder and can write only inside
    ``reports``. It cannot read the ``.env`` file.

    Parameters
    ----------
    settings : AgentSettings | None
        Settings to use. None reads them from the environment.

    Returns
    -------
    CompiledStateGraph
        The agent. Call ``invoke`` or ``ainvoke`` with ``{"messages": [...]}``.

    Raises
    ------
    ValueError
        If OPENAI_API_KEY is not set.

    Example
    -------
    >>> agent = build_research_agent(AgentSettings("sk-test", "gpt-4o-mini"))
    """
    settings = settings or load_settings()
    model = ChatOpenAI(model=settings.model_name, api_key=settings.openai_api_key)
    backend = FilesystemBackend(root_dir=PROJECT_ROOT, virtual_mode=True)
    return create_deep_agent(
        model=model,
        tools=[search_arxiv, search_literature, get_citations, read_paper_pdf],
        system_prompt=SYSTEM_PROMPT,
        skills=SKILLS_SOURCES,
        permissions=PERMISSIONS,
        backend=backend,
        name=AGENT_NAME,
    )
