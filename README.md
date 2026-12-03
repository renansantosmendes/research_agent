![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![LangChain](https://img.shields.io/badge/LangChain-1.5.2-1C3C3C?logo=langchain&logoColor=white) ![deepagents](https://img.shields.io/badge/deepagents-0.7.44-6E56CF) ![LangGraph](https://img.shields.io/badge/LangGraph-1.2.25-1C3C3C) ![OpenAI](https://img.shields.io/badge/OpenAI-in_use-412991?logo=openai&logoColor=white) ![Langfuse](https://img.shields.io/badge/Langfuse-5.3.0-000000) ![FastAPI](https://img.shields.io/badge/FastAPI-0.165.1-009688?logo=fastapi&logoColor=white) ![pytest](https://img.shields.io/badge/pytest-9.1.1-0A9EDC?logo=pytest&logoColor=white)

<p align="center">
  <img src="docs/images/research-agent-logo.png" alt="research agent logo: a magnifying glass over a neural network" width="360">
</p>

# Research agent (v0)

A deep agent that researches a topic on arXiv and writes a report. It is
served by a FastAPI endpoint, and every run is traced in Langfuse.

## Architecture

```mermaid
flowchart LR
    client["Client"] -->|POST /research| api["agent/api.py (FastAPI)"]
    api --> agent["agent/deep_agent.py (deep agent)"]
    agent -->|skill| skill["skills/arxiv-research (SKILL.md)"]
    agent -->|tool search_arxiv| tool["agent/tools.py"]
    tool --> script["skills/arxiv-research/scripts/arxiv_search.py"]
    script -->|Atom API| arxiv["arXiv"]
    agent -->|write_file| reports["reports/"]
    api -->|traces| langfuse["Langfuse"]
    agent -->|chat model| openai["OpenAI"]
```

## Layout

```
skills/arxiv-research/      The skill: SKILL.md (instructions) and scripts/ (search code)
skills/scientific-literature/  The skill for several databases: OpenAlex, Crossref, Europe PMC, DBLP, PubMed,
                            plus citations and references from OpenCitations
agent/                      The agent: settings, search tool, deep agent and API
reports/                    Reports written by the agent (one Markdown file per topic)
tests/                      Unit tests, mirroring the layout above
```

The skill and the agent are separate folders on purpose. The skill holds the
know-how and the search code, and the agent loads them. The agent can read
the skills, write only to `reports/`, and cannot read `.env`.

## Setup

```bash
uv venv .venv
.venv/Scripts/activate            # Windows (on macOS/Linux: source .venv/bin/activate)
uv pip install -r requirements-dev.txt
```

Create a `.env` file in this folder with:

| Variable | Required | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | yes | Chat model key. |
| `RESEARCH_MODEL` | no | OpenAI model that writes the report. Default `gpt-4o-mini`. |
| `LANGFUSE_PUBLIC_KEY` | yes | Langfuse project key for the traces. |
| `LANGFUSE_SECRET_KEY` | yes | Langfuse project secret. |
| `LANGFUSE_BASE_URL` | no | Langfuse host. Use this name; `LANGFUSE_HOST` is deprecated. |

## Run

Start an interactive chat in the terminal. Type a topic or a question, and the agent
shows each arXiv search as it runs. Follow-up questions keep the conversation.
Type `exit` to leave:

```bash
python run_local.py
```

Or run one research and print the summary. The report is saved in `reports/`:

```bash
python run_local.py "graph neural networks for time series" --max-results 5
```

Or start the HTTP server:

```bash
python run_local.py --serve --port 8000
```

```bash
curl -X POST http://127.0.0.1:8000/research \
  -H "Content-Type: application/json" \
  -d '{"topic": "graph neural networks for time series forecasting", "max_results": 3}'
```

The response has the topic and the agent's summary. The full report is in
`reports/<slug>.md`.

To search arXiv without the agent, run the skill's script:

```bash
python skills/arxiv-research/scripts/arxiv_search.py "graph neural networks" --max-results 5
```

## Tests

```bash
pytest
```

The tests do not call OpenAI, Langfuse or arXiv. The search tests use a fake
download function, and the API tests use a fake agent.

## Known limits (v0)

- The report structure follows the skill instructions, but the model may leave out
  sections. A report template in the skill would make it stricter.
- Reports are written into `reports/`, and each run makes a new file. Add them to
  `.gitignore` if they should not be versioned.
- The agent runs in the request, so a long research run keeps the HTTP request open.
- The literature skill reads abstracts only. PDF text extraction is not in this version,
  so `pdf_url` is returned for a later reading.
- DBLP sometimes answers automated requests with a verification page. The search reports
  that database as failed and keeps the others.
