"""Settings of the research agent, read from the environment."""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_NAME = "gpt-4o-mini"


@dataclass(frozen=True)
class AgentSettings:
    """Values the agent needs to run.

    Attributes
    ----------
    openai_api_key : str
        Key used by the chat model. It is never printed.
    model_name : str
        OpenAI model that writes the reports.
    """

    openai_api_key: str
    model_name: str


def load_settings(environ: Mapping[str, str] | None = None) -> AgentSettings:
    """Read the agent settings from the environment.

    Parameters
    ----------
    environ : Mapping[str, str] | None
        Variables to read. None uses ``os.environ``.

    Returns
    -------
    AgentSettings
        The settings. RESEARCH_MODEL overrides the default model.

    Raises
    ------
    ValueError
        If OPENAI_API_KEY is missing. The message names the variable only.

    Example
    -------
    >>> load_settings({"OPENAI_API_KEY": "sk-test"}).model_name
    'gpt-4o-mini'
    """
    variables = os.environ if environ is None else environ
    api_key = variables.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set")
    model_name = variables.get("RESEARCH_MODEL", "").strip() or DEFAULT_MODEL_NAME
    return AgentSettings(openai_api_key=api_key, model_name=model_name)
