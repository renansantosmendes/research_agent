"""Tests for the deep agent builder, its settings and its file permissions."""
import pytest

from agent.config import AgentSettings, load_settings
from agent.deep_agent import PERMISSIONS, build_research_agent


def test_settings_require_the_openai_key_by_name():
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        load_settings({})


def test_settings_use_the_default_model_and_the_override():
    assert load_settings({"OPENAI_API_KEY": "sk-x"}).model_name == "gpt-4o-mini"
    settings = load_settings({"OPENAI_API_KEY": "sk-x", "RESEARCH_MODEL": "gpt-4.1-mini"})
    assert settings.model_name == "gpt-4.1-mini"


def test_the_agent_builds_without_calling_the_provider():
    agent = build_research_agent(AgentSettings("sk-test", "gpt-4o-mini"))

    assert hasattr(agent, "ainvoke")


def test_the_env_file_is_denied_for_reading():
    first = PERMISSIONS[0]

    assert first.operations == ["read"]
    assert first.paths == ["/.env"]
    assert first.mode == "deny"


def test_writes_are_limited_to_the_reports_folder():
    allow, deny_all = PERMISSIONS[1], PERMISSIONS[2]

    assert allow.operations == ["write"] and allow.paths == ["/reports/**"]
    assert allow.mode == "allow"
    assert deny_all.operations == ["write"] and deny_all.paths == ["/**"]
    assert deny_all.mode == "deny"


def test_system_prompt_requires_saving_the_report():
    from agent.deep_agent import SYSTEM_PROMPT

    assert "write_file" in SYSTEM_PROMPT
    assert "/reports/" in SYSTEM_PROMPT
