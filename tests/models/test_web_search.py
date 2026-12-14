import json
import os
import subprocess
import sys

import pytest
from litellm import ModelResponse

from minisweagent.exceptions import FormatError
from minisweagent.models import get_model
from minisweagent.models.utils.content_string import get_content_string
from minisweagent.utils.web_search import format_search_results


@pytest.mark.parametrize("model_class", ["litellm", "litellm_response"])
def test_search_tool_roundtrip(model_class):
    config = {"model_name": "openai/gpt-5-mini", "model_class": model_class}
    disabled = get_model(config=config)
    enabled = get_model(config=config | {"web_search": True})
    functions = [spec.get("function", spec)["name"] for spec in enabled._tools()]
    assert functions == ["bash", "web_search"]
    assert len(disabled._tools()) == 1

    def response(arguments):
        bash = {"name": "bash", "arguments": '{"command":"pwd"}'}
        search = {"name": "web_search", "arguments": json.dumps(arguments)}
        if model_class == "litellm_response":
            return {
                "output": [
                    {"type": "function_call", "call_id": "bash-id", **bash},
                    {"type": "function_call", "call_id": "search-id", **search},
                ]
            }
        calls = [
            {"type": "function", "id": call_id, "function": function}
            for call_id, function in (("bash-id", bash), ("search-id", search))
        ]
        return ModelResponse(choices=[{"message": {"role": "assistant", "tool_calls": calls}}])

    query = response({"query": "  release notes  "})
    with pytest.raises(FormatError) as error:
        disabled._parse_actions(query)
    assert "Unknown tool 'web_search'" in get_content_string(error.value.messages[0])
    for bad_query in ({}, {"query": " "}, {"query": 42}, {"query": "a" * 401}):
        with pytest.raises(FormatError) as error:
            enabled._parse_actions(response(bad_query))
        assert "non-empty string" in get_content_string(error.value.messages[0])

    actions = enabled._parse_actions(query)
    assert actions == [
        {"command": "pwd", "tool_call_id": "bash-id"},
        {"tool": "web_search", "query": "release notes", "tool_call_id": "search-id"},
    ]
    observations = enabled.format_observation_messages(
        {"extra": {"actions": actions}},
        [{"returncode": 0, "output": item, "exception_info": ""} for item in ("/project", "hits")],
    )
    id_key = "call_id" if model_class == "litellm_response" else "tool_call_id"
    assert [observation[id_key] for observation in observations] == ["bash-id", "search-id"]
    assert observations[1]["extra"]["raw_output"] == "hits"


def test_search_results_are_bounded_and_keep_source_urls():
    item = {"title": "Title", "url": "https://example.com", "description": "a" * 900, "other": "not included"}
    results = json.loads(format_search_results({"web": {"results": [item] * 9}}))["results"]
    assert results == [{"title": "Title", "url": "https://example.com", "snippet": "a" * 600}] * 5
    assert json.loads(format_search_results({})) == {"results": []}


def test_search_execution_does_not_go_through_bash(tmp_path):
    marker = tmp_path / "shell-ran"
    program = f"""
from minisweagent.agents.default import DefaultAgent
from minisweagent.agents.interactive import InteractiveAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models import get_model

model = get_model(config={{"model_name": "openai/gpt-5-mini", "web_search": True}})
message = {{"extra": {{"actions": [{{"tool": "web_search", "query": {f"touch {marker}"!r}, "tool_call_id": "search-id"}}]}}}}
for agent_class, kwargs in [(DefaultAgent, {{}}), (InteractiveAgent, {{"mode": "yolo"}})]:
    agent = agent_class(model, LocalEnvironment(), system_template="", instance_template="", **kwargs)
    observation, = agent.execute_actions(message)
    assert observation["tool_call_id"] == "search-id"
    assert observation["extra"]["returncode"] == 1
    assert "BRAVE_SEARCH_API_KEY" in observation["content"]
"""
    result = subprocess.run(
        [sys.executable, "-c", program],
        env=os.environ | {"BRAVE_SEARCH_API_KEY": ""},
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert not marker.exists()


def test_web_search_rejects_textbased_model():
    with pytest.raises(ValueError, match="does not support web search"):
        get_model(config={"model_name": "openai/gpt-5-mini", "model_class": "litellm_textbased", "web_search": True})
