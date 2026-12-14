import copy
import json
import sys

import pytest

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.test_models import DeterministicToolcallModel, make_toolcall_output
from tests.agents.test_default import default_config, get_text, model_factory, toolcall_config  # noqa: F401

SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


class Recording:
    """Keeps a copy of every context the agent sends."""

    def __init__(self, model):
        self.model = model
        self.sent = []

    def query(self, messages, **kwargs):
        self.sent.append(copy.deepcopy(messages))
        return self.model.query(messages, **kwargs)

    def __getattr__(self, name):
        return getattr(self.model, name)


def rewrite(path, expression: str) -> str:
    """A bash command that rewrites the context file's messages as `expression` of the current `m`."""
    script = (
        f"import json, pathlib; p = pathlib.Path({str(path)!r}); m = json.loads(p.read_text())['messages']; "
        f"p.write_text(json.dumps({{'messages': {expression}}}))"
    )
    return f"{sys.executable} -c {json.dumps(script)}"


def notes(messages: list[dict]) -> list[str]:
    return [get_text(m) for m in messages if get_text(m).startswith("[context]")]


def test_model_prunes_its_own_context(model_factory, tmp_path):  # noqa: F811
    factory, config = model_factory
    path = tmp_path / "context.json"
    summary = {"role": "user", "content": "Summary: the marker was printed."}
    model = Recording(
        factory(
            [
                ("Print a lot", [{"command": "echo BIGOUTPUT"}]),
                ("Prune it", [{"command": rewrite(path, f"m[:2] + [{summary!r}]")}]),
                ("Finish", [{"command": SUBMIT}]),
            ]
        )
    )
    agent = DefaultAgent(model, LocalEnvironment(), **config | {"transcript_path": path})

    assert agent.run("Prune")["exit_status"] == "Submitted"
    first, second, third = model.sent
    assert "BIGOUTPUT" in json.dumps(second)
    assert "BIGOUTPUT" not in json.dumps(third)
    assert third[:3] == [*first[:2], summary]
    assert third[3]["extra"]["actions"][0]["command"].startswith(sys.executable)  # this step's own call survives
    assert notes(third)[-2:] == ["[context] Loaded your edited context (5 -> 3 messages).", notes(third)[-1]]
    assert notes(third)[-1].startswith("[context] step 2 | context unknown tokens | cost $")
    assert all("extra" not in m for m in json.loads(path.read_text())["messages"])

    saved = agent.serialize()
    assert "BIGOUTPUT" in json.dumps(saved["messages"])
    assert "BIGOUTPUT" not in json.dumps(saved["context"])
    assert saved["messages"][-1]["extra"]["exit_status"] == "Submitted"


class RejectsEdits(DeterministicToolcallModel):
    """Rejects any context carrying the marker, like an API refusing an orphaned tool result."""

    def query(self, messages, **kwargs):
        if "REJECT_ME" in json.dumps(messages):
            error = RuntimeError("tool result without a matching tool call")
            error.status_code = 400
            raise error
        return super().query(messages, **kwargs)


def tool_turn(command: str, call_id: str) -> dict:
    call = {
        "id": call_id,
        "type": "function",
        "function": {"name": "bash", "arguments": json.dumps({"command": command})},
    }
    return make_toolcall_output(None, [call], [{"command": command, "tool_call_id": call_id}])


def test_rejected_edit_restores_the_unedited_context(toolcall_config, tmp_path):  # noqa: F811
    path = tmp_path / "context.json"
    model = Recording(
        RejectsEdits(
            outputs=[
                tool_turn("echo kept", "call_1"),
                tool_turn(rewrite(path, "m + [{'role': 'user', 'content': 'REJECT' + '_ME'}]"), "call_2"),
                tool_turn(SUBMIT, "call_3"),
            ]
        )
    )
    agent = DefaultAgent(model, LocalEnvironment(), **toolcall_config | {"transcript_path": path})

    assert agent.run("Reject")["exit_status"] == "Submitted"
    rejected, restored = model.sent[2], model.sent[3]
    assert "REJECT_ME" in json.dumps(rejected)
    assert "REJECT_ME" not in json.dumps(restored)
    assert "kept" in json.dumps(restored)
    assert notes(restored)[-2].startswith("[context] The API rejected your edited context")
    assert "tool result without a matching tool call" in notes(restored)[-2]


@pytest.mark.parametrize("content", [b"not json", b"\x80\x81 not utf-8", b'{"messages": []}'])
def test_unreadable_edit_is_reported_once_and_ignored(toolcall_config, tmp_path, content):  # noqa: F811
    path = tmp_path / "context.json"
    write = f"import pathlib; pathlib.Path({str(path)!r}).write_bytes({content!r})"
    model = Recording(
        DeterministicToolcallModel(
            outputs=[
                tool_turn(f"{sys.executable} -c {json.dumps(write)}", "call_1"),
                tool_turn("echo next", "call_2"),
                tool_turn(SUBMIT, "call_3"),
            ]
        )
    )
    agent = DefaultAgent(model, LocalEnvironment(), **toolcall_config | {"transcript_path": path})

    assert agent.run("Break it")["exit_status"] == "Submitted"
    unreadable = [n for n in notes(model.sent[-1]) if "could not be loaded" in n]
    assert len(unreadable) == 1
    assert model.sent[1][: len(model.sent[0])] == model.sent[0]
    assert len(model.sent[1]) > len(model.sent[0])
    assert json.loads(path.read_text())["messages"][0]["role"] == "system"


def test_context_tokens_come_from_the_last_call(toolcall_config):  # noqa: F811
    agent = DefaultAgent(DeterministicToolcallModel(outputs=[]), LocalEnvironment(), **toolcall_config)
    agent.history = [{"role": "assistant", "extra": {"response": {"usage": {"prompt_tokens": 1234}}}}]
    assert agent._context_tokens() == 1234
    agent.history.append({"object": "response", "usage": {"input_tokens": 99}, "extra": {}})
    assert agent._context_tokens() == 99
    agent.history.append({"role": "user", "content": "[context] note"})
    assert agent._context_tokens() == 99
