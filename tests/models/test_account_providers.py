import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from minisweagent.models import get_model, get_model_class
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.litellm_response_model import LitellmResponseModel


def test_codex_defaults_to_responses_but_explicit_class_wins():
    model = get_model("chatgpt/gpt-6.1-sol", {"web_search": True})
    assert isinstance(model, LitellmResponseModel)
    assert model.config.model_name == "chatgpt/gpt-6.1-sol"
    assert model._calculate_cost({"model": "gpt-6.1-sol"}) == {"cost": 0.0}
    assert get_model_class("chatgpt/gpt-6.1-sol", "litellm") is LitellmModel
    assert get_model_class("openai/gpt-6.1-sol") is LitellmModel
    assert get_model_class("anthropic/claude-sonnet-4-5-20250929") is LitellmModel


def test_codex_replays_tool_output_through_responses(tmp_path):
    pytest.importorskip("litellm.llms.chatgpt.responses.transformation")
    pytest.importorskip("mcp")
    (tmp_path / "auth.json").write_text(
        json.dumps(
            {
                "access_token": "offline-placeholder",
                "account_id": "offline-account",
                "expires_at": time.time() + 3600,
            }
        )
    )
    requests = []

    class ResponsesServer(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            response = {
                "id": "resp_test",
                "object": "response",
                "created_at": 1765000000,
                "status": "completed",
                "model": "gpt-6.1-sol",
                "output": [
                    {
                        "id": "fc_1",
                        "type": "function_call",
                        "status": "completed",
                        "name": "bash",
                        "arguments": '{"command":"pwd"}',
                        "call_id": "call_1",
                    }
                ],
            }
            event = json.dumps({"type": "response.completed", "response": response})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(f"data: {event}\n\n".encode())

    program = """
from minisweagent.models import get_model

model = get_model(config={"model_name": "chatgpt/gpt-6.1-sol", "web_search": True})
messages = [model.format_message(role="user", content="Run pwd")]
reply = model.query(messages)
assert reply["extra"]["actions"] == [{"command": "pwd", "tool_call_id": "call_1"}]
messages += [reply, *model.format_observation_messages(reply, [{"output": "/project", "returncode": 0, "exception_info": ""}])]
assert model.query(messages)["extra"]["actions"] == reply["extra"]["actions"]
"""
    with HTTPServer(("127.0.0.1", 0), ResponsesServer) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            result = subprocess.run(
                [sys.executable, "-c", program],
                env=os.environ
                | {
                    "CHATGPT_TOKEN_DIR": str(tmp_path),
                    "CHATGPT_AUTH_FILE": "auth.json",
                    "CHATGPT_API_BASE": f"http://127.0.0.1:{server.server_port}",
                    "MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT": "1",
                },
                capture_output=True,
                text=True,
                timeout=30,
            )
        finally:
            server.shutdown()
            worker.join()
    assert result.returncode == 0, result.stderr
    assert [path for path, _ in requests] == ["/responses", "/responses"]
    body = requests[-1][1]
    assert body["store"] is False
    assert [tool["name"] for tool in body["tools"]] == ["bash", "web_search"]
    assert body["input"][-1]["call_id"] == "call_1"
    assert "/project" in body["input"][-1]["output"]


def test_codex_login_confirms_the_saved_credential(tmp_path):
    pytest.importorskip("litellm.llms.chatgpt.authenticator")
    (tmp_path / "auth.json").write_text(
        json.dumps({"access_token": "offline-placeholder", "expires_at": time.time() + 3600})
    )
    result = subprocess.run(
        [sys.executable, "-m", "minisweagent.run.utilities.mini_extra", "login", "codex"],
        env=os.environ | {"CHATGPT_TOKEN_DIR": str(tmp_path), "CHATGPT_AUTH_FILE": "auth.json"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "Signed in. Use mini -m chatgpt/<model-id>." in result.stdout


def test_claude_console_sends_headers_and_parses_json_mode(tmp_path):
    pytest.importorskip("anthropic")
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "mini-swe-agent.json").write_text('{"authentication": {"type": "user_oauth"}}')
    requests = []

    class MessagesServer(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((dict(self.headers), body))
            reply = {
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5-20250929",
                "content": [{"type": "tool_use", "id": "toolu_1", "name": "bash", "input": {"command": "pwd"}}],
                "stop_reason": "tool_use",
                "stop_sequence": None,
                "usage": {"input_tokens": 20, "output_tokens": 15},
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

    program = """
import sys
import anthropic
from minisweagent.models import get_model

model = get_model(config={
    "model_name": "anthropic/claude-sonnet-4-5-20250929",
    "model_class": "anthropic_console",
    "model_kwargs": {"extra_headers": {"X-Request-Tag": "review"}, "drop_params": True},
})
model._client = anthropic.Anthropic(base_url=sys.argv[1], api_key="offline-placeholder", max_retries=0)
reply = model.query([model.format_message(role="user", content="Run pwd")])
assert reply["extra"]["actions"] == [{"command": "pwd", "tool_call_id": "toolu_1"}]
"""
    with HTTPServer(("127.0.0.1", 0), MessagesServer) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            result = subprocess.run(
                [sys.executable, "-c", program, f"http://127.0.0.1:{server.server_port}"],
                env=os.environ | {"ANTHROPIC_CONFIG_DIR": str(tmp_path), "MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT": "1"},
                capture_output=True,
                text=True,
                timeout=30,
            )
        finally:
            server.shutdown()
            worker.join()
    assert result.returncode == 0, result.stderr
    headers, body = requests[-1]
    assert headers["X-Request-Tag"] == "review"
    assert "extra_headers" not in body and "json_mode" not in body
    assert [tool["name"] for tool in body["tools"]] == ["bash"]


def test_claude_console_uses_a_profile_and_pins_the_api_host(tmp_path):
    pytest.importorskip("anthropic")
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "example.json").write_text(
        json.dumps(
            {
                "authentication": {"type": "user_oauth"},
                "base_url": "https://example.com",
                "workspace_id": "wrkspc_example",
            }
        )
    )
    program = """
from minisweagent.models import get_model

config = {"model_name": "anthropic/claude-sonnet-4-5-20250929", "model_class": "anthropic_console"}
for profile, command in [("missing", "ant auth login --profile missing"), (None, "mini-extra login anthropic-enterprise")]:
    try:
        get_model(config=config | ({"anthropic_profile": profile} if profile else {}))
    except ValueError as exc:
        assert command in str(exc)
    else:
        raise AssertionError("missing profile was accepted")

model = get_model(config=config | {"anthropic_profile": "example", "web_search": True})
assert model._client.base_url.host == "api.anthropic.com"
assert model._client.default_headers["anthropic-workspace-id"] == "wrkspc_example"
assert model._client.custom_auth is not None
assert model.serialize()["info"]["config"]["model"]["anthropic_profile"] == "example"
assert [tool["function"]["name"] for tool in model._tools()] == ["bash", "web_search"]
"""
    result = subprocess.run(
        [sys.executable, "-c", program],
        env=os.environ | {"ANTHROPIC_CONFIG_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
