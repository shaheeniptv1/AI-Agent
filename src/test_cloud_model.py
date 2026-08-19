"""Unit tests for the OpenAI-compatible cloud chat backend."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from src.cloud_model import (
    CLOUD_PROVIDER,
    CloudChatModel,
    bearer_token,
    endpoint_needs_key,
    fallback_models,
    fetch_models,
    is_nvidia_endpoint,
    nvidia_model_catalog,
    together_model_catalog,
)


class _ChatHandler(BaseHTTPRequestHandler):
    api_key = "test-key"

    def log_message(self, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        server: Any = self.server
        server.requests.append(
            {"path": self.path, "auth": self.headers.get("Authorization"), "body": {}}
        )
        if self.headers.get("Authorization") != f"Bearer {self.api_key}":
            self._json(401, {"error": {"message": "Invalid API key"}})
            return
        self._json(200, {"data": [{"id": "gpt-a"}, {"id": "gpt-b"}]})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        server: Any = self.server
        server.requests.append(
            {
                "path": self.path,
                "auth": self.headers.get("Authorization"),
                "body": body,
            }
        )
        if self.headers.get("Authorization") != f"Bearer {self.api_key}":
            self._json(401, {"error": {"message": "Invalid API key"}})
            return
        stream = bool(body.get("stream"))
        if stream:
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for chunk in ["Hello, ", "cloud", " world!"]:
                    payload = {"choices": [{"delta": {"content": chunk}}]}
                    self.wfile.write(
                        b"data: " + json.dumps(payload).encode("utf-8") + b"\n\n"
                    )
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except OSError:
                pass
            return
        self._json(
            200,
            {
                "choices": [
                    {"message": {"role": "assistant", "content": "Hello, cloud world!"}}
                ]
            },
        )

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def cloud_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ChatHandler)
    server.requests: list[dict[str, Any]] = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    try:
        yield base_url, server.requests
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_bearer_token_strips_scheme_prefix():
    assert bearer_token("sk-abc") == "sk-abc"
    assert bearer_token("Bearer sk-abc") == "sk-abc"
    assert bearer_token("  bearer  sk-abc  ") == "sk-abc"
    assert bearer_token("") == ""
    assert bearer_token("Bearer") == "Bearer"  # no key after the scheme


def test_cloud_chat_model_sends_clean_header_with_prefixed_key(cloud_server):
    base_url, requests = cloud_server
    model = CloudChatModel(
        api_key="Bearer test-key", base_url=base_url, model="gpt-a"
    )
    out = model.create_chat_completion(
        messages=[{"role": "user", "content": "hi"}], max_tokens=8
    )
    assert out["choices"][0]["message"]["content"] == "Hello, cloud world!"
    # The server only accepts "Bearer test-key"; a double scheme would 401.
    assert requests and requests[-1]["auth"] == "Bearer test-key"


def test_fetch_models_strips_prefixed_key(cloud_server):
    base_url, requests = cloud_server
    ids = fetch_models(base_url, api_key="Bearer test-key", timeout=5.0)
    assert ids == ["gpt-a", "gpt-b"]
    assert requests and requests[-1]["auth"] == "Bearer test-key"


def test_fetch_models_accepts_base_url_ending_in_models(cloud_server):
    """A base URL that already ends in /models is used as-is, not doubled."""
    base_url, requests = cloud_server
    ids = fetch_models(base_url + "/models", api_key="test-key", timeout=5.0)
    assert ids == ["gpt-a", "gpt-b"]
    # The request must hit /v1/models exactly once (no /v1/models/models).
    assert requests and requests[-1]["path"] == "/v1/models"


class _StallingHandler(BaseHTTPRequestHandler):
    api_key = "test-key"

    def log_message(self, *args: Any) -> None:
        pass

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        try:
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                payload = {"choices": [{"delta": {"content": "first"}}]}
                self.wfile.write(
                    b"data: " + json.dumps(payload).encode("utf-8") + b"\n\n"
                )
                self.wfile.flush()
                time.sleep(2.0)
                payload = {"choices": [{"delta": {"content": " thing"}}]}
                self.wfile.write(
                    b"data: " + json.dumps(payload).encode("utf-8") + b"\n\n"
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                time.sleep(2.0)
                self._json(
                    200,
                    {"choices": [{"message": {"content": "late"}}]},
                )
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def stalling_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StallingHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    try:
        yield base_url
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def make_model(base_url: str, **kwargs: Any) -> CloudChatModel:
    return CloudChatModel(
        api_key=_ChatHandler.api_key,
        base_url=base_url,
        model="gpt-test",
        **kwargs,
    )


def test_non_streaming_returns_content_and_payload(cloud_server):
    base_url, requests = cloud_server
    model = make_model(base_url)
    result = model.create_chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.0,
        max_tokens=16,
    )
    assert result["choices"][0]["message"]["content"] == "Hello, cloud world!"
    sent = requests[0]
    assert sent["path"] == "/v1/chat/completions"
    assert sent["auth"] == "Bearer test-key"
    assert sent["body"]["model"] == "gpt-test"
    assert "stream" not in sent["body"]
    assert sent["body"]["temperature"] == 0.0
    assert sent["body"]["max_tokens"] == 16


def test_streaming_yields_llama_chunks(cloud_server):
    base_url, _ = cloud_server
    model = make_model(base_url)
    parts: list[str] = []
    for chunk in model.create_chat_completion(
        messages=[{"role": "user", "content": "hi"}], stream=True
    ):
        assert "delta" in chunk["choices"][0]
        delta = chunk["choices"][0]["delta"]
        token = delta.get("content", "")
        if token:
            parts.append(token)
    assert "".join(parts) == "Hello, cloud world!"


def test_streaming_sends_stream_flag(cloud_server):
    base_url, requests = cloud_server
    model = make_model(base_url)
    list(model.create_chat_completion(messages=[{"role": "user", "content": "hi"}], stream=True))
    assert requests[0]["body"]["stream"] is True


def test_cancel_stops_streaming_early(cloud_server):
    base_url, _ = cloud_server
    model = make_model(base_url, should_cancel=lambda: True)
    chunks = list(
        model.create_chat_completion(
            messages=[{"role": "user", "content": "hi"}], stream=True
        )
    )
    assert chunks == []


def test_bad_api_key_raises_and_records_error(cloud_server):
    base_url, _ = cloud_server
    model = CloudChatModel(
        api_key="wrong-key",
        base_url=base_url,
        model="gpt-test",
    )
    with pytest.raises(RuntimeError, match="401"):
        model.create_chat_completion(messages=[{"role": "user", "content": "hi"}])
    assert model.last_error is not None
    assert "Invalid API key" in str(model.last_error)


def test_connection_error_records_last_error():
    model = CloudChatModel(
        api_key="x",
        base_url="http://127.0.0.1:1",
        model="gpt-test",
    )
    with pytest.raises(RuntimeError, match="Cloud request failed"):
        list(
            model.create_chat_completion(
                messages=[{"role": "user", "content": "hi"}], stream=True
            )
        )
    assert model.last_error is not None


def test_requires_credentials():
    with pytest.raises(ValueError, match="API key"):
        CloudChatModel(api_key="", base_url="http://x", model="m")
    with pytest.raises(ValueError, match="base URL"):
        CloudChatModel(api_key="k", base_url="", model="m")
    with pytest.raises(ValueError, match="cloud model"):
        CloudChatModel(api_key="k", base_url="http://x", model="")


def test_local_endpoint_does_not_require_key():
    """Ollama / LM Studio / vLLM run on localhost and need no API key, so the
    constructor must not reject them and the request must omit the header."""
    model = CloudChatModel(
        api_key="", base_url="http://localhost:11434/v1", model="llama3.1"
    )
    assert "Authorization" not in model._headers()
    assert not endpoint_needs_key("http://localhost:11434/v1")
    assert not endpoint_needs_key("http://127.0.0.1:1234/v1")
    assert endpoint_needs_key("https://api.openai.com/v1")
    with pytest.raises(ValueError, match="API key"):
        CloudChatModel(api_key="", base_url="http://x", model="m")


def test_no_messages_raises(cloud_server):
    base_url, _ = cloud_server
    model = make_model(base_url)
    with pytest.raises(ValueError, match="No messages"):
        model.create_chat_completion()


def test_provider_constant_matches_ui_label():
    assert CLOUD_PROVIDER == "OpenAI API"


def test_fetch_models_returns_ids(cloud_server):
    base_url, _ = cloud_server
    ids = fetch_models(base_url, api_key=_ChatHandler.api_key)
    assert ids == ["gpt-a", "gpt-b"]


def test_fetch_models_requires_auth(cloud_server):
    base_url, _ = cloud_server
    with pytest.raises(RuntimeError, match="401"):
        fetch_models(base_url)  # no key -> the test server rejects
    with pytest.raises(RuntimeError, match="Invalid API key"):
        fetch_models(base_url, api_key="wrong")


def test_stream_read_timeout_mid_response_stops_gracefully(stalling_server):
    model = CloudChatModel(
        api_key="k",
        base_url=stalling_server,
        model="gpt-test",
        read_timeout=0.5,
    )
    parts: list[str] = []
    for chunk in model.create_chat_completion(
        messages=[{"role": "user", "content": "hi"}], stream=True
    ):
        parts.append(chunk["choices"][0]["delta"]["content"])
    assert "".join(parts) == "first"
    assert model.last_error is not None
    assert "mid-response" in str(model.last_error)


def test_non_streaming_read_timeout_raises(stalling_server):
    model = CloudChatModel(
        api_key="k",
        base_url=stalling_server,
        model="gpt-test",
        read_timeout=0.5,
    )
    with pytest.raises(RuntimeError, match="timed out"):
        model.create_chat_completion(messages=[{"role": "user", "content": "hi"}])
    assert model.last_error is not None


def test_fallback_models_keeps_live_list():
    """A live model list is never replaced by the fallback."""
    models, used = fallback_models(
        "https://integrate.api.nvidia.com/v1", "Connection timed out", ["live-model"]
    )
    assert used is False
    assert models == ["live-model"]


def test_fallback_models_nvidia_timeout_returns_catalog():
    """A connect/timeout failure for Nvidia's endpoint yields the bundled
    catalog (marked as a fallback)."""
    models, used = fallback_models(
        "https://integrate.api.nvidia.com/v1", "Connection timed out (retried once)", []
    )
    assert used is True
    assert models == nvidia_model_catalog()
    assert "meta/llama-3.1-8b-instruct" in models


def test_fallback_models_together_timeout_returns_catalog():
    """A connect/timeout failure for Together's endpoint yields the bundled
    catalog (marked as a fallback). Regression guard for the previously
    undefined TOGETHER_MODEL_CATALOG NameError."""
    models, used = fallback_models(
        "https://api.together.xyz/v1", "Connection timed out (retried once)", []
    )
    assert used is True
    assert models == together_model_catalog()
    assert "meta-llama/Llama-3.3-70B-Instruct-Turbo" in models


def test_fallback_models_other_endpoint_keeps_empty():
    """Non-Nvidia endpoints get no fallback — a timeout stays an error."""
    models, used = fallback_models(
        "https://api.openai.com/v1", "Connection timed out", []
    )
    assert used is False
    assert models == []


def test_fallback_models_auth_error_not_swallowed():
    """An auth error (not a connectivity failure) must not trigger fallback."""
    models, used = fallback_models(
        "https://integrate.api.nvidia.com/v1", "401: invalid key", []
    )
    assert used is False
    assert models == []


def test_is_nvidia_endpoint_matches_current_and_legacy():
    assert is_nvidia_endpoint("https://integrate.api.nvidia.com/v1")
    assert is_nvidia_endpoint("https://integrate.api.nvidia.com/v1/")
    assert is_nvidia_endpoint("https://ai.api.nvidia.com/v1")
    assert not is_nvidia_endpoint("https://api.openai.com/v1")
    assert not is_nvidia_endpoint("")