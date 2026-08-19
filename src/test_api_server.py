"""Tests for the headless HTTP/WebSocket API server (src/api_server.py)."""

import base64
import http.client
import json
import socket
import struct
import threading

import pytest

from src.api_server import (
    AgentAPIServer,
    WebSocketConnection,
    WebSocketError,
    _encode_frame,
    _ws_accept_key,
    build_parser,
    main,
)
from src.plugins import PluginManager

ECHO_PLUGIN = '''\
PLUGIN_NAME = "echo"
PLUGIN_VERSION = "1.0.0"
PLUGIN_DESCRIPTION = "Echo text back."

def echo(text):
    return "You said: " + text

TOOLS = [
    {
        "name": "echo",
        "description": "Echo the given text back verbatim.",
        "parameters": {"text": {"type": "string", "description": "Text to echo."}},
        "function": echo,
    },
]
'''


class FakeModel:
    """Canned non-streaming responses (the agent's streaming path accepts a
    plain dict and reads choices[0].message.content)."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def create_chat_completion(self, **kwargs):
        self.calls += 1
        return self._responses.pop(0)


class StaticModel:
    def __init__(self, answer):
        self.answer = answer
        self.calls = 0

    def create_chat_completion(self, **kwargs):
        self.calls += 1
        return {"choices": [{"message": {"content": self.answer}}]}


class _RunningServer:
    def __init__(self, server):
        self.server = server
        self.thread = threading.Thread(target=server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()


def start_server(
    tmp_path,
    model_factory=None,
    plugin_text=ECHO_PLUGIN,
    model_config=None,
):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    plugin_manager = None
    if plugin_text is not None:
        pdir = tmp_path / "plugins"
        pdir.mkdir(exist_ok=True)
        (pdir / "echo_plugin.py").write_text(plugin_text, encoding="utf-8")
        plugin_manager = PluginManager(pdir)
    server = AgentAPIServer(
        port=0,
        workspace=str(ws),
        plugin_manager=plugin_manager,
        model_config=model_config,
        model_factory=model_factory,
        quiet=True,
    )
    return _RunningServer(server), server


def _request(server: AgentAPIServer, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection(server.host, server.port, timeout=15)
    conn.request(method, path, body=body, headers=headers or {})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, data


def _post_chat(server, payload):
    return _request(
        server,
        "POST",
        "/v1/chat",
        body=json.dumps(payload),
        headers={"Content-Type": "application/json"},
    )


# --- WebSocket helpers -----------------------------------------------------


def _ws_read_exact(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise WebSocketError("closed")
        buf += chunk
    return buf


def _ws_send_text(sock, text):
    payload = text.encode("utf-8")
    mask = b"\x01\x02\x03\x04"
    header = bytearray([0x81])
    n = len(payload)
    if n < 126:
        header.append(0x80 | n)
    elif n < 65536:
        header.append(0x80 | 126)
        header += struct.pack(">H", n)
    else:
        header.append(0x80 | 127)
        header += struct.pack(">Q", n)
    header += mask
    masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    sock.sendall(bytes(header) + masked)


def _ws_recv_frame(sock):
    header = _ws_read_exact(sock, 2)
    opcode = header[0] & 0x0F
    length = header[1] & 0x7F
    if length == 126:
        length = struct.unpack(">H", _ws_read_exact(sock, 2))[0]
    elif length == 127:
        length = struct.unpack(">Q", _ws_read_exact(sock, 8))[0]
    return opcode, _ws_read_exact(sock, length)


def _ws_handshake(host, port):
    sock = socket.create_connection((host, port), timeout=15)
    key = base64.b64encode(b"abcdefghijklmnop").decode("ascii")
    request = (
        f"GET /ws HTTP/1.1\r\nHost: {host}:{port}\r\n"
        "Upgrade: websocket\r\nConnection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
    )
    sock.sendall(request.encode("ascii"))
    response = b""
    while b"\r\n\r\n" not in response:
        response += sock.recv(4096)
    return sock, response


def _ws_chat(host, port, request):
    sock, response = _ws_handshake(host, port)
    assert response.split(b"\r\n", 1)[0] == b"HTTP/1.1 101 Switching Protocols"
    _ws_send_text(sock, json.dumps(request))
    events = []
    while True:
        opcode, payload = _ws_recv_frame(sock)
        if opcode == 0x8:
            break
        event = json.loads(payload.decode("utf-8"))
        events.append(event)
        if event.get("type") in ("done", "error"):
            break
    sock.close()
    return events


# --- unit tests ------------------------------------------------------------


def test_ws_accept_key_is_rfc6455_compliant():
    # Example from RFC 6455 section 1.3.
    assert _ws_accept_key("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="


def test_encode_frame_lengths():
    assert _encode_frame(0x1, b"") == bytes([0x81, 0x00])
    assert _encode_frame(0x1, b"a") == bytes([0x81, 0x01, 0x61])
    assert _encode_frame(0x1, b"x" * 126) == bytes([0x81, 126, 0x00, 0x7E]) + b"x" * 126
    big = _encode_frame(0x1, b"y" * 70000)
    assert big[0] == 0x81 and big[1] == 127
    assert len(big) == 2 + 8 + 70000


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.host == "127.0.0.1"
    assert args.port == 8765
    assert args.workspace == "."


def test_main_starts_server_with_local_model(monkeypatch, tmp_path):
    import src.api_server as mod

    captured = {}

    class FakeServer:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.base_url = "http://fake"

        def serve_forever(self):
            raise KeyboardInterrupt

        def shutdown(self):
            pass

    monkeypatch.setattr(mod, "AgentAPIServer", FakeServer)
    monkeypatch.setattr(
        "sys.argv",
        ["src.api_server", "--port", "9001", "--workspace", str(tmp_path), "--model", "x.gguf"],
    )
    main()
    assert captured["port"] == 9001
    assert captured["workspace"] == str(tmp_path)
    assert captured["model_config"] == {
        "provider": "local",
        "model_path": "x.gguf",
        "context_size": 4096,
        "gpu_layers": 0,
    }


def test_main_cloud_config(monkeypatch, tmp_path):
    import src.api_server as mod

    captured = {}

    class FakeServer:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.base_url = "http://fake"

        def serve_forever(self):
            raise KeyboardInterrupt

        def shutdown(self):
            pass

    monkeypatch.setattr(mod, "AgentAPIServer", FakeServer)
    monkeypatch.setattr(
        "sys.argv",
        [
            "src.api_server",
            "--provider",
            "cloud",
            "--base-url",
            "https://api.example.com/v1",
            "--api-key",
            "sk-test",
            "--cloud-model",
            "gpt-x",
        ],
    )
    main()
    assert captured["model_config"]["provider"] == "cloud"
    assert captured["model_config"]["base_url"] == "https://api.example.com/v1"
    assert captured["model_config"]["cloud_model"] == "gpt-x"


# --- HTTP endpoint tests ---------------------------------------------------


def test_health_endpoint(tmp_path):
    running, server = start_server(tmp_path, model_factory=lambda cfg: StaticModel("hi"))
    try:
        status, data = _request(server, "GET", "/health")
        assert status == 200
        body = json.loads(data)
        assert body["status"] == "ok"
        assert body["version"]
        assert "none" in body["model"]
        assert "read_file" in body["tools"]
        assert "echo" in body["tools"]
    finally:
        running.close()


def test_tools_endpoint_lists_builtin_and_plugin(tmp_path):
    running, server = start_server(tmp_path)
    try:
        status, data = _request(server, "GET", "/tools")
        assert status == 200
        tools = json.loads(data)["tools"]
        assert "list_files" in tools
        assert "git_commit" in tools
        assert "echo" in tools
    finally:
        running.close()


def test_chat_non_streaming_with_tool(tmp_path):
    responses = [
        {"choices": [{"message": {"content": '{"tool": "echo", "arguments": {"text": "hi"}}'}}]},
        {"choices": [{"message": {"content": "Echoed back: You said: hi"}}]},
    ]
    running, server = start_server(tmp_path, model_factory=lambda cfg: FakeModel(responses))
    try:
        status, data = _post_chat(server, {"prompt": "echo hi"})
        assert status == 200
        body = json.loads(data)
        assert "You said: hi" in body["answer"]
        tool_steps = [s for s in body["steps"] if s["type"] == "tool"]
        assert tool_steps and tool_steps[0]["tool"] == "echo"
        assert tool_steps[0]["ok"] is True
        assert "You said: hi" in tool_steps[0]["result"]
    finally:
        running.close()


def test_chat_non_streaming_workspace_override(tmp_path):
    other = tmp_path / "other"
    other.mkdir()

    responses = [
        {
            "choices": [
                {
                    "message": {
                        "content": '{"tool": "write_file", "arguments": {"path": "made.txt", "content": "x"}}'
                    }
                }
            ]
        },
        {"choices": [{"message": {"content": "done"}}]},
    ]
    running, server = start_server(tmp_path, model_factory=lambda cfg: FakeModel(responses))
    try:
        status, data = _post_chat(server, {"prompt": "write a file", "workspace": str(other)})
        assert status == 200
        assert (other / "made.txt").read_text(encoding="utf-8") == "x"
    finally:
        running.close()


def test_chat_stream_sse(tmp_path):
    responses = [
        {"choices": [{"message": {"content": '{"tool": "echo", "arguments": {"text": "hi"}}'}}]},
        {"choices": [{"message": {"content": "Echoed back: You said: hi"}}]},
    ]
    running, server = start_server(tmp_path, model_factory=lambda cfg: FakeModel(responses))
    try:
        status, data = _post_chat(server, {"prompt": "echo hi", "stream": True})
        assert status == 200
        events = [
            json.loads(line[6:])
            for line in data.decode("utf-8").splitlines()
            if line.startswith("data: ")
        ]
        types = [e["type"] for e in events]
        assert "token" in types or "step" in types
        assert "tool" in types
        done = [e for e in events if e["type"] == "done"][0]
        assert "You said: hi" in done["answer"]
    finally:
        running.close()


def test_chat_requires_prompt(tmp_path):
    running, server = start_server(tmp_path, plugin_text=None)
    try:
        status, data = _post_chat(server, {})
        assert status == 400
        assert "prompt" in json.loads(data)["error"]
    finally:
        running.close()


def test_chat_rejects_invalid_json(tmp_path):
    running, server = start_server(tmp_path, plugin_text=None)
    try:
        status, data = _request(
            server,
            "POST",
            "/v1/chat",
            body=b"{not json",
            headers={"Content-Type": "application/json"},
        )
        assert status == 400
    finally:
        running.close()


def test_chat_error_when_no_model_configured(tmp_path):
    running, server = start_server(tmp_path, model_factory=None, plugin_text=None)
    try:
        status, data = _post_chat(server, {"prompt": "hi"})
        assert status == 500
        assert "model" in json.loads(data)["error"].lower()
    finally:
        running.close()


def test_model_factory_failure_surfaces_error(tmp_path):
    def factory(cfg):
        raise RuntimeError("model load failed")

    running, server = start_server(tmp_path, model_factory=factory)
    try:
        status, data = _post_chat(server, {"prompt": "hi"})
        assert status == 500
        assert "model load failed" in json.loads(data)["error"]
    finally:
        running.close()


def test_model_cache_reuses_instances(tmp_path):
    built = []

    def factory(cfg):
        model = StaticModel("cached answer")
        built.append(model)
        return model

    running, server = start_server(tmp_path, model_factory=factory)
    try:
        status, data = _post_chat(server, {"prompt": "hi"})
        assert status == 200
        status2, data2 = _post_chat(server, {"prompt": "hi again"})
        assert status2 == 200
        assert json.loads(data2)["answer"] == "cached answer"
        assert len(built) == 1
    finally:
        running.close()


def test_unknown_path_is_404(tmp_path):
    running, server = start_server(tmp_path)
    try:
        status, _ = _request(server, "GET", "/nope")
        assert status == 404
    finally:
        running.close()


# --- WebSocket endpoint tests ----------------------------------------------


def test_ws_requires_upgrade_header(tmp_path):
    running, server = start_server(tmp_path)
    try:
        status, data = _request(server, "GET", "/ws")
        assert status == 426
        assert "websocket" in json.loads(data)["error"]
    finally:
        running.close()


def test_ws_streams_events_and_answer(tmp_path):
    responses = [
        {"choices": [{"message": {"content": '{"tool": "echo", "arguments": {"text": "hi"}}'}}]},
        {"choices": [{"message": {"content": "Echoed back: You said: hi"}}]},
    ]
    running, server = start_server(tmp_path, model_factory=lambda cfg: FakeModel(responses))
    try:
        events = _ws_chat(server.host, server.port, {"prompt": "echo hi"})
        types = [e["type"] for e in events]
        assert "tool" in types
        assert "done" in types
        done = [e for e in events if e["type"] == "done"][0]
        assert "You said: hi" in done["answer"]
    finally:
        running.close()


def test_ws_rejects_invalid_request(tmp_path):
    running, server = start_server(tmp_path, plugin_text=None)
    try:
        events = _ws_chat(server.host, server.port, "not-json")
        assert events[-1]["type"] == "error"
    finally:
        running.close()


def test_ws_missing_prompt(tmp_path):
    running, server = start_server(tmp_path, plugin_text=None)
    try:
        events = _ws_chat(server.host, server.port, {})
        assert events[-1]["type"] == "error"
        assert "prompt" in events[-1]["message"]
    finally:
        running.close()


def test_websocket_connection_ping_pong_and_close():
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]

    def server_side():
        conn_sock, _ = listener.accept()
        key = "dGhlIHNhbXBsZSBub25jZQ=="
        conn = WebSocketConnection.accept(conn_sock, key)
        try:
            text = conn.receive_text()
            conn.send_text("pong:" + text)
        finally:
            conn.close()

    thread = threading.Thread(target=server_side, daemon=True)
    thread.start()

    client, _ = _ws_handshake("127.0.0.1", port)
    _ws_send_text(client, "hello")
    opcode, payload = _ws_recv_frame(client)
    assert opcode == 0x1
    assert payload == b"pong:hello"
    _ws_send_text(client, "bye")
    # A close frame from the server after the client's close is acceptable.
    client.close()
    listener.close()
    thread.join(timeout=5)


def test_websocket_close_raises_error():
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]

    def server_side():
        conn_sock, _ = listener.accept()
        conn = WebSocketConnection.accept(conn_sock, "dGhlIHNhbXBsZSBub25jZQ==")
        try:
            with pytest.raises(WebSocketError):
                conn.receive_text()
        finally:
            conn.close()

    thread = threading.Thread(target=server_side, daemon=True)
    thread.start()

    client, _ = _ws_handshake("127.0.0.1", port)
    # Send a masked close frame.
    payload = struct.pack(">H", 1000) + b"bye"
    mask = b"\x0a\x0b\x0c\x0d"
    header = bytearray([0x88, 0x80 | len(payload)])
    header += mask
    header += bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    client.sendall(bytes(header))
    client.close()
    thread.join(timeout=5)
    listener.close()
