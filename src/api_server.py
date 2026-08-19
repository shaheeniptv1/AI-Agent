"""Headless HTTP/WebSocket API server for the coding agent.

Run standalone (no GUI required):

    python -m src.api_server --workspace ./workspace --model path/to/model.gguf

or programmatically:

    server = AgentAPIServer(host="127.0.0.1", port=8765, workspace=".",
                            model_config={"model_path": "model.gguf"})
    server.serve_forever()   # blocks
    ...
    server.shutdown()

Endpoints
---------
``GET  /health``        Server status, version, and model description.
``GET  /tools``         Informational list of available tool names.
``POST /v1/chat``       Run the agent on a task. JSON in, JSON out; set
                        ``"stream": true`` for Server-Sent Events.
``GET  /ws``            WebSocket chat: send one JSON request message, receive
                        streaming JSON events (token/step/tool/done).

Request schema (``POST /v1/chat`` body or a WebSocket message):

    {
      "prompt": "string (required)",
      "workspace": "path (optional; defaults to the server workspace)",
      "history": [{"role": "user", "content": "..."}],
      "max_steps": 8,
      "temperature": 0.2,
      "model": {                    # optional; defaults to the server's config
        "provider": "local" | "cloud",
        "model_path": "...gguf",    # local
        "context_size": 4096,
        "gpu_layers": 0,
        "api_key": "...",           # cloud
        "base_url": "...",          # cloud
        "cloud_model": "..."        # cloud
      },
      "stream": false
    }

Non-streaming response: ``{"answer": "...", "steps": [...]}`` where each step
is a ``step`` or ``tool`` event. Streaming (SSE or WebSocket) events:

    {"type": "token", "text": "..."}
    {"type": "step",  "text": "..."}
    {"type": "tool",  "tool": "...", "arguments": {...}, "result": "...", "ok": true}
    {"type": "done",  "answer": "..."}
    {"type": "error", "message": "..."}

The server is pure standard-library: HTTP uses ``ThreadingHTTPServer`` and the
WebSocket endpoint implements the RFC 6455 framing directly over the socket, so
it runs on any environment that can run the agent itself. Models are cached per
configuration and serialized with a per-model lock (``llama.cpp`` is not
thread-safe).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import queue
import socket
import struct
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from src.cloud_model import CloudChatModel

try:
    from src.skills_manager import SkillsManager
except ImportError:  # pragma: no cover - skills are optional
    SkillsManager = None  # type: ignore[assignment,misc]

API_VERSION = "1.0.0"
SERVER_NAME = "AI-Agent API"
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

# Informational list of the built-in tools dispatched by LocalCodingAgent
# (see src/coding_agent.py `_execute_tool`). Plugin tools are appended live.
BUILTIN_TOOL_NAMES = [
    "list_files",
    "search_files",
    "grep_files",
    "read_file",
    "write_file",
    "replace_in_file",
    "run_command",
    "find_symbol",
    "find_symbols",
    "get_definition",
    "find_references",
    "get_file_symbols",
    "index_workspace",
    "get_imports",
    "get_callers",
    "get_callees",
    "get_dependency_graph",
    "find_tests",
    "typecheck",
    "detect_missing_imports",
    "add_import",
    "git_status",
    "git_diff",
    "git_log",
    "git_commit",
    "git_branch",
    "git_checkout_branch",
    "create_pr",
    "project_profile",
    "remember",
    "recall",
]


class WebSocketError(Exception):
    """A WebSocket connection ended or its framing was invalid."""


def _ws_accept_key(key: str) -> str:
    digest = hashlib.sha1((key + WS_GUID).encode("utf-8")).digest()
    return base64.b64encode(digest).decode("ascii")


def _encode_frame(opcode: int, payload: bytes) -> bytes:
    """Encode a server->client (unmasked) WebSocket frame."""
    b = bytearray()
    b.append(0x80 | opcode)  # FIN bit set, single-frame messages only
    n = len(payload)
    if n < 126:
        b.append(n)
    elif n < 65536:
        b.append(126)
        b += struct.pack(">H", n)
    else:
        b.append(127)
        b += struct.pack(">Q", n)
    b += payload
    return bytes(b)


class WebSocketConnection:
    """Minimal server-side RFC 6455 connection over a raw socket."""

    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock
        self._closed = False

    @staticmethod
    def accept(sock: socket.socket, key: str) -> WebSocketConnection:
        response = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {_ws_accept_key(key)}\r\n"
            "\r\n"
        )
        sock.sendall(response.encode("ascii"))
        return WebSocketConnection(sock)

    def _read_exact(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise WebSocketError("connection closed while reading frame")
            buf += chunk
        return buf

    def _read_frame(self) -> tuple[bool, int, bytes]:
        header = self._read_exact(2)
        fin = bool(header[0] & 0x80)
        opcode = header[0] & 0x0F
        masked = bool(header[1] & 0x80)
        length = header[1] & 0x7F
        if length == 126:
            length = struct.unpack(">H", self._read_exact(2))[0]
        elif length == 127:
            length = struct.unpack(">Q", self._read_exact(8))[0]
        mask = self._read_exact(4) if masked else b""
        payload = self._read_exact(length)
        if masked:
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        return fin, opcode, payload

    def send_text(self, text: str) -> None:
        if self._closed:
            return
        self._sock.sendall(_encode_frame(0x1, text.encode("utf-8")))

    def receive_text(self) -> str:
        """Read one complete text message, handling ping/pong/close/fragments."""
        parts: list[bytes] = []
        while True:
            fin, opcode, payload = self._read_frame()
            if opcode == 0x8:  # close
                self._closed = True
                try:
                    self._sock.sendall(_encode_frame(0x8, payload[:2]))
                except OSError:
                    pass
                raise WebSocketError("connection closed by client")
            if opcode == 0x9:  # ping -> pong
                self._sock.sendall(_encode_frame(0xA, payload))
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode == 0x2:  # binary messages are ignored
                continue
            if opcode in (0x1, 0x0):  # text / continuation
                parts.append(payload)
                if fin:
                    return b"".join(parts).decode("utf-8")

    def close(self) -> None:
        if not self._closed:
            try:
                self._sock.sendall(_encode_frame(0x8, struct.pack(">H", 1000)))
            except OSError:
                pass
            self._closed = True
        try:
            self._sock.close()
        except OSError:
            pass


class ModelCache:
    """Thread-safe cache of loaded models keyed by configuration."""

    def __init__(self, model_factory: Callable[[dict[str, Any]], Any] | None = None) -> None:
        self._model_factory = model_factory
        self._models: dict[tuple, Any] = {}
        self._locks: dict[tuple, threading.Lock] = {}
        self._guard = threading.Lock()

    @staticmethod
    def key(config: dict[str, Any]) -> tuple:
        if config.get("provider") == "cloud":
            return (
                "cloud",
                str(config.get("base_url", "")),
                str(config.get("cloud_model", "")),
            )
        return (
            "local",
            str(config.get("model_path", "")),
            int(config.get("context_size", 4096)),
            int(config.get("gpu_layers", 0)),
        )

    def lock(self, config: dict[str, Any]) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(self.key(config), threading.Lock())

    def get_or_create(self, config: dict[str, Any]) -> Any:
        cache_key = self.key(config)
        with self._guard:
            cached = self._models.get(cache_key)
        if cached is not None:
            return cached
        factory = self._model_factory or self._create
        model = factory(dict(config))
        with self._guard:
            return self._models.setdefault(cache_key, model)

    @staticmethod
    def _create(config: dict[str, Any]) -> Any:
        if config.get("provider") == "cloud":
            return CloudChatModel(
                api_key=str(config.get("api_key", "")),
                base_url=str(config.get("base_url", "")),
                model=str(config.get("cloud_model", "")),
            )
        model_path = str(config.get("model_path", "")).strip()
        if not model_path:
            raise ValueError(
                "No model configured: pass --model path.gguf or a request 'model' config"
            )
        from llama_cpp import Llama

        return Llama(
            model_path=model_path,
            n_ctx=int(config.get("context_size", 4096)),
            n_gpu_layers=int(config.get("gpu_layers", 0)),
            verbose=False,
        )


class _BaseHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def api_server(self) -> AgentAPIServer:
        """The owning AgentAPIServer (BaseHTTPRequestHandler sets ``self.server``
        to the raw ThreadingHTTPServer, so we reach the API server through the
        ``api_server`` attribute attached at construction)."""
        return self.server.api_server

    def log_message(self, format: str, *args: Any) -> None:
        if not self.api_server.quiet:
            super().log_message(format, *args)

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/health":
            self._handle_health()
        elif path == "/tools":
            self._send_json(200, {"tools": self.api_server.tool_names()})
        elif path == "/ws":
            self._handle_ws()
        else:
            self._send_json(404, {"error": "not found"})

    def _handle_health(self) -> None:
        self._send_json(
            200,
            {
                "status": "ok",
                "name": SERVER_NAME,
                "version": API_VERSION,
                "model": self.api_server.describe_model(),
                "tools": self.api_server.tool_names(),
            },
        )

    def _handle_ws(self) -> None:
        if self.headers.get("Upgrade", "").lower() != "websocket":
            self._send_json(426, {"error": "websocket upgrade required"})
            return
        key = self.headers.get("Sec-WebSocket-Key", "")
        if not key:
            self._send_json(400, {"error": "missing Sec-WebSocket-Key"})
            return
        self.close_connection = True
        conn = WebSocketConnection.accept(self.connection, key)
        self.api_server.handle_ws(conn)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/v1/chat":
            self._send_json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            request = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._send_json(400, {"error": "invalid JSON body"})
            return
        if not isinstance(request, dict):
            self._send_json(400, {"error": "request body must be a JSON object"})
            return
        if not str(request.get("prompt", "")).strip():
            self._send_json(400, {"error": "missing required field: prompt"})
            return
        if request.get("stream"):
            self._handle_chat_stream(request)
        else:
            self._handle_chat_json(request)

    def _handle_chat_json(self, request: dict[str, Any]) -> None:
        events = list(self.api_server.chat_events(request))
        last = events[-1]
        if last["type"] == "error":
            self._send_json(500, {"error": last["message"]})
            return
        steps = [e for e in events if e["type"] in ("step", "tool")]
        self._send_json(200, {"answer": last.get("answer", ""), "steps": steps})

    def _handle_chat_stream(self, request: dict[str, Any]) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self.close_connection = True
        try:
            for event in self.api_server.chat_events(request):
                data = json.dumps(event, ensure_ascii=False).encode("utf-8")
                chunk = b"data: " + data + b"\n\n"
                self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
                self.wfile.flush()
        except Exception as exc:  # noqa: BLE001 - always terminate the stream
            try:
                payload = json.dumps(
                    {"type": "error", "message": str(exc)}, ensure_ascii=False
                ).encode("utf-8")
                chunk = b"data: " + payload + b"\n\n"
                self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
            except Exception:
                pass
        finally:
            try:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except Exception:
                pass


class AgentAPIServer:
    """A headless HTTP/WebSocket server exposing the coding agent.

    ``host``/``port`` select the bind address (``port=0`` picks a free port,
    available afterwards as ``self.port``). ``model_config`` is the default
    model used when a request does not supply its own ``model`` block.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        workspace: str | Path = ".",
        model_config: dict[str, Any] | None = None,
        plugin_manager: Any = None,
        skills_manager: Any = None,
        model_factory: Callable[[dict[str, Any]], Any] | None = None,
        quiet: bool = False,
    ) -> None:
        self.workspace = str(workspace)
        self.model_config = dict(model_config or {})
        self.plugin_manager = plugin_manager
        self.skills_manager = skills_manager
        self.quiet = quiet
        self._models = ModelCache(model_factory=model_factory)
        handler = type("_AgentHandler", (_BaseHandler,), {})
        self._httpd = ThreadingHTTPServer((host, port), handler)
        self._httpd.api_server = self
        self.host, self.port = self._httpd.server_address

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def shutdown(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def __enter__(self) -> AgentAPIServer:
        return self

    def __exit__(self, *exc: object) -> None:
        self.shutdown()

    def describe_model(self) -> str:
        cfg = self.model_config
        if cfg.get("provider") == "cloud":
            return f"cloud/{cfg.get('cloud_model', '')}"
        model_path = str(cfg.get("model_path", "")).strip()
        if model_path:
            return f"local/{Path(model_path).name}"
        return "none (configure --model or send a request 'model' block)"

    def tool_names(self) -> list[str]:
        names = list(BUILTIN_TOOL_NAMES)
        if self.plugin_manager is not None:
            try:
                names += [t.name for t in self.plugin_manager.tools]
            except Exception:  # noqa: BLE001 - a broken plugin must not kill /tools
                pass
        return names

    def _resolve(self, request: dict[str, Any]) -> tuple[dict[str, Any], str]:
        workspace = str(request.get("workspace") or self.workspace)
        request_model = request.get("model")
        override = request_model if isinstance(request_model, dict) else {}
        merged = dict(self.model_config)
        merged.update(override)
        return merged, workspace

    def chat_events(self, request: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Yield token/step/tool events and a final ``done``/``error`` event.

        The agent runs on a background thread (the model is blocking and must
        not run on the serving thread); events are funneled back through a
        queue, so this generator can stream while the agent works.
        """
        q: queue.Queue[dict[str, Any] | None] = queue.Queue()

        def pump() -> None:
            try:
                answer, _steps = self._run_agent(request, q)
                q.put({"type": "done", "answer": answer})
            except Exception as exc:  # noqa: BLE001 - surfaced as an error event
                q.put({"type": "error", "message": str(exc)})

        thread = threading.Thread(target=pump, name="api-agent", daemon=True)
        thread.start()
        while True:
            event = q.get()
            if event is None:
                break
            yield event
            if event.get("type") in ("done", "error"):
                break

    def _run_agent(
        self,
        request: dict[str, Any],
        events: queue.Queue[dict[str, Any] | None],
    ) -> tuple[str, list[dict[str, Any]]]:
        model_config, workspace = self._resolve(request)
        model = self._models.get_or_create(model_config)
        steps: list[dict[str, Any]] = []

        def on_token(token: str) -> None:
            events.put({"type": "token", "text": str(token)})

        def on_step(text: str) -> None:
            step = {"type": "step", "text": str(text)}
            events.put(step)
            steps.append(step)

        def on_tool_attempt(
            tool_name: str, args: Any, result: Any, attempt_index: int
        ) -> None:
            step = {
                "type": "tool",
                "tool": tool_name,
                "arguments": args if isinstance(args, dict) else {"args": str(args)},
                "result": getattr(result, "output", str(result)),
                "ok": bool(getattr(result, "ok", True)),
            }
            events.put(step)
            steps.append(step)

        from src.coding_agent import LocalCodingAgent

        agent = LocalCodingAgent(
            model,
            workspace,
            int(request.get("max_steps", 8)),
            float(request.get("temperature", 0.2)),
            skills_manager=self.skills_manager,
            plugin_manager=self.plugin_manager,
            context_window=int(model_config.get("context_size", 8192)),
        )
        lock = self._models.lock(model_config)
        with lock:
            answer = agent.run(
                str(request["prompt"]),
                history=request.get("history"),
                on_step=on_step,
                on_token=on_token,
                on_tool_attempt=on_tool_attempt,
            )
        return answer, steps

    def handle_ws(self, conn: WebSocketConnection) -> None:
        try:
            raw = conn.receive_text()
            request = json.loads(raw or "{}")
            if not isinstance(request, dict):
                conn.send_text(
                    json.dumps(
                        {"type": "error", "message": "request must be a JSON object"}
                    )
                )
                return
            if not str(request.get("prompt", "")).strip():
                conn.send_text(
                    json.dumps(
                        {"type": "error", "message": "missing required field: prompt"}
                    )
                )
                return
            for event in self.chat_events(request):
                conn.send_text(json.dumps(event, ensure_ascii=False))
        except WebSocketError:
            pass
        except Exception as exc:  # noqa: BLE001 - always answer on the socket
            try:
                conn.send_text(json.dumps({"type": "error", "message": str(exc)}))
            except Exception:
                pass
        finally:
            conn.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="src.api_server",
        description=f"{SERVER_NAME} - headless HTTP/WebSocket server",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address")
    parser.add_argument("--port", type=int, default=8765, help="Bind port")
    parser.add_argument("--workspace", default=".", help="Default workspace path")
    parser.add_argument(
        "--model", default=None, help="Path to a local .gguf model (local provider)"
    )
    parser.add_argument("--context-size", type=int, default=4096)
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument(
        "--provider",
        choices=["local", "cloud"],
        default=None,
        help="Force a provider; required for cloud without --base-url",
    )
    parser.add_argument("--base-url", default=None, help="Cloud endpoint base URL")
    parser.add_argument("--api-key", default=None, help="Cloud API key")
    parser.add_argument("--cloud-model", default=None, help="Cloud model name")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    model_config: dict[str, Any] = {}
    if args.provider == "cloud" or args.base_url or args.api_key or args.cloud_model:
        model_config = {
            "provider": "cloud",
            "base_url": args.base_url or "",
            "api_key": args.api_key or "",
            "cloud_model": args.cloud_model or "",
        }
    elif args.model:
        model_config = {
            "provider": "local",
            "model_path": args.model,
            "context_size": args.context_size,
            "gpu_layers": args.gpu_layers,
        }
    server = AgentAPIServer(
        host=args.host,
        port=args.port,
        workspace=args.workspace,
        model_config=model_config,
    )
    print(f"Listening on {server.base_url} (workspace: {server.workspace})")
    print("  GET  /health   GET  /tools   POST /v1/chat   WS /ws")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
