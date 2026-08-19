"""Integration tests for the built-in Fetch MCP server.

A local HTTP server is started in a background thread and the fetch server
(subprocess) is driven against it through MCPClient on a SelectorEventLoop,
mirroring how ``src/app.py`` wires MCP.
"""

import asyncio
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src.mcp_client import MCPClient


def _loop():
    return asyncio.SelectorEventLoop()


def _run(coro):
    loop = _loop()
    try:
        return loop.run_until_complete(asyncio.wait_for(coro, timeout=30))
    finally:
        try:
            loop.run_until_complete(
                asyncio.wait_for(_shutdown_loop(loop), timeout=5)
            )
        except Exception:
            pass
        loop.close()


async def _shutdown_loop(loop):
    tasks = [t for t in asyncio.all_tasks(loop) if t is not asyncio.current_task(loop)]
    for t in tasks:
        t.cancel()
    if tasks:
        try:
            await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=5)
        except asyncio.TimeoutError:
            pass


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        body = b"hello from local server"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("X-Probe", "probe-value")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("X-Probe", "probe-value")
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = self.rfile.read(length)
        try:
            echo = json.dumps(json.loads(payload))
        except (ValueError, UnicodeDecodeError):
            echo = repr(payload)
        body = echo.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _start_server() -> tuple[ThreadingHTTPServer, threading.Thread]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _config(tmp_path: Path) -> dict:
    return {
        "command": sys.executable,
        "args": ["-m", "src.mcp_servers.fetch_server"],
        "env": {},
    }


def _text(res) -> str:
    return " ".join(
        b.text for b in res.content if getattr(b, "type", "") == "text"
    )


async def _with_client(tmp_path: Path, fn):
    client = MCPClient(config_path=str(tmp_path / "cfg.json"))
    try:
        ok = await client.connect_server("fetch", _config(tmp_path))
        assert ok is True
        assert [t["name"] for t in client.get_all_tools()] == [
            "fetch_get",
            "fetch_post",
            "fetch_headers",
        ]
        return await fn(client)
    finally:
        await client.disconnect_all()


def test_fetch_get_returns_body(tmp_path: Path):
    server, thread = _start_server()
    port = server.server_address[1]

    async def scenario(client):
        res = await client.call_tool(
            "fetch", "fetch_get", {"url": f"http://127.0.0.1:{port}/"}
        )
        assert not getattr(res, "is_error", True), _text(res)
        out = _text(res)
        assert "HTTP 200" in out
        assert "hello from local server" in out

    try:
        _run(_with_client(tmp_path, scenario))
    finally:
        server.shutdown()
        server.server_close()


def test_fetch_post_echoes_json(tmp_path: Path):
    server, thread = _start_server()
    port = server.server_address[1]

    async def scenario(client):
        res = await client.call_tool(
            "fetch",
            "fetch_post",
            {"url": f"http://127.0.0.1:{port}/", "data": {"a": 1}},
        )
        assert not getattr(res, "is_error", True), _text(res)
        out = _text(res)
        assert "HTTP 200" in out
        assert '"a": 1' in out.replace(" ", "").replace('"a":1', '"a": 1')

    try:
        _run(_with_client(tmp_path, scenario))
    finally:
        server.shutdown()
        server.server_close()


def test_fetch_headers(tmp_path: Path):
    server, thread = _start_server()
    port = server.server_address[1]

    async def scenario(client):
        res = await client.call_tool(
            "fetch", "fetch_headers", {"url": f"http://127.0.0.1:{port}/"}
        )
        assert not getattr(res, "is_error", True), _text(res)
        assert "x-probe: probe-value" in _text(res)

    try:
        _run(_with_client(tmp_path, scenario))
    finally:
        server.shutdown()
        server.server_close()


def test_fetch_rejects_non_http_scheme(tmp_path: Path):
    server, thread = _start_server()
    try:
        async def scenario(client):
            res = await client.call_tool(
                "fetch", "fetch_get", {"url": "file:///C:/Windows/win.ini"}
            )
            assert getattr(res, "is_error", True)
            assert "http:// and https://" in _text(res)

        _run(_with_client(tmp_path, scenario))
    finally:
        server.shutdown()
        server.server_close()


def test_fetch_requires_url(tmp_path: Path):
    server, thread = _start_server()
    try:
        async def scenario(client):
            res = await client.call_tool("fetch", "fetch_get", {})
            assert getattr(res, "is_error", True)
            assert "required" in _text(res)

        _run(_with_client(tmp_path, scenario))
    finally:
        server.shutdown()
        server.server_close()


def test_fetch_connection_error(tmp_path: Path):
    server, thread = _start_server()
    # A port that nothing is listening on (bind then close to grab a free one).
    probe = __import__("socket").socket()
    probe.bind(("127.0.0.1", 0))
    dead_port = probe.getsockname()[1]
    probe.close()

    try:
        async def scenario(client):
            res = await client.call_tool(
                "fetch", "fetch_get", {"url": f"http://127.0.0.1:{dead_port}/"}
            )
            assert getattr(res, "is_error", True)
            assert "request failed" in _text(res)

        _run(_with_client(tmp_path, scenario))
    finally:
        server.shutdown()
        server.server_close()
