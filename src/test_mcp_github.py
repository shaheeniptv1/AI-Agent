"""Integration tests for the built-in GitHub MCP server.

A fake GitHub API is served by a local HTTP server; the server under test is
pointed at it via ``GITHUB_API_URL`` with a fake ``GITHUB_TOKEN``. The
token-missing path is covered without any network access.
"""

import asyncio
import json
import sys
import threading
import urllib.parse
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


class _FakeGitHub(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, payload: dict, status: int = 200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if path.startswith("/repos/") and path.endswith("/issues"):
            self._send(
                [
                    {"number": 1, "state": "open", "title": "first issue"},
                    {"number": 2, "state": "closed", "title": "second issue"},
                ]
            )
        elif path.startswith("/repos/"):
            self._send(
                {
                    "full_name": "octo/demo",
                    "description": "a demo repo",
                    "stargazers_count": 42,
                    "language": "Python",
                    "default_branch": "main",
                    "open_issues_count": 3,
                }
            )
        elif path.startswith("/search/repositories"):
            self._send(
                {
                    "items": [
                        {
                            "full_name": "octo/result1",
                            "description": "first result",
                            "stargazers_count": 10,
                            "language": "Rust",
                            "default_branch": "main",
                            "open_issues_count": 0,
                        }
                    ]
                }
            )
        else:
            self._send({"message": "not found"}, status=404)

    def do_POST(self):
        body = self._read_body()
        if self.path.startswith("/repos/") and self.path.endswith("/issues"):
            self._send(
                {"number": 7, "title": body.get("title", "")}, status=201
            )
        elif self.path.startswith("/repos/") and self.path.endswith("/pulls"):
            self._send(
                {
                    "number": 12,
                    "title": body.get("title", ""),
                    "html_url": "https://github.com/octo/demo/pull/12",
                },
                status=201,
            )
        elif self.path.startswith("/gists"):
            self._send(
                {
                    "html_url": "https://gist.github.com/fake/1",
                    "files": body.get("files", {}),
                },
                status=201,
            )
        else:
            self._send({"message": "not found"}, status=404)


def _start_server() -> tuple[ThreadingHTTPServer, threading.Thread]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeGitHub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _config(tmp_path: Path, base_url: str, token: str | None = "test-token") -> dict:
    env = {"GITHUB_API_URL": base_url}
    if token is not None:
        env["GITHUB_TOKEN"] = token
    return {
        "command": sys.executable,
        "args": ["-m", "src.mcp_servers.github_server"],
        "env": env,
    }


def _text(res) -> str:
    return " ".join(
        b.text for b in res.content if getattr(b, "type", "") == "text"
    )


async def _with_client(tmp_path: Path, config: dict, fn):
    client = MCPClient(config_path=str(tmp_path / "cfg.json"))
    try:
        ok = await client.connect_server("github", config)
        assert ok is True
        assert [t["name"] for t in client.get_all_tools()] == [
            "github_repo_info",
            "github_list_issues",
            "github_create_issue",
            "github_search_repos",
            "github_create_gist",
            "github_create_pr",
        ]
        return await fn(client)
    finally:
        await client.disconnect_all()


def test_github_repo_info(tmp_path: Path):
    server, thread = _start_server()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    async def scenario(client):
        res = await client.call_tool(
            "github", "github_repo_info", {"owner": "octo", "repo": "demo"}
        )
        assert not getattr(res, "is_error", True), _text(res)
        out = _text(res)
        assert "octo/demo" in out
        assert "stars: 42" in out

    try:
        _run(_with_client(tmp_path, _config(tmp_path, base), scenario))
    finally:
        server.shutdown()
        server.server_close()


def test_github_list_issues(tmp_path: Path):
    server, thread = _start_server()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    async def scenario(client):
        res = await client.call_tool(
            "github",
            "github_list_issues",
            {"owner": "octo", "repo": "demo", "state": "open"},
        )
        assert not getattr(res, "is_error", True), _text(res)
        out = _text(res)
        assert "#1 [open] first issue" in out
        assert "#2 [closed] second issue" in out

    try:
        _run(_with_client(tmp_path, _config(tmp_path, base), scenario))
    finally:
        server.shutdown()
        server.server_close()


def test_github_create_issue(tmp_path: Path):
    server, thread = _start_server()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    async def scenario(client):
        res = await client.call_tool(
            "github",
            "github_create_issue",
            {"owner": "octo", "repo": "demo", "title": "bug: crash on boot"},
        )
        assert not getattr(res, "is_error", True), _text(res)
        assert "Created issue #7" in _text(res)

    try:
        _run(_with_client(tmp_path, _config(tmp_path, base), scenario))
    finally:
        server.shutdown()
        server.server_close()


def test_github_search_repos(tmp_path: Path):
    server, thread = _start_server()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    async def scenario(client):
        res = await client.call_tool(
            "github", "github_search_repos", {"query": "llama.cpp", "limit": 5}
        )
        assert not getattr(res, "is_error", True), _text(res)
        assert "octo/result1" in _text(res)

    try:
        _run(_with_client(tmp_path, _config(tmp_path, base), scenario))
    finally:
        server.shutdown()
        server.server_close()


def test_github_create_gist(tmp_path: Path):
    server, thread = _start_server()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    async def scenario(client):
        res = await client.call_tool(
            "github",
            "github_create_gist",
            {"files": {"a.txt": "hello", "b.txt": "world"}, "public": True},
        )
        assert not getattr(res, "is_error", True), _text(res)
        assert "gist.github.com/fake/1" in _text(res)
        assert "2 file(s)" in _text(res)

    try:
        _run(_with_client(tmp_path, _config(tmp_path, base), scenario))
    finally:
        server.shutdown()
        server.server_close()


def test_github_missing_token_errors(tmp_path: Path):
    server, thread = _start_server()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    async def scenario(client):
        res = await client.call_tool(
            "github", "github_repo_info", {"owner": "octo", "repo": "demo"}
        )
        assert getattr(res, "is_error", True)
        assert "GITHUB_TOKEN" in _text(res)

    try:
        _run(_with_client(tmp_path, _config(tmp_path, base, token=None), scenario))
    finally:
        server.shutdown()
        server.server_close()


def test_github_requires_args(tmp_path: Path):
    server, thread = _start_server()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    async def scenario(client):
        res = await client.call_tool("github", "github_repo_info", {})
        assert getattr(res, "is_error", True)
        assert "required" in _text(res)

    try:
        _run(_with_client(tmp_path, _config(tmp_path, base), scenario))
    finally:
        server.shutdown()
        server.server_close()


def test_github_create_pr(tmp_path: Path):
    server, thread = _start_server()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    async def scenario(client):
        res = await client.call_tool(
            "github",
            "github_create_pr",
            {
                "owner": "octo",
                "repo": "demo",
                "title": "Add parser",
                "head": "feature-x",
                "base": "main",
                "body": "Adds a parser.",
            },
        )
        assert not getattr(res, "is_error", True), _text(res)
        out = _text(res)
        assert "Created PR #12" in out
        assert "github.com/octo/demo/pull/12" in out

    try:
        _run(_with_client(tmp_path, _config(tmp_path, base), scenario))
    finally:
        server.shutdown()
        server.server_close()


def test_github_create_pr_requires_branches(tmp_path: Path):
    server, thread = _start_server()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    async def scenario(client):
        res = await client.call_tool(
            "github",
            "github_create_pr",
            {"owner": "octo", "repo": "demo", "title": "T", "head": "", "base": ""},
        )
        assert getattr(res, "is_error", True)
        assert "head" in _text(res)

    try:
        _run(_with_client(tmp_path, _config(tmp_path, base), scenario))
    finally:
        server.shutdown()
        server.server_close()
