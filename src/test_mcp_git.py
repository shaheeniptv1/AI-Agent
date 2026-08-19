"""Integration tests for the built-in Git MCP server.

The server runs as a subprocess inside a freshly created git repository and
is driven through MCPClient on a SelectorEventLoop, mirroring how
``src/app.py`` wires MCP.
"""

import asyncio
import subprocess
import sys
from pathlib import Path

import pytest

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


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {args}: {proc.stderr or proc.stdout}")
    return proc.stdout.strip()


def _init_repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "Test User")
    (tmp_path / "a.txt").write_text("one\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("two\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "initial commit")
    return tmp_path


def _config(tmp_path: Path) -> dict:
    return {
        "command": sys.executable,
        "args": ["-m", "src.mcp_servers.git_server"],
        "env": {"AGENT_WORKSPACE": str(tmp_path)},
    }


def _text(res) -> str:
    return " ".join(
        b.text for b in res.content if getattr(b, "type", "") == "text"
    )


async def _connect(client: MCPClient, tmp_path: Path) -> None:
    ok = await client.connect_server("git", _config(tmp_path))
    assert ok is True
    assert [t["name"] for t in client.get_all_tools()] == [
        "git_status",
        "git_diff",
        "git_log",
        "git_branch",
        "git_checkout",
        "git_add",
        "git_commit",
    ]


async def _with_client(tmp_path: Path, fn):
    """Connect, run ``fn(client)``, and always disconnect (no leaked child)."""
    client = MCPClient(config_path=str(tmp_path / "cfg.json"))
    try:
        await _connect(client, tmp_path)
        return await fn(client)
    finally:
        await client.disconnect_all()


def test_git_status_and_log(tmp_path: Path):
    _init_repo(tmp_path)

    async def scenario(client):
        res = await client.call_tool("git", "git_status", {})
        assert not getattr(res, "is_error", True)
        assert "(clean working tree)" in _text(res)
        res = await client.call_tool("git", "git_log", {"limit": 5})
        assert "initial commit" in _text(res)

    _run(_with_client(tmp_path, scenario))


def test_git_diff_detects_changes(tmp_path: Path):
    repo = _init_repo(tmp_path)
    (repo / "a.txt").write_text("one\nchanged\n", encoding="utf-8")

    async def scenario(client):
        res = await client.call_tool("git", "git_diff", {})
        assert not getattr(res, "is_error", True)
        assert "+changed" in _text(res)
        res = await client.call_tool("git", "git_diff", {"path": "sub/b.txt"})
        assert "no changes" in _text(res)

    _run(_with_client(tmp_path, scenario))


def test_git_commit_roundtrip(tmp_path: Path):
    repo = _init_repo(tmp_path)
    (repo / "c.txt").write_text("new\n", encoding="utf-8")

    async def scenario(client):
        res = await client.call_tool(
            "git", "git_commit", {"message": "add c.txt"}
        )
        assert not getattr(res, "is_error", True), _text(res)
        res = await client.call_tool("git", "git_status", {})
        assert "(clean working tree)" in _text(res)

    _run(_with_client(tmp_path, scenario))
    log = _git(repo, "log", "--oneline", "-1")
    assert "add c.txt" in log


def test_git_checkout_and_branch(tmp_path: Path):
    _init_repo(tmp_path)

    async def scenario(client):
        res = await client.call_tool(
            "git", "git_checkout", {"branch": "feature", "create": True}
        )
        assert not getattr(res, "is_error", True), _text(res)
        res = await client.call_tool("git", "git_branch", {})
        assert "* feature" in _text(res)
        assert "master" in _text(res) or "main" in _text(res)

    _run(_with_client(tmp_path, scenario))


def test_git_add_stages_specific_path(tmp_path: Path):
    repo = _init_repo(tmp_path)
    (repo / "a.txt").write_text("changed\n", encoding="utf-8")
    (repo / "b.txt").write_text("untracked\n", encoding="utf-8")

    async def scenario(client):
        res = await client.call_tool("git", "git_add", {"path": "b.txt"})
        assert not getattr(res, "is_error", True), _text(res)

    _run(_with_client(tmp_path, scenario))
    staged = _git(repo, "diff", "--staged", "--name-only")
    assert "b.txt" in staged
    assert "a.txt" not in staged


def test_git_commit_requires_message(tmp_path: Path):
    _init_repo(tmp_path)

    async def scenario(client):
        res = await client.call_tool("git", "git_commit", {"message": ""})
        assert getattr(res, "is_error", True)
        assert "required" in _text(res)

    _run(_with_client(tmp_path, scenario))


def test_git_not_a_repo_returns_error(tmp_path: Path):
    # A .git gitfile pointing nowhere makes git stop its upward repository
    # discovery here and fail, instead of finding a parent repo.
    (tmp_path / ".git").write_text(
        "gitdir: /nonexistent/path\n", encoding="utf-8"
    )

    async def scenario(client):
        res = await client.call_tool("git", "git_status", {})
        assert getattr(res, "is_error", True)

    _run(_with_client(tmp_path, scenario))


@pytest.mark.skipif(
    subprocess.run(["git", "--version"], capture_output=True).returncode != 0,
    reason="git not installed",
)
def test_git_is_available():
    assert True
