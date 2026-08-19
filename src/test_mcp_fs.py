"""Integration tests for the built-in filesystem MCP server.

The fs server runs as a subprocess and is driven through MCPClient on a
SelectorEventLoop, mirroring how ``src/app.py`` wires MCP (a Selector loop
keeps the mcp 2.0.0 stdio transport on its reliable Popen-backed path).
"""

import asyncio
import sys
from pathlib import Path

from src.mcp_client import MCPClient


def _loop():
    return asyncio.SelectorEventLoop()


def _run(coro):
    loop = _loop()
    try:
        return loop.run_until_complete(
            asyncio.wait_for(coro, timeout=30)
        )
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
    await asyncio.gather(*tasks, return_exceptions=True)


def _config(tmp_path: Path) -> dict:
    return {
        "command": sys.executable,
        "args": ["-m", "src.mcp_servers.fs_server"],
        "env": {"AGENT_WORKSPACE": str(tmp_path)},
    }


def _text(res) -> str:
    return " ".join(
        b.text for b in res.content if getattr(b, "type", "") == "text"
    )


async def _connect(client: MCPClient, tmp_path: Path) -> None:
    ok = await client.connect_server("fs", _config(tmp_path))
    assert ok is True
    assert [t["name"] for t in client.get_all_tools()] == [
        "fs_list",
        "fs_read",
        "fs_write",
    ]


def test_connect_list_tools_and_read(tmp_path: Path):
    (tmp_path / "hello.txt").write_text("hi there", encoding="utf-8")

    async def scenario():
        client = MCPClient(config_path=str(tmp_path / "cfg.json"))
        await _connect(client, tmp_path)
        res = await client.call_tool("fs", "fs_list", {"path": "."})
        assert "hello.txt" in _text(res)
        res = await client.call_tool("fs", "fs_read", {"path": "hello.txt"})
        assert _text(res) == "hi there"
        await client.disconnect_all()

    _run(scenario())


def test_fs_write_creates_file(tmp_path: Path):
    async def scenario():
        client = MCPClient(config_path=str(tmp_path / "cfg.json"))
        await _connect(client, tmp_path)
        res = await client.call_tool(
            "fs", "fs_write", {"path": "sub/out.txt", "content": "written!"}
        )
        assert not getattr(res, "is_error", False)
        assert (tmp_path / "sub" / "out.txt").read_text(encoding="utf-8") == "written!"
        await client.disconnect_all()

    _run(scenario())


def test_fs_escape_is_rejected(tmp_path: Path):
    async def scenario():
        client = MCPClient(config_path=str(tmp_path / "cfg.json"))
        await _connect(client, tmp_path)
        res = await client.call_tool("fs", "fs_read", {"path": "../escape.txt"})
        assert getattr(res, "is_error", True)
        assert "escapes" in _text(res)
        await client.disconnect_all()

    _run(scenario())


def test_fs_unknown_tool_returns_error(tmp_path: Path):
    async def scenario():
        client = MCPClient(config_path=str(tmp_path / "cfg.json"))
        await _connect(client, tmp_path)
        res = await client.call_tool("fs", "nope", {})
        assert getattr(res, "is_error", True)
        assert "Unknown tool" in _text(res)
        await client.disconnect_all()

    _run(scenario())


def test_full_sequence_on_one_connection(tmp_path: Path):
    (tmp_path / "hello.txt").write_text("hi there", encoding="utf-8")

    async def scenario():
        client = MCPClient(config_path=str(tmp_path / "cfg.json"))
        await _connect(client, tmp_path)
        calls = [
            ("fs_list", {"path": "."}),
            ("fs_read", {"path": "hello.txt"}),
            ("fs_write", {"path": "sub/out.txt", "content": "written!"}),
            ("fs_read", {"path": "sub/out.txt"}),
        ]
        for name, args in calls:
            res = await asyncio.wait_for(
                client.call_tool("fs", name, args), timeout=15
            )
            assert not getattr(res, "is_error", True), _text(res)
        assert (tmp_path / "sub" / "out.txt").read_text(encoding="utf-8") == "written!"
        await client.disconnect_all()

    _run(scenario())


def test_missing_workspace_env_falls_back_to_cwd(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "cwd.txt").write_text("from cwd", encoding="utf-8")
    repo_root = str(Path(__file__).resolve().parents[1])
    config = {
        "command": sys.executable,
        "args": ["-m", "src.mcp_servers.fs_server"],
        "env": {"PYTHONPATH": repo_root},
    }

    async def scenario():
        client = MCPClient(config_path=str(tmp_path / "cfg.json"))
        ok = await client.connect_server("fs", config)
        assert ok is True
        res = await client.call_tool("fs", "fs_list", {"path": "."})
        assert "cwd.txt" in _text(res)
        await client.disconnect_all()

    _run(scenario())


def test_client_call_tool_timeout_param(tmp_path: Path):
    async def scenario():
        client = MCPClient(config_path=str(tmp_path / "cfg.json"))
        await _connect(client, tmp_path)
        res = await client.call_tool(
            "fs", "fs_list", {"path": "."}, read_timeout_seconds=5
        )
        assert not getattr(res, "is_error", False)
        await client.disconnect_all()

    _run(scenario())
