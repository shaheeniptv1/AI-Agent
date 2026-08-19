"""Integration tests for the built-in SQLite MCP server.

The server runs as a subprocess and is driven through MCPClient on a
SelectorEventLoop, mirroring how ``src/app.py`` wires MCP.
"""

import asyncio
import sqlite3
import sys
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


def _config(tmp_path: Path) -> dict:
    return {
        "command": sys.executable,
        "args": ["-m", "src.mcp_servers.sqlite_server"],
        "env": {"AGENT_WORKSPACE": str(tmp_path)},
    }


def _text(res) -> str:
    return " ".join(
        b.text for b in res.content if getattr(b, "type", "") == "text"
    )


def _make_db(tmp_path: Path) -> Path:
    db = tmp_path / "app.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT)")
    conn.execute("INSERT INTO users (name) VALUES ('alice'), ('bob')")
    conn.commit()
    conn.close()
    return db


async def _with_client(tmp_path: Path, fn):
    client = MCPClient(config_path=str(tmp_path / "cfg.json"))
    try:
        ok = await client.connect_server("sqlite", _config(tmp_path))
        assert ok is True
        assert [t["name"] for t in client.get_all_tools()] == [
            "sqlite_tables",
            "sqlite_query",
            "sqlite_execute",
        ]
        return await fn(client)
    finally:
        await client.disconnect_all()


def test_sqlite_query_returns_rows(tmp_path: Path):
    _make_db(tmp_path)

    async def scenario(client):
        res = await client.call_tool(
            "sqlite", "sqlite_query", {"database": "app.db", "sql": "SELECT * FROM users ORDER BY id"}
        )
        assert not getattr(res, "is_error", True), _text(res)
        out = _text(res)
        assert "alice" in out
        assert "bob" in out

    _run(_with_client(tmp_path, scenario))


def test_sqlite_execute_creates_table_and_rows(tmp_path: Path):
    _make_db(tmp_path)

    async def scenario(client):
        res = await client.call_tool(
            "sqlite",
            "sqlite_execute",
            {"database": "app.db", "sql": "CREATE TABLE items (id INTEGER PRIMARY KEY, v TEXT)"},
        )
        assert not getattr(res, "is_error", True), _text(res)
        res = await client.call_tool(
            "sqlite",
            "sqlite_execute",
            {"database": "app.db", "sql": "INSERT INTO items (v) VALUES ('x'), ('y')"},
        )
        assert "2 row(s)" in _text(res)
        res = await client.call_tool(
            "sqlite", "sqlite_tables", {"database": "app.db"}
        )
        assert "table:items" in _text(res)

    _run(_with_client(tmp_path, scenario))


def test_sqlite_query_error_is_reported(tmp_path: Path):
    _make_db(tmp_path)

    async def scenario(client):
        res = await client.call_tool(
            "sqlite", "sqlite_query", {"database": "app.db", "sql": "SELECT * FROM nope"}
        )
        assert getattr(res, "is_error", True)
        assert "no such table" in _text(res).lower()

    _run(_with_client(tmp_path, scenario))


def test_sqlite_escape_is_rejected(tmp_path: Path):
    _make_db(tmp_path)

    async def scenario(client):
        res = await client.call_tool(
            "sqlite", "sqlite_query", {"database": "../secret.db", "sql": "SELECT 1"}
        )
        assert getattr(res, "is_error", True)
        assert "escapes" in _text(res)

    _run(_with_client(tmp_path, scenario))


def test_sqlite_rejects_transaction_statements(tmp_path: Path):
    _make_db(tmp_path)

    async def scenario(client):
        res = await client.call_tool(
            "sqlite", "sqlite_execute", {"database": "app.db", "sql": "BEGIN"}
        )
        assert getattr(res, "is_error", True)
        assert "not allowed" in _text(res)

    _run(_with_client(tmp_path, scenario))


def test_sqlite_requires_args(tmp_path: Path):
    _make_db(tmp_path)

    async def scenario(client):
        res = await client.call_tool("sqlite", "sqlite_query", {"database": "app.db"})
        assert getattr(res, "is_error", True)
        assert "required" in _text(res)

    _run(_with_client(tmp_path, scenario))
