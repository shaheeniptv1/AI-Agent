"""Tests for MCP server health monitoring and auto-reconnect."""

import asyncio
import sys
import tempfile
from pathlib import Path

from src.mcp_client import MCPClient


def _run(coro):
    loop = asyncio.SelectorEventLoop()
    try:
        return loop.run_until_complete(asyncio.wait_for(coro, timeout=30))
    finally:
        loop.close()


class HealthySession:
    def __init__(self):
        self.calls = 0
        self.pings = 0

    async def call_tool(self, name, args, read_timeout_seconds=None):
        self.calls += 1
        return {"ok": True, "name": name}

    async def send_ping(self):
        self.pings += 1
        return {}


class DeadSession:
    async def call_tool(self, name, args, read_timeout_seconds=None):
        raise ConnectionError("connection closed")

    async def send_ping(self):
        raise ConnectionError("connection closed")


class OnceBrokenSession:
    """Fails the first call/ping, then behaves like a healthy session."""

    def __init__(self):
        self.calls = 0
        self.pings = 0

    async def call_tool(self, name, args, read_timeout_seconds=None):
        self.calls += 1
        if self.calls == 1:
            raise BrokenResourceError("pipe broken")
        return {"ok": True}

    async def send_ping(self):
        self.pings += 1
        return {}


class BrokenResourceError(Exception):
    """Stand-in for anyio.BrokenResourceError."""


def _client_with(fake_session, tool_map=None):
    client = MCPClient(config_path=str(Path(tempfile.mkdtemp()) / "cfg.json"))
    client.sessions["srv"] = fake_session
    client._server_configs["srv"] = {"command": "python", "args": [], "env": {}}
    client._tools_cache = tool_map or {"srv": [{"name": "read_file"}]}
    return client


def test_ping_records_latency_and_clears_error():
    client = _client_with(HealthySession())
    client._last_errors["srv"] = "stale"

    async def scenario():
        ms = await client.ping_server("srv")
        assert ms is not None and ms >= 0
        health = client.get_health()
        assert health[0]["connected"] is True
        assert health[0]["last_ping_ms"] is not None
        assert health[0]["last_error"] is None

    _run(scenario())


def test_ping_dead_session_records_error():
    client = _client_with(DeadSession())

    async def scenario():
        assert await client.ping_server("srv") is None
        health = client.get_health()
        assert health[0]["last_error"] is not None
        assert "connection closed" in health[0]["last_error"]

    _run(scenario())


def test_ping_missing_session():
    client = _client_with(HealthySession())
    del client.sessions["srv"]

    async def scenario():
        assert await client.ping_server("srv") is None
        assert client.get_health()[0]["last_error"] == "not connected"

    _run(scenario())


def test_call_tool_records_latency():
    client = _client_with(HealthySession())

    async def scenario():
        result = await client.call_tool("srv", "read_file", {"path": "a"})
        assert result["ok"]
        assert client.get_health()[0]["last_ping_ms"] is not None

    _run(scenario())


def test_call_tool_auto_reconnects_and_retries():
    client = _client_with(OnceBrokenSession())
    healthy = HealthySession()

    async def fake_disconnect(name):
        client.sessions.pop(name, None)

    async def fake_connect(name, config):
        client.sessions[name] = healthy
        return True

    client.disconnect_server = fake_disconnect
    client.connect_server = fake_connect

    async def scenario():
        result = await client.call_tool("srv", "read_file", {"path": "a"})
        assert result["ok"]
        # The broken session saw its first (failed) call; the healthy session
        # served the retry after the automatic reconnect.
        assert healthy.calls == 1
        health = client.get_health()
        assert health[0]["connected"] is True
        assert health[0]["last_error"] is None

    _run(scenario())


def test_call_tool_no_config_does_not_reconnect():
    client = _client_with(DeadSession())
    client._server_configs.pop("srv")

    async def scenario():
        try:
            await client.call_tool("srv", "read_file", {"path": "a"})
        except ConnectionError:
            pass
        else:
            raise AssertionError("expected ConnectionError")

    _run(scenario())


def test_call_tool_reconnect_failure_raises_original():
    client = _client_with(DeadSession())
    reconnect_calls = []

    async def fake_disconnect(name):
        client.sessions.pop(name, None)

    async def fake_connect(name, config):
        reconnect_calls.append(name)
        return False

    client.disconnect_server = fake_disconnect
    client.connect_server = fake_connect

    async def scenario():
        try:
            await client.call_tool("srv", "read_file", {"path": "a"})
        except ConnectionError:
            pass
        else:
            raise AssertionError("expected ConnectionError")
        assert reconnect_calls == ["srv"]

    _run(scenario())


def test_tool_error_result_does_not_reconnect():
    class ErrorResultSession:
        async def call_tool(self, name, args, read_timeout_seconds=None):
            return {"is_error": True, "content": "boom"}

    client = _client_with(ErrorResultSession())

    async def scenario():
        result = await client.call_tool("srv", "read_file", {"path": "a"})
        assert result["is_error"] is True
        # Still connected: no reconnect happened for an is_error result.
        assert client.sessions["srv"] is not None

    _run(scenario())


def test_reconnect_server_uses_saved_config(tmp_path):
    client = MCPClient(config_path=str(tmp_path / "cfg.json"))
    client._server_configs["srv"] = {"command": "python", "args": [], "env": {}}
    client.sessions["srv"] = DeadSession()
    calls = []

    async def fake_disconnect(name):
        calls.append(("disconnect", name))
        client.sessions.pop(name, None)

    async def fake_connect(name, config):
        calls.append(("connect", name, config))
        client.sessions[name] = HealthySession()
        return True

    client.disconnect_server = fake_disconnect
    client.connect_server = fake_connect

    async def scenario():
        assert await client.reconnect_server("srv") is True
        assert calls == [
            ("disconnect", "srv"),
            ("connect", "srv", {"command": "python", "args": [], "env": {}}),
        ]

    _run(scenario())


def test_reconnect_server_without_config():
    client = MCPClient(config_path=str(Path(tempfile.mkdtemp()) / "cfg.json"))

    async def scenario():
        assert await client.reconnect_server("nope") is False

    _run(scenario())


def test_health_lists_configured_servers():
    client = MCPClient(config_path=str(Path(tempfile.mkdtemp()) / "cfg.json"))
    client._server_configs["a"] = {}
    client._server_configs["b"] = {}
    client.sessions["a"] = HealthySession()
    health = {h["server"]: h for h in client.get_health()}
    assert health["a"]["connected"] is True
    assert health["b"]["connected"] is False


def test_real_fs_server_ping(tmp_path):
    """Integration: ping the built-in filesystem server over stdio."""
    (tmp_path / "hello.txt").write_text("hi", encoding="utf-8")

    async def scenario():
        client = MCPClient(config_path=str(tmp_path / "cfg.json"))
        ok = await client.connect_server(
            "fs",
            {
                "command": sys.executable,
                "args": ["-m", "src.mcp_servers.fs_server"],
                "env": {"AGENT_WORKSPACE": str(tmp_path)},
            },
        )
        assert ok
        ms = await client.ping_server("fs")
        assert ms is not None and ms >= 0
        result = await client.call_tool("fs", "fs_list", {"path": "."})
        assert "hello.txt" in str(result)
        health = {h["server"]: h for h in client.get_health()}
        assert health["fs"]["connected"] is True
        assert health["fs"]["last_error"] is None
        await client.disconnect_all()

    _run(scenario())
