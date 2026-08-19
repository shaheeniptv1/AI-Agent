from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import subprocess
import threading
import time
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, Dict, List, Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class MCPClient:
    """Manages connections to MCP servers and exposes their tools."""

    def __init__(self, config_path: str | Path = "mcp_servers.json"):
        self.config_path = Path(config_path)
        self.sessions: Dict[str, ClientSession] = {}
        self.server_processes: Dict[str, subprocess.Popen] = {}
        self._exit_stacks: Dict[str, AsyncExitStack] = {}
        self._tools_cache: Dict[str, List[Dict[str, Any]]] = {}
        self._server_configs: Dict[str, Dict[str, Any]] = {}
        self._ping_times: Dict[str, float] = {}
        self._last_errors: Dict[str, str] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread_id: int | None = None

    def load_config(self) -> Dict[str, Any]:
        """Load MCP server configuration."""
        if not self.config_path.exists():
            return {"servers": {}}
        try:
            return json.loads(self.config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {"servers": {}}

    def save_config(self, config: Dict[str, Any]) -> None:
        """Save MCP server configuration."""
        self.config_path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    async def connect_server(self, name: str, server_config: Dict[str, Any]) -> bool:
        """Connect to an MCP server.

        Sessions are kept alive on the event loop that calls this method; all
        later tool calls must run on that same loop (see ``call_tool_sync``).
        The stdio transport and session are entered via an ``AsyncExitStack``
        so the full context-manager teardown runs on disconnect. The manual
        ``__aenter__()`` form this used to rely on raced on Windows/Python 3.14
        and surfaced spurious "Connection closed" errors during initialize.
        """
        if name in self.sessions:
            await self.disconnect_server(name)

        # Remember the configuration so a dropped connection can be
        # re-established automatically (see ``reconnect_server``).
        self._server_configs[name] = dict(server_config)

        command = server_config.get("command")
        args = server_config.get("args", [])
        env = server_config.get("env", {})

        if not command:
            return False

        server_params = StdioServerParameters(
            command=command, args=args, env={**os.environ, **env}
        )

        # Remember which event loop owns these sessions so callers can run
        # tool calls on the same loop (sessions are loop-bound).
        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.get_running_loop()
            self._loop_thread_id = threading.get_ident()

        stack = AsyncExitStack()
        try:
            read, write = await stack.enter_async_context(stdio_client(server_params))
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()

            self.sessions[name] = session
            self._exit_stacks[name] = stack
            tools_result = await session.list_tools()
            self._tools_cache[name] = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    # mcp 1.x exposes inputSchema; mcp 2.0 renamed it to input_schema.
                    "input_schema": getattr(tool, "input_schema", None)
                    or getattr(tool, "inputSchema", None),
                }
                for tool in tools_result.tools
            ]
            return True
        except Exception:
            self.sessions.pop(name, None)
            self._exit_stacks.pop(name, None)
            self._tools_cache.pop(name, None)
            try:
                await stack.aclose()
            except Exception:
                pass
            return False

    async def disconnect_server(self, name: str) -> None:
        """Disconnect from an MCP server."""
        self.sessions.pop(name, None)
        self._tools_cache.pop(name, None)
        self._last_errors.pop(name, None)
        stack = self._exit_stacks.pop(name, None)
        if stack is not None:
            try:
                await stack.aclose()
            except Exception:
                pass

    async def connect_all(self) -> Dict[str, bool]:
        """Connect to all configured servers."""
        config = self.load_config()
        results = {}
        for name, server_config in config.get("servers", {}).items():
            results[name] = await self.connect_server(name, server_config)
        return results

    async def disconnect_all(self) -> None:
        """Disconnect from all servers."""
        for name in list(self.sessions.keys()):
            await self.disconnect_server(name)

    def get_all_tools(self) -> List[Dict[str, Any]]:
        """Get all tools from all connected servers."""
        all_tools = []
        for server_name, tools in self._tools_cache.items():
            for tool in tools:
                tool_copy = tool.copy()
                tool_copy["server"] = server_name
                all_tools.append(tool_copy)
        return all_tools

    def split_tool_name(self, tool_name: str) -> tuple[Optional[str], str]:
        """Split a possibly namespaced tool name into ``(server, tool)``.

        Namespaced names have the form ``<server>.<tool>`` (the same format the
        system prompt advertises). When the prefix matches a known server, the
        tool is unambiguous even if several servers expose the same tool name.
        Server names are matched longest-first so names containing dots or
        hyphens resolve correctly. Bare names return ``(None, tool_name)``.
        """
        if tool_name.startswith(".") or tool_name.endswith("."):
            return None, tool_name
        for server_name in sorted(self._tools_cache, key=len, reverse=True):
            prefix = server_name + "."
            if tool_name.startswith(prefix):
                return server_name, tool_name[len(prefix):]
        return None, tool_name

    def get_tools_for_prompt(self) -> str:
        """Generate tool descriptions for the system prompt.

        Tools are advertised with a ``<server>.<tool>`` prefix so the model can
        call a specific server's tool without ambiguity when names collide
        between servers (or with built-in tools).
        """
        tools = self.get_all_tools()
        if not tools:
            return ""

        lines = [
            "\nAdditional MCP tools:",
            "Call them by their fully-qualified name, e.g. `server.tool_name`:",
        ]
        for tool in tools:
            lines.append(
                f"- {tool['server']}.{tool['name']}: {tool['description']}"
            )
        return "\n".join(lines)

    async def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: Dict[str, Any],
        read_timeout_seconds: float | None = 60.0,
    ) -> Any:
        """Call a tool on a specific MCP server.

        A read timeout is passed down so the SDK aborts the request instead of
        waiting forever if the server never replies. Pass ``None`` to disable.

        If the call fails at the transport level (connection dropped, pipe
        broken, wedged session) and the server has a saved configuration, the
        connection is re-established automatically and the call is retried
        once. Tool-level failures come back as ``CallToolResult`` objects with
        ``is_error`` set and never trigger a reconnect.
        """
        if server_name not in self.sessions:
            raise ValueError(f"Server not connected: {server_name}")

        try:
            return await self._call_tool_once(
                server_name, tool_name, arguments, read_timeout_seconds
            )
        except Exception as exc:
            # An exception here (rather than an is_error result) means the
            # session itself broke. Attempt one automatic reconnect.
            if server_name not in self._server_configs:
                raise
            self._last_errors[server_name] = f"{type(exc).__name__}: {exc}"
            try:
                reconnected = await self.reconnect_server(server_name)
            except Exception:
                reconnected = False
            if not reconnected:
                raise
            return await self._call_tool_once(
                server_name, tool_name, arguments, read_timeout_seconds
            )

    async def _call_tool_once(
        self,
        server_name: str,
        tool_name: str,
        arguments: Dict[str, Any],
        read_timeout_seconds: float | None,
    ) -> Any:
        """Execute a single tool call on a connected session."""
        if server_name not in self.sessions:
            raise ValueError(f"Server not connected: {server_name}")
        started = time.monotonic()
        session = self.sessions[server_name]
        result = await session.call_tool(
            tool_name,
            arguments,
            read_timeout_seconds=read_timeout_seconds,
        )
        self._ping_times[server_name] = (time.monotonic() - started) * 1000.0
        self._last_errors.pop(server_name, None)
        return result

    async def ping_server(self, server_name: str) -> float | None:
        """Ping a server; returns the round-trip latency in ms, or None.

        A failed ping records the error in the health state so callers can
        inspect it via ``get_health``.
        """
        session = self.sessions.get(server_name)
        if session is None:
            self._last_errors[server_name] = "not connected"
            return None
        started = time.monotonic()
        try:
            await asyncio.wait_for(session.send_ping(), timeout=5.0)
        except Exception as exc:
            self._last_errors[server_name] = f"{type(exc).__name__}: {exc}"
            return None
        latency_ms = (time.monotonic() - started) * 1000.0
        self._ping_times[server_name] = latency_ms
        self._last_errors.pop(server_name, None)
        return latency_ms

    async def reconnect_server(self, name: str) -> bool:
        """Tear down and re-establish a server connection using its config.

        Returns True when the reconnection succeeded and the server is ready
        for tool calls.
        """
        config = self._server_configs.get(name)
        if config is None:
            return False
        await self.disconnect_server(name)
        return await self.connect_server(name, config)

    def get_health(self) -> List[Dict[str, Any]]:
        """Snapshot of per-server health: connectivity, latency, last error."""
        health = []
        for name in self._server_configs:
            health.append(
                {
                    "server": name,
                    "connected": name in self.sessions,
                    "last_ping_ms": self._ping_times.get(name),
                    "last_error": self._last_errors.get(name) or None,
                }
            )
        return health

    def find_server_for_tool(self, tool_name: str) -> Optional[str]:
        """Find which connected server exposes a tool with the given name.

        Namespaced names (``<server>.<tool>``) resolve to that server. Bare
        names fall back to the first connected server that exposes the tool,
        so tools with unique names keep working without namespacing.
        """
        server_name, bare_name = self.split_tool_name(tool_name)
        if server_name is not None:
            return server_name
        for server_name, tools in self._tools_cache.items():
            for tool in tools:
                if tool.get("name") == bare_name:
                    return server_name
        return None

    def call_tool_sync(
        self, server_name: str, tool_name: str, arguments: Dict[str, Any]
    ) -> Any:
        """Synchronously call a tool, running on the loop that owns the sessions.

        Safe when called from the thread that connected the servers. If called
        from another thread, the coroutine is scheduled onto the owning loop.
        """
        if self._loop is None or self._loop.is_closed():
            raise RuntimeError("MCP client is not connected (no active event loop)")
        if self._loop_thread_id is None:
            raise RuntimeError("MCP client event loop thread is unknown")

        coro = self.call_tool(server_name, tool_name, arguments)
        if threading.get_ident() == self._loop_thread_id:
            return self._loop.run_until_complete(coro)
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout=120)
        except concurrent.futures.TimeoutError:
            # The tool call did not finish in time (possible transport stall).
            # Best-effort: reconnect the server on the MCP loop so the child
            # process is cleaned up and the next call works, then surface a
            # clear error to the caller.
            try:
                asyncio.run_coroutine_threadsafe(
                    self.reconnect_server(server_name), self._loop
                ).result(timeout=5)
            except Exception:
                pass
            raise RuntimeError(
                f"Tool call {tool_name!r} on server {server_name!r} timed out "
                "after 120s"
            ) from None


async def create_mcp_client(config_path: str | Path = "mcp_servers.json") -> MCPClient:
    """Create and connect MCP client."""
    client = MCPClient(config_path)
    await client.connect_all()
    return client
