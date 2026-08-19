"""Built-in filesystem MCP server.

Exposes a small set of filesystem tools over MCP, scoped to a workspace
root. The root is taken from the ``AGENT_WORKSPACE`` environment variable
(set by the desktop app when it launches the server) or, failing that, the
current working directory. All paths in tool arguments are resolved against
that root and may not escape it.

Run with:

    python -m src.mcp_servers.fs_server
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.types import (
    CallToolRequestParams,
    CallToolResult,
    ListToolsResult,
    TextContent,
    Tool,
)

ROOT = Path(os.environ.get("AGENT_WORKSPACE") or os.getcwd()).resolve()

_MAX_READ_CHARS = 1_000_000


def _confine(path: str) -> Path:
    target = (ROOT / path).resolve()
    if target != ROOT and ROOT not in target.parents:
        raise ValueError(f"Path escapes workspace: {path!r}")
    return target


def _result(text: str, error: bool = False) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=error)


async def _list_files(args: dict[str, Any]) -> CallToolResult:
    target = _confine(str(args.get("path", ".")) or ".")
    if not target.exists():
        return _result(f"No such path: {target}", error=True)
    if target.is_file():
        return _result(target.name)
    try:
        names = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
    except OSError as exc:
        return _result(f"Cannot list {target}: {exc}", error=True)
    return _result("\n".join(names) if names else "(empty)")


async def _read_file(args: dict[str, Any]) -> CallToolResult:
    target = _confine(str(args.get("path", "")) or ".")
    if not target.is_file():
        return _result(f"Not a file: {target}", error=True)
    try:
        text = target.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return _result(f"Cannot read {target}: {exc}", error=True)
    if len(text) > _MAX_READ_CHARS:
        return _result(f"File too large ({len(text)} chars, max {_MAX_READ_CHARS})", error=True)
    return _result(text)


async def _write_file(args: dict[str, Any]) -> CallToolResult:
    target = _confine(str(args.get("path", "")) or ".")
    content = str(args.get("content", ""))
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    except OSError as exc:
        return _result(f"Cannot write {target}: {exc}", error=True)
    return _result(f"Wrote {len(content)} characters to {target}")


_TOOL_SCHEMAS = {
    "fs_list": {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "Directory to list (relative to workspace root)"}},
    },
    "fs_read": {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "File to read (relative to workspace root)"}},
        "required": ["path"],
    },
    "fs_write": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File to write (relative to workspace root)"},
            "content": {"type": "string", "description": "Text content to write"},
        },
        "required": ["path", "content"],
    },
}

_HANDLERS: dict[str, Any] = {
    "fs_list": _list_files,
    "fs_read": _read_file,
    "fs_write": _write_file,
}


async def _list_tools(_ctx: Any, _params: Any) -> ListToolsResult:
    tools = [
        Tool(
            name=name,
            description={
                "fs_list": "List files and directories under a path in the workspace",
                "fs_read": "Read a text file from the workspace (max 1,000,000 chars)",
                "fs_write": "Write text content to a file in the workspace (creates parent directories)",
            }[name],
            input_schema=schema,
        )
        for name, schema in _TOOL_SCHEMAS.items()
    ]
    return ListToolsResult(tools=tools)


async def _call_tool(_ctx: Any, params: CallToolRequestParams) -> CallToolResult:
    handler = _HANDLERS.get(params.name)
    if handler is None:
        return _result(f"Unknown tool: {params.name}", error=True)
    try:
        return await handler(dict(params.arguments or {}))
    except ValueError as exc:
        return _result(str(exc), error=True)
    except Exception as exc:  # noqa: BLE001 - surface any error to the client
        return _result(f"{type(exc).__name__}: {exc}", error=True)


async def main() -> None:
    server = Server(
        "local-fs",
        version="0.1.0",
        title="Local Filesystem",
        description="Filesystem access scoped to the agent workspace",
        on_list_tools=_list_tools,
        on_call_tool=_call_tool,
    )
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    # SelectorEventLoop keeps the stdio transport on its Popen-backed,
    # thread-driven path, which is reliable on Windows/Python 3.14. The
    # default Proactor loop intermittently wedges the stdio reader/writer.
    _loop = asyncio.SelectorEventLoop()
    try:
        _loop.run_until_complete(main())
    finally:
        _loop.close()
