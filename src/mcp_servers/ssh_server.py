"""Built-in SSH MCP server.

Exposes filesystem and command tools over SSH, scoped to a remote root path.
Configuration is taken from environment variables (or MCP config):

  SSH_HOST          – hostname or IP (required)
  SSH_PORT          – port (default 22)
  SSH_USERNAME      – username (required)
  SSH_KEY_FILENAME  – path to private key file (optional)
  SSH_ROOT          – remote root directory for workspace scoping (default "/")

Run with:

    python -m src.mcp_servers.ssh_server

The ``AGENT_WORKSPACE`` environment variable is also respected for
backward compatibility, but the SSH settings take precedence for the remote
root path.
"""

from __future__ import annotations

import asyncio
import os
import posixpath
import subprocess
from typing import Any

from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool

# ---------------------------------------------------------------------------
# Configuration (environment / MCP config)
# ---------------------------------------------------------------------------

SSH_HOST = os.environ.get("SSH_HOST", "").strip()
SSH_PORT = int(os.environ.get("SSH_PORT", "22"))
SSH_USERNAME = os.environ.get("SSH_USERNAME", "").strip()
SSH_KEY_FILENAME = os.environ.get("SSH_KEY_FILENAME", "").strip()
# Remote root that acts as the workspace root for path confinement.
SSH_ROOT = os.environ.get("SSH_ROOT", "/").strip().rstrip("/") or "/"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _shq(text: str) -> str:
    """Single-quote a string for the remote POSIX shell."""
    return "'" + text.replace("'", "'\\''") + "'"


def _run_ssh(
    *args: str,
    timeout: int = 30,
    input_data: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run ``ssh`` with the configured host/port/user/key and return the CompletedProcess."""
    ssh_cmd: list[str] = ["ssh"]
    if SSH_PORT and SSH_PORT != 22:
        ssh_cmd.extend(["-p", str(SSH_PORT)])
    if SSH_KEY_FILENAME:
        ssh_cmd.extend(["-i", SSH_KEY_FILENAME])
    target = f"{SSH_USERNAME}@{SSH_HOST}" if SSH_USERNAME else SSH_HOST
    ssh_cmd.append(target)
    ssh_cmd.extend(args)
    return subprocess.run(
        ssh_cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        input=input_data,
    )


async def _run_ssh_async(
    *args: str,
    timeout: int = 30,
    input_data: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run ``_run_ssh`` in the loop's executor so a blocking subprocess never
    wedges the MCP stdio transport on a Windows ``SelectorEventLoop`` (the same
    reason the git server runs ``git`` in a thread executor)."""
    return await asyncio.get_running_loop().run_in_executor(
        None, lambda: _run_ssh(*args, timeout=timeout, input_data=input_data)
    )


def _confine(path: str) -> str:
    """Confine *path* under the remote root ``SSH_ROOT`` and return the confined path."""
    if not path:
        raise ValueError("path is required")
    if path.startswith("/"):
        raise ValueError(f"Absolute paths are not allowed: {path!r}")
    root = posixpath.normpath(SSH_ROOT) or "/"
    normalized = posixpath.normpath(posixpath.join(root, path))
    if normalized != root and not normalized.startswith(root.rstrip("/") + "/"):
        raise ValueError(f"Path escapes remote root: {path!r}")
    return normalized


def _ssh_result(text: str, error: bool = False) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=error)


# ---------------------------------------------------------------------------
# Remote filesystem helpers
# ---------------------------------------------------------------------------

async def _ssh_list_files(args: dict[str, Any]) -> CallToolResult:
    rel_path = str(args.get("path", ".")).strip() or "."
    result = await _run_ssh_async("ls", "-1", _shq(_confine(rel_path)), timeout=15)
    if result.returncode != 0:
        return _ssh_result(f"SSH ls failed: {result.stderr.strip()}", error=True)
    lines = [ln for ln in result.stdout.splitlines() if ln.strip()]
    return _ssh_result("\n".join(lines) if lines else "(empty)")


async def _ssh_read_file(args: dict[str, Any]) -> CallToolResult:
    rel_path = str(args.get("path", "")).strip()
    if not rel_path:
        return _ssh_result("path is required", error=True)
    result = await _run_ssh_async("cat", _shq(_confine(rel_path)), timeout=15)
    if result.returncode != 0:
        return _ssh_result(f"SSH cat failed: {result.stderr.strip()}", error=True)
    return _ssh_result(result.stdout)


async def _ssh_write_file(args: dict[str, Any]) -> CallToolResult:
    rel_path = str(args.get("path", "")).strip()
    content = str(args.get("content", ""))
    if not rel_path:
        return _ssh_result("path is required", error=True)
    target = _confine(rel_path)
    # Create parent directories if needed
    result = await _run_ssh_async("mkdir", "-p", _shq(posixpath.dirname(target)), timeout=15)
    if result.returncode != 0:
        return _ssh_result(f"mkdir failed: {result.stderr.strip()}", error=True)
    # Write the file, sending the content over stdin so it is not interpolated
    # into a shell command (avoids quoting/escaping and injection issues).
    result = await _run_ssh_async("cat", ">", _shq(target), timeout=15, input_data=content)
    if result.returncode != 0:
        return _ssh_result(f"write failed: {result.stderr.strip()}", error=True)
    return _ssh_result(f"Wrote {len(content)} characters to {rel_path}")


async def _ssh_mkdir(args: dict[str, Any]) -> CallToolResult:
    rel_path = str(args.get("path", "")).strip()
    if not rel_path:
        return _ssh_result("path is required", error=True)
    result = await _run_ssh_async("mkdir", "-p", _shq(_confine(rel_path)), timeout=15)
    if result.returncode != 0:
        return _ssh_result(f"mkdir failed: {result.stderr.strip()}", error=True)
    return _ssh_result(f"Created directory {rel_path}")


async def _ssh_rm(args: dict[str, Any]) -> CallToolResult:
    rel_path = str(args.get("path", "")).strip()
    if not rel_path:
        return _ssh_result("path is required", error=True)
    result = await _run_ssh_async("rm", "-f", _shq(_confine(rel_path)), timeout=15)
    if result.returncode != 0:
        return _ssh_result(f"rm failed: {result.stderr.strip()}", error=True)
    return _ssh_result(f"Removed {rel_path}")


async def _ssh_execute(args: dict[str, Any]) -> CallToolResult:
    cmd = str(args.get("command", "")).strip()
    if not cmd:
        return _ssh_result("command is required", error=True)
    result = await _run_ssh_async(cmd, timeout=30)
    output = result.stdout + result.stderr
    return _ssh_result(output if output else "(no output)", error=result.returncode != 0)


# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------

_TOOL_SCHEMAS = {
    "ssh_list": {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "Remote path (relative to SSH_ROOT), default '.'"}},
    },
    "ssh_read": {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "Remote file to read"}},
        "required": ["path"],
    },
    "ssh_write": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Remote file to write"},
            "content": {"type": "string", "description": "Text content to write"},
        },
        "required": ["path", "content"],
    },
    "ssh_mkdir": {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "Remote directory to create"}},
    },
    "ssh_rm": {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "Remote file to remove"}},
    },
    "ssh_execute": {
        "type": "object",
        "properties": {"command": {"type": "string", "description": "Command to execute on the remote host"}},
        "required": ["command"],
    },
}

# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

_HANDLERS: dict[str, Any] = {
    "ssh_list": _ssh_list_files,
    "ssh_read": _ssh_read_file,
    "ssh_write": _ssh_write_file,
    "ssh_mkdir": _ssh_mkdir,
    "ssh_rm": _ssh_rm,
    "ssh_execute": _ssh_execute,
}

# ---------------------------------------------------------------------------
# MCP lifecycle
# ---------------------------------------------------------------------------

async def _list_tools(_ctx: Any, _params: Any) -> ListToolsResult:
    tools = [
        Tool(
            name=name,
            description={
                "ssh_list": "List files and directories under a path on the SSH host",
                "ssh_read": "Read a text file from the SSH host",
                "ssh_write": "Write text content to a file on the SSH host",
                "ssh_mkdir": "Create a directory on the SSH host",
                "ssh_rm": "Remove a file on the SSH host",
                "ssh_execute": "Execute a command on the SSH host",
            }[name],
            input_schema=schema,
        )
        for name, schema in _TOOL_SCHEMAS.items()
    ]
    return ListToolsResult(tools=tools)


async def _call_tool(_ctx: Any, params: Any) -> CallToolResult:
    handler = _HANDLERS.get(params.name)
    if handler is None:
        return _ssh_result(f"Unknown tool: {params.name}", error=True)
    try:
        return await handler(dict(params.arguments or {}))
    except ValueError as exc:
        return _ssh_result(str(exc), error=True)
    except Exception as exc:  # noqa: BLE001 - surface any error to the client
        return _ssh_result(f"{type(exc).__name__}: {exc}", error=True)


async def main() -> None:
    server = Server(
        "local-ssh",
        version="0.1.0",
        title="Local SSH",
        description="SSH filesystem and command access for the agent",
        on_list_tools=_list_tools,
        on_call_tool=_call_tool,
    )
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    # On Windows the SelectorEventLoop is required for reliable stdio transport.
    _loop = asyncio.SelectorEventLoop()
    try:
        _loop.run_until_complete(main())
    finally:
        _loop.close()