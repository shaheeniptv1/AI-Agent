"""Built-in Git MCP server.

Exposes a small set of Git tools over MCP, scoped to a workspace root
(the ``AGENT_WORKSPACE`` environment variable or the current working
directory). Commands run as subprocesses inside that directory, so only the
repository rooted there is reachable.

Run with:

    python -m src.mcp_servers.git_server
"""

from __future__ import annotations

import asyncio
import os
import subprocess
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

_GIT_TIMEOUT_SECONDS = 120


def _result(text: str, error: bool = False) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=error)


async def _run_git(*args: str) -> tuple[int, str, str]:
    """Run ``git`` inside ROOT and return ``(code, stdout, stderr)``.

    git runs in a thread executor rather than via ``asyncio.create_subprocess_*``:
    on Windows a ``SelectorEventLoop`` (which this server must use to keep the
    mcp stdio transport reliable) cannot spawn asyncio subprocesses at all.
    """

    def _run() -> tuple[int, str, str]:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_GIT_TIMEOUT_SECONDS,
        )
        return (
            proc.returncode or 0,
            (proc.stdout or "").strip(),
            (proc.stderr or "").strip(),
        )

    try:
        code, out, err = await asyncio.get_running_loop().run_in_executor(None, _run)
    except subprocess.TimeoutExpired:
        return 1, "", f"git command timed out after {_GIT_TIMEOUT_SECONDS}s"
    except FileNotFoundError:
        return 1, "", "git not found on PATH"
    return code, out, err


async def _git_status(args: dict[str, Any]) -> CallToolResult:
    """Short status with the current branch."""
    code, out, err = await _run_git("status", "--short", "--branch")
    if code != 0:
        return _result(err or f"git status failed (code {code})", error=True)
    lines = [ln for ln in out.splitlines() if ln.strip()]
    changes = [ln for ln in lines if not ln.startswith("##")]
    if not changes:
        return _result("(clean working tree)")
    return _result(out)


async def _git_diff(args: dict[str, Any]) -> CallToolResult:
    """Unified diff of uncommitted changes, optionally for one path."""
    path = str(args.get("path", "")) or ""
    staged = bool(args.get("staged", False))
    argv = ["diff"]
    if staged:
        argv.append("--staged")
    if path:
        argv += ["--", path]
    code, out, err = await _run_git(*argv)
    if code != 0:
        return _result(err or f"git diff failed (code {code})", error=True)
    return _result(out or "(no changes)")


async def _git_log(args: dict[str, Any]) -> CallToolResult:
    """Recent commits as one-line entries."""
    limit = int(args.get("limit", 10) or 10)
    limit = max(1, min(limit, 200))
    code, out, err = await _run_git("log", "--oneline", "-n", str(limit))
    if code != 0:
        return _result(err or f"git log failed (code {code})", error=True)
    return _result(out or "(no commits)")


async def _git_branch(_args: dict[str, Any]) -> CallToolResult:
    """List local branches; the current one is marked with ``*``."""
    code, out, err = await _run_git("branch")
    if code != 0:
        return _result(err or f"git branch failed (code {code})", error=True)
    return _result(out or "(no branches)")


async def _git_checkout(args: dict[str, Any]) -> CallToolResult:
    """Switch to an existing branch, or create and switch to a new one."""
    branch = str(args.get("branch", "")) or ""
    if not branch:
        return _result("'branch' is required", error=True)
    argv = ["checkout"]
    if args.get("create", False):
        argv.append("-b")
    base = str(args.get("base", "")) or ""
    if base and args.get("create", False):
        argv += [branch, base]
    else:
        argv.append(branch)
    code, out, err = await _run_git(*argv)
    if code != 0:
        return _result(err or f"git checkout failed (code {code})", error=True)
    return _result(out or f"Switched to {branch!r}")


async def _git_add(args: dict[str, Any]) -> CallToolResult:
    """Stage a path (or everything) for the next commit."""
    path = str(args.get("path", "")) or ""
    argv = ["add", "--"]
    argv.append(path or ".")
    code, out, err = await _run_git(*argv)
    if code != 0:
        return _result(err or f"git add failed (code {code})", error=True)
    return _result(out or f"Staged {path or '.'}")


async def _git_commit(args: dict[str, Any]) -> CallToolResult:
    """Stage all changes and commit with a message."""
    message = str(args.get("message", "")) or ""
    if not message:
        return _result("'message' is required", error=True)
    code, out, err = await _run_git("add", "-A", "--", ".")
    if code != 0:
        return _result(f"git add failed: {err or out or code}", error=True)
    code, out, err = await _run_git("commit", "-m", message)
    if code != 0:
        return _result(err or out or f"git commit failed (code {code})", error=True)
    return _result(out or f"Committed: {message}")


_TOOL_SCHEMAS = {
    "git_status": {
        "type": "object",
        "properties": {},
    },
    "git_diff": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Limit the diff to one path (relative to workspace root)"},
            "staged": {"type": "boolean", "description": "Show the staged (index) diff instead of working tree"},
        },
    },
    "git_log": {
        "type": "object",
        "properties": {
            "limit": {"type": "integer", "description": "Number of commits to show (default 10, max 200)"},
        },
    },
    "git_branch": {
        "type": "object",
        "properties": {},
    },
    "git_checkout": {
        "type": "object",
        "properties": {
            "branch": {"type": "string", "description": "Branch name to switch to or create"},
            "create": {"type": "boolean", "description": "Create the branch and switch to it"},
            "base": {"type": "string", "description": "Optional base ref to branch from when creating"},
        },
        "required": ["branch"],
    },
    "git_add": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to stage; omit to stage everything"},
        },
    },
    "git_commit": {
        "type": "object",
        "properties": {
            "message": {"type": "string", "description": "Commit message"},
        },
        "required": ["message"],
    },
}

_HANDLERS: dict[str, Any] = {
    "git_status": _git_status,
    "git_diff": _git_diff,
    "git_log": _git_log,
    "git_branch": _git_branch,
    "git_checkout": _git_checkout,
    "git_add": _git_add,
    "git_commit": _git_commit,
}

_DESCRIPTIONS = {
    "git_status": "Short git status with the current branch",
    "git_diff": "Unified diff of uncommitted changes, optionally for one path",
    "git_log": "Recent commits as one-line entries",
    "git_branch": "List local branches; the current one is marked with '*'",
    "git_checkout": "Switch to an existing branch, or create and switch to a new one",
    "git_add": "Stage a path (or everything) for the next commit",
    "git_commit": "Stage all changes and commit with a message",
}


async def _list_tools(_ctx: Any, _params: Any) -> ListToolsResult:
    tools = [
        Tool(
            name=name,
            description=_DESCRIPTIONS[name],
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
    except Exception as exc:  # noqa: BLE001 - surface any error to the client
        return _result(f"{type(exc).__name__}: {exc}", error=True)


async def main() -> None:
    server = Server(
        "local-git",
        version="0.1.0",
        title="Local Git",
        description="Git operations scoped to the agent workspace",
        on_list_tools=_list_tools,
        on_call_tool=_call_tool,
    )
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    # See src/mcp_servers/fs_server.py for why the SelectorEventLoop is used
    # on Windows/Python 3.14.
    _loop = asyncio.SelectorEventLoop()
    try:
        _loop.run_until_complete(main())
    finally:
        _loop.close()
