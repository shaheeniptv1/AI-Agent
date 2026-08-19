"""Built-in SQLite MCP server.

Exposes a small set of SQLite tools over MCP, scoped to a workspace root.
Database paths in tool arguments are resolved against ``AGENT_WORKSPACE``
(the current working directory if unset) and may not escape it.

Run with:

    python -m src.mcp_servers.sqlite_server
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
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

_MAX_ROWS = 100
_MAX_COLUMN_CHARS = 500
_BANNED_PREFIXES = ("BEGIN", "COMMIT", "ROLLBACK", "VACUUM", "PRAGMA", "ATTACH", "DETACH")


def _confine(path: str) -> Path:
    target = (ROOT / path).resolve()
    if target != ROOT and ROOT not in target.parents:
        raise ValueError(f"Path escapes workspace: {path!r}")
    return target


def _result(text: str, error: bool = False) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=error)


def _run_blocking(fn) -> Any:
    """Run a blocking callable on the default thread executor.

    The server must run on a Windows ``SelectorEventLoop`` to keep the mcp
    stdio transport reliable, and such a loop cannot spawn asyncio subprocesses
    or run blocking calls directly; the executor sidesteps both limitations.
    """
    return asyncio.get_running_loop().run_in_executor(None, fn)


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def _row_text(rows: list[sqlite3.Row], columns: list[str]) -> str:
    lines: list[str] = []
    for row in rows:
        lines.append(
            "\t".join(
                str(row[col])[: _MAX_COLUMN_CHARS].replace("\n", "\\n")
                for col in columns
            )
        )
    return "\n".join(lines)


async def _sqlite_tables(args: dict[str, Any]) -> CallToolResult:
    database = str(args.get("database", "")) or ""
    if not database:
        return _result("'database' is required", error=True)
    db_path = _confine(database)

    def _work() -> str:
        conn = _connect(db_path)
        try:
            rows = conn.execute(
                "SELECT type, name FROM sqlite_master "
                "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' "
                "ORDER BY type, name"
            ).fetchall()
        finally:
            conn.close()
        if not rows:
            return "(no tables)"
        return "\n".join(f"{row['type']}:{row['name']}" for row in rows)

    try:
        text = await _run_blocking(_work)
    except sqlite3.Error as exc:
        return _result(f"sqlite error: {exc}", error=True)
    except OSError as exc:
        return _result(f"cannot open {db_path}: {exc}", error=True)
    return _result(text)


async def _sqlite_query(args: dict[str, Any]) -> CallToolResult:
    """Run a read-only SELECT and return the rows."""
    database = str(args.get("database", "")) or ""
    sql = str(args.get("sql", "")) or ""
    if not database:
        return _result("'database' is required", error=True)
    if not sql:
        return _result("'sql' is required", error=True)
    db_path = _confine(database)

    def _work() -> str:
        conn = _connect(db_path)
        try:
            cursor = conn.execute(sql)
            columns = [d[0] for d in cursor.description or []]
            rows = cursor.fetchmany(_MAX_ROWS + 1)
        finally:
            conn.close()
        truncated = len(rows) > _MAX_ROWS
        rows = rows[:_MAX_ROWS]
        body = _row_text(rows, columns) if rows else "(no rows)"
        if truncated:
            body += f"\n... truncated ({_MAX_ROWS} row limit)"
        return body

    try:
        text = await _run_blocking(_work)
    except sqlite3.Error as exc:
        return _result(f"sqlite error: {exc}", error=True)
    except OSError as exc:
        return _result(f"cannot open {db_path}: {exc}", error=True)
    return _result(text)


async def _sqlite_execute(args: dict[str, Any]) -> CallToolResult:
    """Run a write statement (INSERT/UPDATE/DELETE/DDL)."""
    database = str(args.get("database", "")) or ""
    sql = str(args.get("sql", "")) or ""
    if not database:
        return _result("'database' is required", error=True)
    if not sql:
        return _result("'sql' is required", error=True)
    if sql.lstrip().upper().startswith(_BANNED_PREFIXES):
        return _result(
            "Refusing transaction/pragma statements: BEGIN, COMMIT, ROLLBACK, "
            "VACUUM, PRAGMA, ATTACH, DETACH are not allowed",
            error=True,
        )
    db_path = _confine(database)

    def _work() -> str:
        conn = _connect(db_path)
        try:
            with conn:
                cursor = conn.execute(sql)
                conn.commit()
            return f"OK ({cursor.rowcount} row(s) affected)"
        finally:
            conn.close()

    try:
        text = await _run_blocking(_work)
    except sqlite3.Error as exc:
        return _result(f"sqlite error: {exc}", error=True)
    except OSError as exc:
        return _result(f"cannot open {db_path}: {exc}", error=True)
    return _result(text)


_TOOL_SCHEMAS = {
    "sqlite_tables": {
        "type": "object",
        "properties": {
            "database": {"type": "string", "description": "Database file path (relative to workspace root)"},
        },
        "required": ["database"],
    },
    "sqlite_query": {
        "type": "object",
        "properties": {
            "database": {"type": "string", "description": "Database file path (relative to workspace root)"},
            "sql": {"type": "string", "description": "Read-only SELECT statement"},
        },
        "required": ["database", "sql"],
    },
    "sqlite_execute": {
        "type": "object",
        "properties": {
            "database": {"type": "string", "description": "Database file path (relative to workspace root)"},
            "sql": {"type": "string", "description": "Write statement (INSERT/UPDATE/DELETE/DDL)"},
        },
        "required": ["database", "sql"],
    },
}

_HANDLERS: dict[str, Any] = {
    "sqlite_tables": _sqlite_tables,
    "sqlite_query": _sqlite_query,
    "sqlite_execute": _sqlite_execute,
}

_DESCRIPTIONS = {
    "sqlite_tables": "List tables and views in a SQLite database",
    "sqlite_query": "Run a read-only SELECT and return the rows (100 row limit)",
    "sqlite_execute": "Run a write statement (INSERT/UPDATE/DELETE/DDL)",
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
    except ValueError as exc:
        return _result(str(exc), error=True)
    except Exception as exc:  # noqa: BLE001 - surface any error to the client
        return _result(f"{type(exc).__name__}: {exc}", error=True)


async def main() -> None:
    server = Server(
        "local-sqlite",
        version="0.1.0",
        title="Local SQLite",
        description="SQLite queries scoped to the agent workspace",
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
