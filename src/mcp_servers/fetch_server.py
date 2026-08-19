"""Built-in Fetch MCP server.

Exposes HTTP tools over MCP for the agent: GET/POST a URL and inspect
headers. Requests are made with ``httpx`` (pure asyncio networking, so it
works on the Windows ``SelectorEventLoop`` the stdio transport needs).

Run with:

    python -m src.mcp_servers.fetch_server
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.types import (
    CallToolRequestParams,
    CallToolResult,
    ListToolsResult,
    TextContent,
    Tool,
)

_MAX_BODY_CHARS = 200_000
_DEFAULT_TIMEOUT = 30.0


def _result(text: str, error: bool = False) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=error)


def _check_url(url: str) -> None:
    if not url.startswith(("http://", "https://")):
        raise ValueError(
            f"Only http:// and https:// URLs are allowed, got: {url[:80]!r}"
        )


def _extract_text(body: bytes, content_type: str) -> str:
    if not body:
        return "(empty body)"
    if "text/" in content_type or "json" in content_type or "xml" in content_type:
        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError:
            return f"(binary body, {len(body)} bytes)"
        if len(text) > _MAX_BODY_CHARS:
            text = text[:_MAX_BODY_CHARS] + "\n... (truncated)"
        return text
    return f"(non-text body, {len(body)} bytes)"


async def _fetch_get(args: dict[str, Any]) -> CallToolResult:
    url = str(args.get("url", "")) or ""
    timeout = float(args.get("timeout", _DEFAULT_TIMEOUT) or _DEFAULT_TIMEOUT)
    if not url:
        return _result("'url' is required", error=True)
    try:
        _check_url(url)
    except ValueError as exc:
        return _result(str(exc), error=True)
    try:
        async with httpx.AsyncClient(
            follow_redirects=True, timeout=timeout
        ) as client:
            resp = await client.get(url, headers={"User-Agent": "local-coding-agent"})
    except httpx.HTTPError as exc:
        return _result(f"request failed: {exc}", error=True)
    content_type = resp.headers.get("content-type", "")
    body = _extract_text(resp.content, content_type)
    return _result(f"HTTP {resp.status_code} {resp.reason_phrase}\n{body}")


async def _fetch_post(args: dict[str, Any]) -> CallToolResult:
    url = str(args.get("url", "")) or ""
    data = args.get("data")
    timeout = float(args.get("timeout", _DEFAULT_TIMEOUT) or _DEFAULT_TIMEOUT)
    if not url:
        return _result("'url' is required", error=True)
    try:
        _check_url(url)
    except ValueError as exc:
        return _result(str(exc), error=True)
    try:
        async with httpx.AsyncClient(
            follow_redirects=True, timeout=timeout
        ) as client:
            if isinstance(data, dict):
                resp = await client.post(
                    url, json=data, headers={"User-Agent": "local-coding-agent"}
                )
            else:
                resp = await client.post(
                    url,
                    content=str(data or ""),
                    headers={"User-Agent": "local-coding-agent"},
                )
    except httpx.HTTPError as exc:
        return _result(f"request failed: {exc}", error=True)
    content_type = resp.headers.get("content-type", "")
    body = _extract_text(resp.content, content_type)
    return _result(f"HTTP {resp.status_code} {resp.reason_phrase}\n{body}")


async def _fetch_headers(args: dict[str, Any]) -> CallToolResult:
    url = str(args.get("url", "")) or ""
    timeout = float(args.get("timeout", _DEFAULT_TIMEOUT) or _DEFAULT_TIMEOUT)
    if not url:
        return _result("'url' is required", error=True)
    try:
        _check_url(url)
    except ValueError as exc:
        return _result(str(exc), error=True)
    try:
        async with httpx.AsyncClient(
            follow_redirects=False, timeout=timeout
        ) as client:
            resp = await client.head(
                url, headers={"User-Agent": "local-coding-agent"}
            )
    except httpx.HTTPError as exc:
        return _result(f"request failed: {exc}", error=True)
    lines = [f"HTTP {resp.status_code} {resp.reason_phrase}"]
    for name, value in resp.headers.items():
        lines.append(f"{name}: {value}")
    return _result("\n".join(lines))


_TOOL_SCHEMAS = {
    "fetch_get": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "http/https URL to GET"},
            "timeout": {"type": "number", "description": "Timeout in seconds (default 30)"},
        },
        "required": ["url"],
    },
    "fetch_post": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "http/https URL to POST to"},
            "data": {"description": "JSON object sent as the request body; anything else is sent as text"},
            "timeout": {"type": "number", "description": "Timeout in seconds (default 30)"},
        },
        "required": ["url"],
    },
    "fetch_headers": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "http/https URL whose headers to inspect (HEAD request)"},
            "timeout": {"type": "number", "description": "Timeout in seconds (default 30)"},
        },
        "required": ["url"],
    },
}

_HANDLERS: dict[str, Any] = {
    "fetch_get": _fetch_get,
    "fetch_post": _fetch_post,
    "fetch_headers": _fetch_headers,
}

_DESCRIPTIONS = {
    "fetch_get": "GET an http(s) URL and return the status and body (200,000 char limit)",
    "fetch_post": "POST JSON (or text) to an http(s) URL and return the status and body",
    "fetch_headers": "Send a HEAD request and return the response headers",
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
        "local-fetch",
        version="0.1.0",
        title="Local Fetch",
        description="HTTP GET/POST/HEAD for the agent",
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
