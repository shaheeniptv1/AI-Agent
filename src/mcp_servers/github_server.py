"""Built-in GitHub MCP server.

Exposes GitHub REST API tools over MCP. The API base URL defaults to
``https://api.github.com`` and can be overridden with ``GITHUB_API_URL``
(useful for GitHub Enterprise or for pointing at a local test double).
Authentication uses the ``GITHUB_TOKEN`` environment variable; without it the
tools return a clear error.

Requests use ``httpx`` (pure asyncio networking, so it works on the Windows
``SelectorEventLoop`` the stdio transport needs).

Run with:

    python -m src.mcp_servers.github_server
"""

from __future__ import annotations

import asyncio
import os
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

API_BASE = (os.environ.get("GITHUB_API_URL") or "https://api.github.com").rstrip("/")
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")

_DEFAULT_TIMEOUT = 30.0
_DEFAULT_LIMIT = 10


def _result(text: str, error: bool = False) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=error)


def _auth_headers() -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "local-coding-agent",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    return headers


async def _api(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
    """Perform a GitHub API call, raising ``RuntimeError`` on failure."""
    if not GITHUB_TOKEN:
        raise RuntimeError(
            "GITHUB_TOKEN is not set; configure it before using GitHub tools"
        )
    url = f"{API_BASE}{path}"
    async with httpx.AsyncClient(
        follow_redirects=True, timeout=_DEFAULT_TIMEOUT
    ) as client:
        resp = await client.request(
            method, url, headers=_auth_headers(), **kwargs
        )
    if resp.status_code >= 400:
        try:
            payload = resp.json()
            message = payload.get("message", str(payload))
        except (ValueError, AttributeError):
            message = resp.text[:500]
        raise RuntimeError(f"GitHub API {resp.status_code}: {message}")
    try:
        return resp.json()
    except ValueError:
        return {"_raw": resp.text[:2000]}


def _summarize_repo(repo: dict[str, Any]) -> str:
    return (
        f"{repo.get('full_name')}: {repo.get('description') or '(no description)'}\n"
        f"  stars: {repo.get('stargazers_count', 0)} | "
        f"language: {repo.get('language') or 'n/a'} | "
        f"default branch: {repo.get('default_branch')} | "
        f"open issues: {repo.get('open_issues_count', 0)}"
    )


async def _github_repo_info(args: dict[str, Any]) -> CallToolResult:
    owner = str(args.get("owner", "")) or ""
    repo = str(args.get("repo", "")) or ""
    if not owner or not repo:
        return _result("'owner' and 'repo' are required", error=True)
    try:
        data = await _api("GET", f"/repos/{owner}/{repo}")
    except RuntimeError as exc:
        return _result(str(exc), error=True)
    return _result(_summarize_repo(data))


async def _github_list_issues(args: dict[str, Any]) -> CallToolResult:
    owner = str(args.get("owner", "")) or ""
    repo = str(args.get("repo", "")) or ""
    state = str(args.get("state", "open")) or "open"
    limit = int(args.get("limit", _DEFAULT_LIMIT) or _DEFAULT_LIMIT)
    if not owner or not repo:
        return _result("'owner' and 'repo' are required", error=True)
    limit = max(1, min(limit, 50))
    try:
        data = await _api(
            "GET",
            f"/repos/{owner}/{repo}/issues",
            params={"state": state, "per_page": limit},
        )
    except RuntimeError as exc:
        return _result(str(exc), error=True)
    if not isinstance(data, list) or not data:
        return _result("(no issues)")
    lines = [
        f"#{item.get('number')} [{item.get('state')}] {item.get('title')}"
        for item in data
    ]
    return _result("\n".join(lines))


async def _github_create_issue(args: dict[str, Any]) -> CallToolResult:
    owner = str(args.get("owner", "")) or ""
    repo = str(args.get("repo", "")) or ""
    title = str(args.get("title", "")) or ""
    body = str(args.get("body", "")) or ""
    if not owner or not repo:
        return _result("'owner' and 'repo' are required", error=True)
    if not title:
        return _result("'title' is required", error=True)
    try:
        data = await _api(
            "POST",
            f"/repos/{owner}/{repo}/issues",
            json={"title": title, "body": body},
        )
    except RuntimeError as exc:
        return _result(str(exc), error=True)
    return _result(f"Created issue #{data.get('number')}: {data.get('title')}")


async def _github_search_repos(args: dict[str, Any]) -> CallToolResult:
    query = str(args.get("query", "")) or ""
    limit = int(args.get("limit", _DEFAULT_LIMIT) or _DEFAULT_LIMIT)
    if not query:
        return _result("'query' is required", error=True)
    limit = max(1, min(limit, 50))
    try:
        data = await _api(
            "GET", "/search/repositories", params={"q": query, "per_page": limit}
        )
    except RuntimeError as exc:
        return _result(str(exc), error=True)
    items = data.get("items") or []
    if not items:
        return _result("(no repositories found)")
    return _result("\n".join(_summarize_repo(r) for r in items))


async def _github_create_gist(args: dict[str, Any]) -> CallToolResult:
    files = args.get("files")
    if not isinstance(files, dict) or not files:
        return _result("'files' must be a dict of {filename: content}", error=True)
    description = str(args.get("description", "")) or ""
    public = bool(args.get("public", False))
    try:
        data = await _api(
            "POST",
            "/gists",
            json={
                "description": description,
                "public": public,
                "files": {
                    name: {"content": str(content)} for name, content in files.items()
                },
            },
        )
    except RuntimeError as exc:
        return _result(str(exc), error=True)
    return _result(
        f"Created gist: {data.get('html_url')} "
        f"({len(data.get('files', {}))} file(s))"
    )


async def _github_create_pr(args: dict[str, Any]) -> CallToolResult:
    owner = str(args.get("owner", "")) or ""
    repo = str(args.get("repo", "")) or ""
    title = str(args.get("title", "")) or ""
    head = str(args.get("head", "")) or ""
    base = str(args.get("base", "")) or ""
    body = str(args.get("body", "")) or ""
    if not owner or not repo:
        return _result("'owner' and 'repo' are required", error=True)
    if not title:
        return _result("'title' is required", error=True)
    if not head or not base:
        return _result("'head' (source branch) and 'base' (target branch) are required", error=True)
    try:
        data = await _api(
            "POST",
            f"/repos/{owner}/{repo}/pulls",
            json={"title": title, "head": head, "base": base, "body": body},
        )
    except RuntimeError as exc:
        return _result(str(exc), error=True)
    return _result(
        f"Created PR #{data.get('number')}: {data.get('title')}\n"
        f"{data.get('html_url')}"
    )


_TOOL_SCHEMAS = {
    "github_repo_info": {
        "type": "object",
        "properties": {
            "owner": {"type": "string", "description": "Repository owner (user or org)"},
            "repo": {"type": "string", "description": "Repository name"},
        },
        "required": ["owner", "repo"],
    },
    "github_list_issues": {
        "type": "object",
        "properties": {
            "owner": {"type": "string", "description": "Repository owner (user or org)"},
            "repo": {"type": "string", "description": "Repository name"},
            "state": {"type": "string", "description": "open, closed, or all (default open)"},
            "limit": {"type": "integer", "description": "Max issues to return (max 50)"},
        },
        "required": ["owner", "repo"],
    },
    "github_create_issue": {
        "type": "object",
        "properties": {
            "owner": {"type": "string", "description": "Repository owner (user or org)"},
            "repo": {"type": "string", "description": "Repository name"},
            "title": {"type": "string", "description": "Issue title"},
            "body": {"type": "string", "description": "Optional issue body"},
        },
        "required": ["owner", "repo", "title"],
    },
    "github_search_repos": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "GitHub repository search query"},
            "limit": {"type": "integer", "description": "Max results to return (max 50)"},
        },
        "required": ["query"],
    },
    "github_create_gist": {
        "type": "object",
        "properties": {
            "files": {"description": "Dict of {filename: content}"},
            "description": {"type": "string", "description": "Optional gist description"},
            "public": {"type": "boolean", "description": "Whether the gist is public (default false)"},
        },
        "required": ["files"],
    },
    "github_create_pr": {
        "type": "object",
        "properties": {
            "owner": {"type": "string", "description": "Repository owner (user or org)"},
            "repo": {"type": "string", "description": "Repository name"},
            "title": {"type": "string", "description": "Pull request title"},
            "head": {"type": "string", "description": "Source branch to merge from"},
            "base": {"type": "string", "description": "Target branch to merge into"},
            "body": {"type": "string", "description": "Optional pull request body"},
        },
        "required": ["owner", "repo", "title", "head", "base"],
    },
}

_HANDLERS: dict[str, Any] = {
    "github_repo_info": _github_repo_info,
    "github_list_issues": _github_list_issues,
    "github_create_issue": _github_create_issue,
    "github_search_repos": _github_search_repos,
    "github_create_gist": _github_create_gist,
    "github_create_pr": _github_create_pr,
}

_DESCRIPTIONS = {
    "github_repo_info": "Get summary info about a GitHub repository",
    "github_list_issues": "List issues for a GitHub repository",
    "github_create_issue": "Create a GitHub issue",
    "github_search_repos": "Search GitHub repositories",
    "github_create_gist": "Create a GitHub gist from {filename: content} files",
    "github_create_pr": "Create a pull request in a GitHub repository",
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
        "local-github",
        version="0.1.0",
        title="Local GitHub",
        description="GitHub REST API access for the agent",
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
