"""MCP marketplace: a curated registry of community servers plus helpers.

The registry ships inside the app so browsing works offline. Each entry
carries enough information to add a server config (command/args/env) to
``mcp_servers.json``. A remote refresh pulls the official registry
(``https://registry.modelcontextprotocol.io``) as a best-effort supplement;
the result is only used at display time and never persisted automatically.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

try:
    import httpx
except ImportError:  # pragma: no cover - only used by the optional refresh
    httpx = None  # type: ignore[assignment]

REGISTRY_URL = "https://registry.modelcontextprotocol.io/v0/servers"


def _entry(
    name: str,
    title: str,
    description: str,
    command: str,
    args: List[str],
    env_hint: List[str],
    home: str,
    note: str = "",
) -> Dict[str, Any]:
    return {
        "name": name,
        "title": title,
        "description": description,
        "command": command,
        "args": args,
        "env_hint": env_hint,
        "home": home,
        "note": note,
    }


CURATED: List[Dict[str, Any]] = [
    _entry(
        "memory",
        "Memory (knowledge graph)",
        "Persistent memory as a local knowledge graph; the agent can store and recall facts.",
        "npx",
        ["-y", "@modelcontextprotocol/server-memory"],
        [],
        "https://github.com/modelcontextprotocol/servers/tree/main/src/memory",
    ),
    _entry(
        "time",
        "Time",
        "Current date, time, and timezone conversion.",
        "uvx",
        ["mcp-server-time"],
        [],
        "https://github.com/modelcontextprotocol/servers/tree/main/src/time",
    ),
    _entry(
        "sequential-thinking",
        "Sequential Thinking",
        "Structured, step-by-step reasoning tool for complex problems.",
        "uvx",
        ["mcp-server-sequential-thinking"],
        [],
        "https://github.com/modelcontextprotocol/servers/tree/main/src/sequentialthinking",
    ),
    _entry(
        "everything",
        "Everything (test server)",
        "Reference server exercising every MCP feature; useful for testing the client.",
        "uvx",
        ["mcp-server-everything"],
        [],
        "https://github.com/modelcontextprotocol/servers/tree/main/src/everything",
    ),
    _entry(
        "brave-search",
        "Brave Search",
        "Web search via the Brave Search API. Requires a BRAVE_API_KEY.",
        "uvx",
        ["mcp-server-brave-search"],
        ["BRAVE_API_KEY"],
        "https://github.com/modelcontextprotocol/servers/tree/main/src/brave-search",
    ),
    _entry(
        "puppeteer",
        "Puppeteer (browser)",
        "Browser automation and web scraping via Puppeteer.",
        "npx",
        ["-y", "@modelcontextprotocol/server-puppeteer"],
        [],
        "https://github.com/modelcontextprotocol/servers/tree/main/src/puppeteer",
    ),
    _entry(
        "github",
        "GitHub (official)",
        "GitHub API integration (repos, issues, PRs). Requires a GITHUB_TOKEN.",
        "uvx",
        ["mcp-server-github"],
        ["GITHUB_TOKEN"],
        "https://github.com/github/github-mcp-server",
        note="The built-in 'local-github' server also exists; install this only for extra GitHub tools.",
    ),
    _entry(
        "fetch",
        "Fetch (official)",
        "Fetch web pages and convert them to markdown.",
        "uvx",
        ["mcp-server-fetch"],
        [],
        "https://github.com/modelcontextprotocol/servers/tree/main/src/fetch",
        note="The built-in 'local-fetch' server already covers GET/POST/HEAD.",
    ),
    _entry(
        "sqlite",
        "SQLite (official)",
        "Run SQL queries against a local SQLite database.",
        "uvx",
        ["mcp-server-sqlite"],
        [],
        "https://github.com/modelcontextprotocol/servers/tree/main/src/sqlite",
        note="The built-in 'local-sqlite' server already covers this.",
    ),
    _entry(
        "git",
        "Git (official)",
        "Read, search, and manipulate a local git repository.",
        "uvx",
        ["mcp-server-git"],
        [],
        "https://github.com/modelcontextprotocol/servers/tree/main/src/git",
        note="The built-in 'local-git' server already covers this.",
    ),
]


def load_registry() -> List[Dict[str, Any]]:
    """Return the bundled curated registry (works offline)."""
    return [dict(entry) for entry in CURATED]


def fetch_remote_registry(
    timeout: float = 15.0, url: str = REGISTRY_URL
) -> List[Dict[str, Any]]:
    """Fetch an MCP registry JSON document, returning normalized entries.

    Defaults to the official registry URL; pass ``url`` to point at a
    mirror or a local test double. Raises ``RuntimeError`` on network/parse
    failure so the caller can surface a friendly message. Only used as a
    display-time supplement.
    """
    if httpx is None:
        raise RuntimeError("httpx is not installed; cannot refresh the registry")
    resp = httpx.get(
        url, timeout=timeout, headers={"User-Agent": "local-coding-agent"}
    )
    resp.raise_for_status()
    payload = resp.json()
    entries: List[Dict[str, Any]] = []
    for name, spec in payload.items():
        if not isinstance(spec, dict):
            continue
        command = spec.get("command")
        args = spec.get("args", [])
        if not command:
            continue
        entries.append(
            _entry(
                name=str(name),
                title=str(spec.get("title") or name),
                description=str(spec.get("description") or ""),
                command=str(command),
                args=[str(a) for a in args],
                env_hint=[str(k) for k in (spec.get("env") or {}).keys()],
                home=str(spec.get("homepage") or "https://github.com/modelcontextprotocol/servers"),
            )
        )
    return entries


def installed_names(config_path: str | Path) -> List[str]:
    """Names of servers currently present in the config file."""
    try:
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return list(config.get("servers", {}).keys())


def install_to_config(
    config_path: str | Path,
    name: str,
    config: Dict[str, Any],
    *,
    overwrite: bool = False,
) -> bool:
    """Add a server to ``mcp_servers.json``.

    Returns True when the server was written. Refuses (returns False) when the
    name already exists and ``overwrite`` is not set, so a marketplace install
    never silently clobbers a manually configured server.
    """
    path = Path(config_path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = {"servers": {}}
    servers = data.setdefault("servers", {})
    if name in servers and not overwrite:
        return False
    servers[name] = config
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return True
