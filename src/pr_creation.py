"""Pull request creation helpers shared by the agent tool and the desktop UI.

The workspace git state (origin remote -> owner/repo, current branch, and the
default branch) is resolved with plain ``git`` subprocess calls, PR bodies are
drafted from the recent conversation and commit history, and the actual pull
request is created against the GitHub REST API (``GITHUB_API_URL`` /
``GITHUB_TOKEN``), mirroring the built-in GitHub MCP server's configuration.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Iterable, Optional
from urllib import request as urlrequest
from urllib.error import HTTPError

_GITHUB_REMOTE_RE = re.compile(
    r"(?:github\.com[:/])([^/]+)/([^/]+?)(?:\.git)?$"
)

_PR_BODY_LIMIT = 8000


def run_git(root: str | Path, *args: str, timeout: int = 10) -> Optional[str]:
    """Run a git command in ``root``; return trimmed stdout or None on failure."""
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=str(root),
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={
                **os.environ,
                "PYTHONIOENCODING": "utf-8",
                "GIT_CEILING_DIRECTORIES": str(Path(root).resolve().parent),
            },
        )
    except (subprocess.SubprocessError, OSError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def parse_remote_url(remote: str) -> Optional[tuple[str, str]]:
    """Extract (owner, repo) from an https/ssh GitHub remote URL."""
    match = _GITHUB_REMOTE_RE.search(remote.strip())
    if not match:
        return None
    return match.group(1), match.group(2)


def remote_url(root: str | Path) -> Optional[str]:
    """The origin remote URL for a workspace, if any."""
    return run_git(root, "remote", "get-url", "origin")


def current_branch(root: str | Path) -> Optional[str]:
    """The checked-out branch name, or None outside a git repo."""
    branch = run_git(root, "rev-parse", "--abbrev-ref", "HEAD")
    if branch == "HEAD":  # detached checkout
        return None
    return branch


def default_branch(root: str | Path) -> str:
    """The remote's default branch (best effort, falls back to 'main')."""
    remote = run_git(root, "remote", "show", "origin")
    if remote:
        for line in remote.splitlines():
            stripped = line.strip()
            if stripped.startswith("HEAD branch:"):
                branch = stripped.split(":", 1)[1].strip()
                if branch:
                    return branch
    return "main"


def draft_body(
    root: str | Path,
    messages: Optional[Iterable[str]] = None,
    commit_count: int = 10,
) -> str:
    """Draft a PR description from the recent conversation and commits."""
    parts: list[str] = []
    if messages:
        lines = [f"- {m.strip()[:240]}" for m in messages if m and m.strip()]
        if lines:
            parts.append("## What was requested\n" + "\n".join(lines))
    log = run_git(root, "log", "--oneline", "-n", str(commit_count))
    if log:
        commits = [ln.strip() for ln in log.splitlines() if ln.strip()]
        parts.append("## Commits\n" + "\n".join(f"- {c}" for c in commits))
    diffstat = run_git(root, "diff", "--stat", "HEAD")
    if diffstat:
        parts.append("## Diff\n```\n" + diffstat + "\n```")
    body = "\n\n".join(parts).strip()
    return body[:_PR_BODY_LIMIT]


def create_pull_request(
    owner: str,
    repo: str,
    title: str,
    body: str,
    head: str,
    base: str,
    api_base: Optional[str] = None,
    token: Optional[str] = None,
) -> dict[str, Any]:
    """Create a GitHub pull request via the REST API and return its metadata.

    Raises ValueError for missing config/args and RuntimeError for API errors.
    """
    api_base = (api_base or os.environ.get("GITHUB_API_URL") or "https://api.github.com").rstrip("/")
    token = token if token is not None else os.environ.get("GITHUB_TOKEN", "")
    if not token:
        raise ValueError(
            "GITHUB_TOKEN is not set; configure it before creating pull requests"
        )
    if not title or not title.strip():
        raise ValueError("PR title is required")
    if not head or not base:
        raise ValueError("Both head (source) and base (target) branches are required")
    payload = json.dumps(
        {"title": title, "body": body or "", "head": head, "base": base}
    ).encode("utf-8")
    request = urlrequest.Request(
        f"{api_base}/repos/{owner}/{repo}/pulls",
        data=payload,
        method="POST",
        headers={
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "User-Agent": "local-coding-agent",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urlrequest.urlopen(request, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        try:
            message = json.loads(exc.read().decode("utf-8")).get("message") or str(exc)
        except (ValueError, OSError):
            message = str(exc)
        raise RuntimeError(f"GitHub API {exc.code}: {message}") from exc
    except OSError as exc:
        raise RuntimeError(f"GitHub API request failed: {exc}") from exc
    return {
        "url": data.get("html_url"),
        "number": data.get("number"),
        "title": data.get("title"),
    }
