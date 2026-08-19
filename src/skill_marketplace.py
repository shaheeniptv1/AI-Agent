"""Skill marketplace: a curated registry of installable skills.

Bundled registry works offline; each entry carries the full ``SKILL.md``
content (frontmatter + body) so installing just writes one file into
``<skills_dir>/<name>/SKILL.md``. Helpers are shared with the SkillsManager.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from src.skills_manager import install_skill_file


def _skill(
    name: str,
    title: str,
    description: str,
    body: str,
    *,
    requires_tools: List[str] | None = None,
    requires_servers: List[str] | None = None,
    parameters: List[Dict[str, Any]] | None = None,
    version: str = "1.0.0",
) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "description": description,
        "triggers": [],
        "version": version,
    }
    if requires_tools:
        meta["requires_tools"] = list(requires_tools)
    if requires_servers:
        meta["requires_servers"] = list(requires_servers)
    if parameters:
        meta["parameters"] = list(parameters)
    try:
        import yaml

        fm = yaml.safe_dump(meta, allow_unicode=True, sort_keys=False).strip()
    except Exception:
        fm = f"description: {description}"
    content = f"---\n{fm}\n---\n\n# {title}\n\n{body}"
    return {"name": name, "title": title, "description": description, "content": content}


CURATED: List[Dict[str, Any]] = [
    _skill(
        "code-review",
        "Code Review",
        "Review code for correctness, security, and style. Use when asked to review, audit, or check code.",
        """Review the code systematically:

1. Read each file top to bottom and summarize its purpose.
2. Look for: correctness bugs, error-handling gaps, security issues
   (injection, secrets, auth), performance problems, and style drift.
3. List findings as a prioritized checklist: **Critical** (must fix),
   **Important** (should fix), **Nitpick** (optional).
4. For each finding, cite the file:line and suggest a concrete fix.
5. Finish with a short overall verdict.

Never rewrite the code unless asked — report findings first.
""",
    ),
    _skill(
        "debugging",
        "Systematic Debugging",
        "A disciplined workflow for isolating and fixing bugs. Use when asked to debug, diagnose, or fix a failing behavior.",
        """Debug systematically instead of guessing:

1. **Reproduce**: state the exact failing input, expected output, and actual output.
2. **Read the relevant code path** before changing anything.
3. **Form hypotheses** (at most 3) ranked by likelihood, each tied to evidence.
4. **Test the cheapest hypothesis first**: add a temporary probe (print, breakpoint,
   or a failing test) and run it.
5. When the root cause is found, fix it minimally and **add a regression test**.
6. Verify the original failing case now passes and no other tests broke.

Share the hypothesis list and evidence with the user as you go.
""",
    ),
    _skill(
        "security-audit",
        "Security Audit",
        "Audit code and configuration for common security vulnerabilities.",
        """Perform a security-focused audit:

1. **Injection**: SQL, shell, template, and command injection surfaces.
2. **Secrets**: hardcoded keys, tokens, credentials, or certificates in code/config.
3. **Authentication & authorization**: missing checks, weak defaults, privilege issues.
4. **Data handling**: PII exposure, insecure deserialization, path traversal.
5. **Dependencies**: known-vulnerable packages, pinned versions, lockfiles.
6. **Config**: permissive CORS, debug mode, missing TLS, insecure headers.

Report each finding with file:line, severity, and a concrete remediation.
Never echo secrets into chat — redact them.
""",
    ),
    _skill(
        "api-design",
        "API Design Review",
        "Design or review a REST/HTTP API. Use when asked to design endpoints or review an API.",
        """When designing or reviewing an HTTP API:

1. **Resources**: model entities as nouns; use consistent plural collection names.
2. **Verbs**: keep methods semantic (GET/POST/PUT/PATCH/DELETE); avoid action verbs in URLs.
3. **Status codes**: use them meaningfully (200/201/204/400/401/403/404/409/422/500).
4. **Errors**: return a consistent error envelope with a machine-readable code.
5. **Pagination & filtering**: for list endpoints, document limit/offset and sort/filter params.
6. **Versioning**: state a versioning strategy (URL prefix vs header) and stick to it.
7. **Idempotency**: POST should be safe to retry for creating resources.

Present the endpoint table (method, path, request, response, errors) for review.
""",
        parameters=[
            {"name": "service_name", "description": "Name of the service being designed", "default": "api"},
            {"name": "style", "description": "API style preference (REST, JSON-RPC, GraphQL)", "default": "REST"},
        ],
    ),
    _skill(
        "git-hygiene",
        "Git Hygiene",
        "Inspect and clean up a repository: status, branches, history. Use when asked to check or tidy a git repo.",
        """Work through the repository with the git tools:

1. `git_status` — review the working tree and current branch.
2. `git_log` — read the last 10-20 commits for commit-message quality.
3. `git_branch` — list local branches; flag stale or unmerged ones.
4. `git_diff` — review uncommitted changes for accidental files or secrets.

Then report: branch state, stale branches, uncommitted work, and any secrets
or build artifacts that should be gitignored. Only stage/commit changes the
user asked for.
""",
        requires_tools=["git_status", "git_log", "git_branch", "git_diff"],
        requires_servers=["local-git"],
    ),
]


def load_skill_registry() -> List[Dict[str, Any]]:
    """Return the bundled curated skill registry."""
    return [dict(entry) for entry in CURATED]


def installed_skills(skills_dir: str | Path) -> List[str]:
    """Names of skills already present in the skills directory."""
    base = Path(skills_dir)
    if not base.exists():
        return []
    return [
        d.name for d in base.iterdir() if d.is_dir() and (d / "SKILL.md").exists()
    ]


def install_skill(
    skills_dir: str | Path,
    entry: Dict[str, Any],
    *,
    overwrite: bool = False,
) -> bool:
    """Install a registry entry into the skills directory."""
    return install_skill_file(
        skills_dir,
        entry["name"],
        entry["content"],
        overwrite=overwrite,
    )
