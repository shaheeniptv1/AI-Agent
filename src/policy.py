from __future__ import annotations

import fnmatch
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass
class PolicyDecision:
    action: str
    reason: str = ""


ALLOW = PolicyDecision("allow")


class PolicyEngine:
    """Allow/deny/require-approval rules for agent tool calls.

    Rules come from a dict or a JSON config file::

        {
          "deny_tools": ["git_commit"],
          "deny_commands": ["rm -rf", "git push .* --force"],
          "require_approval": ["git_checkout_branch"],
          "deny_paths": [{"tool": "write_file", "pattern": "*.key"}]
        }

    ``deny_commands`` patterns are regular expressions matched against the
    ``run_command`` command string. ``deny_paths`` patterns use fnmatch against
    the tool's ``path`` argument; ``tool`` may be omitted to apply to any tool.
    Denials fail closed; tools without a matching rule are allowed.
    """

    def __init__(
        self,
        rules: Optional[dict[str, Any]] = None,
        config_path: str | Path | None = None,
    ):
        self.rules: dict[str, Any] = dict(rules or {})
        if config_path is not None:
            path = Path(config_path)
            if path.exists():
                try:
                    self.rules.update(json.loads(path.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    self.rules = {}
        self.deny_tools: set[str] = set(self.rules.get("deny_tools", []))
        self.approve_tools: set[str] = set(self.rules.get("require_approval", []))
        self.deny_commands: list[re.Pattern[str]] = []
        for pattern in self.rules.get("deny_commands", []):
            try:
                self.deny_commands.append(re.compile(pattern))
            except re.error:
                continue
        self.deny_paths: list[dict[str, Any]] = list(self.rules.get("deny_paths", []))

    def check(self, tool_name: str, args: dict[str, Any]) -> PolicyDecision:
        if tool_name in self.deny_tools:
            return PolicyDecision("deny", f"{tool_name} is denied by policy")
        if tool_name in self.approve_tools:
            return PolicyDecision(
                "require_approval", f"{tool_name} requires user approval"
            )
        if tool_name == "run_command":
            command = args.get("command", "")
            for pattern in self.deny_commands:
                if pattern.search(command):
                    return PolicyDecision(
                        "deny", f"command blocked by policy: {command}"
                    )
        path = args.get("path")
        if isinstance(path, str) and path:
            for rule in self.deny_paths:
                if rule.get("tool") in (None, tool_name) and fnmatch.fnmatch(
                    path, rule.get("pattern", "")
                ):
                    return PolicyDecision(
                        "deny", f"{tool_name} on '{path}' blocked by policy"
                    )
        return ALLOW
