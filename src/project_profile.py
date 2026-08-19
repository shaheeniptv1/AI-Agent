from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ProjectProfile:
    """Per-workspace settings that tell the agent how this project works."""

    name: str = ""
    test_command: str = ""
    lint_command: str = ""
    build_command: str = ""
    ignore_patterns: list[str] = field(default_factory=list)
    notes: str = ""

    @staticmethod
    def load(path: str | Path) -> Optional[ProjectProfile]:
        """Load a profile from a JSON file, or None when missing or invalid."""
        profile_path = Path(path)
        if not profile_path.exists():
            return None
        try:
            data = json.loads(profile_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        ignore = data.get("ignore_patterns", [])
        return ProjectProfile(
            name=str(data.get("name", "")),
            test_command=str(data.get("test_command", "")),
            lint_command=str(data.get("lint_command", "")),
            build_command=str(data.get("build_command", "")),
            ignore_patterns=(
                [str(p) for p in ignore] if isinstance(ignore, list) else []
            ),
            notes=str(data.get("notes", "")),
        )

    def to_prompt(self) -> str:
        """Format the profile for inclusion in the system prompt."""
        lines: list[str] = []
        if self.name:
            lines.append(f"Project: {self.name}")
        for label, command in (
            ("Test command", self.test_command),
            ("Lint command", self.lint_command),
            ("Build command", self.build_command),
        ):
            if command:
                lines.append(f"{label}: {command}")
        if self.ignore_patterns:
            lines.append(f"Ignore patterns: {', '.join(self.ignore_patterns)}")
        if self.notes:
            lines.append(f"Notes: {self.notes}")
        return "\n".join(lines)
