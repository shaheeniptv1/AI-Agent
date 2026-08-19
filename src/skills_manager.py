from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional


class Skill:
    """Represents a loaded skill with its metadata and content."""

    def __init__(self, name: str, path: Path, content: str, metadata: Dict[str, Any]):
        self.name = name
        self.path = path
        self.content = content
        self.metadata = metadata

    @property
    def description(self) -> str:
        return self.metadata.get("description", "")

    @property
    def triggers(self) -> List[str]:
        return self.metadata.get("triggers", [])

    @property
    def version(self) -> str:
        return str(self.metadata.get("version", "1.0.0"))

    @property
    def required_tools(self) -> List[str]:
        return [str(t) for t in self.metadata.get("requires_tools", [])]

    @property
    def required_servers(self) -> List[str]:
        return [str(s) for s in self.metadata.get("requires_servers", [])]

    @property
    def parameters(self) -> List[Dict[str, Any]]:
        """Declared template parameters, each ``{name, description, default}``."""
        params = self.metadata.get("parameters", [])
        if not isinstance(params, list):
            return []
        return [
            {
                "name": str(p.get("name", "")),
                "description": str(p.get("description", "")),
                "default": p.get("default", ""),
            }
            for p in params
            if isinstance(p, dict) and p.get("name")
        ]

    def missing_dependencies(
        self,
        available_tools: Optional[List[str]] = None,
        available_servers: Optional[List[str]] = None,
    ) -> Dict[str, List[str]]:
        """Unmet required tools/servers given what the agent has available."""
        available_tools = available_tools or []
        available_servers = available_servers or []
        return {
            "tools": [t for t in self.required_tools if t not in available_tools],
            "servers": [s for s in self.required_servers if s not in available_servers],
        }

    def render(self, values: Dict[str, Any]) -> str:
        """Substitute ``{{name}}`` placeholders in the content with values.

        Unfilled parameters are replaced with their declared default (or left
        empty). Unknown keys are ignored.
        """
        result = self.content
        defaults = {p["name"]: p["default"] for p in self.parameters}
        for key in set(defaults) | set(values):
            value = values.get(key, defaults.get(key, ""))
            result = result.replace("{{" + key + "}}", str(value))
        return result


class SkillsManager:
    """Manages loading, creating, and versioning skills."""

    def __init__(self, skills_dir: str | Path = ".opencode/skills"):
        self.skills_dir = Path(skills_dir)
        self.skills: Dict[str, Skill] = {}

    def load_skills(self) -> Dict[str, Skill]:
        """Load all skills from the skills directory."""
        self.skills.clear()

        if not self.skills_dir.exists():
            return self.skills

        for skill_dir in self.skills_dir.iterdir():
            if not skill_dir.is_dir():
                continue

            skill_file = skill_dir / "SKILL.md"
            if not skill_file.exists():
                continue

            try:
                content = skill_file.read_text(encoding="utf-8")
                metadata = self._parse_metadata(content)
                skill = Skill(skill_dir.name, skill_dir, content, metadata)
                self.skills[skill_dir.name] = skill
            except Exception:
                continue

        return self.skills

    def _parse_metadata(self, content: str) -> Dict[str, Any]:
        """Parse metadata from skill file (frontmatter or first section)."""
        metadata: Dict[str, Any] = {"description": "", "triggers": []}

        lines = content.split("\n")
        if lines and lines[0].startswith("---"):
            # YAML frontmatter
            frontmatter_lines = []
            for line in lines[1:]:
                if line.strip() == "---":
                    break
                frontmatter_lines.append(line)

            try:
                import yaml

                parsed = yaml.safe_load("\n".join(frontmatter_lines)) or {}
                if isinstance(parsed, dict):
                    metadata.update(parsed)
            except Exception:
                pass
        else:
            # Extract description from first paragraph
            for line in lines:
                if line.strip() and not line.startswith("#"):
                    metadata["description"] = line.strip()
                    break

        return metadata

    def get_skill(self, name: str) -> Optional[Skill]:
        """Get a skill by name."""
        return self.skills.get(name)

    def get_all_skills(self) -> List[Skill]:
        """Get all loaded skills."""
        return list(self.skills.values())

    def get_skills_for_prompt(self) -> str:
        """Generate skill descriptions for the system prompt."""
        if not self.skills:
            return ""

        lines = ["\nAvailable skills:"]
        for skill in self.skills.values():
            lines.append(f"- {skill.name} (v{skill.version}): {skill.description}")
            if skill.triggers:
                lines.append(f"  Triggers: {', '.join(skill.triggers)}")
        return "\n".join(lines)

    def create_skill(
        self,
        name: str,
        description: str,
        content: str = "",
        *,
        version: str = "1.0.0",
        requires_tools: Optional[List[str]] = None,
        requires_servers: Optional[List[str]] = None,
        parameters: Optional[List[Dict[str, Any]]] = None,
    ) -> Path:
        """Create a new skill with frontmatter metadata."""
        skill_dir = self.skills_dir / name
        skill_dir.mkdir(parents=True, exist_ok=True)

        metadata: Dict[str, Any] = {
            "description": description,
            "triggers": [],
            "version": version,
        }
        if requires_tools:
            metadata["requires_tools"] = list(requires_tools)
        if requires_servers:
            metadata["requires_servers"] = list(requires_servers)
        if parameters:
            metadata["parameters"] = list(parameters)

        skill_file = skill_dir / "SKILL.md"
        frontmatter = self._format_frontmatter(metadata)
        skill_file.write_text(
            f"{frontmatter}\n# {name}\n\n{content}", encoding="utf-8"
        )
        self.load_skills()
        return skill_file

    @staticmethod
    def _format_frontmatter(metadata: Dict[str, Any]) -> str:
        try:
            import yaml

            body = yaml.safe_dump(metadata, allow_unicode=True, sort_keys=False).strip()
        except Exception:
            body = "\n".join(
                f"{key}: {value}" for key, value in metadata.items()
            )
        return f"---\n{body}\n---"

    def render_skill(self, name: str, values: Dict[str, Any]) -> Optional[str]:
        """Render a skill's content with parameter values (None if unknown)."""
        skill = self.get_skill(name)
        return skill.render(values) if skill else None

    # -- Git-backed versioning -------------------------------------------------

    def _git(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(self.skills_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    def is_git_repo(self) -> bool:
        """True when the skills directory lives inside a git repository.

        Returns False (without shelling out) when the skills directory does
        not yet exist, so callers that run before the directory is created
        (e.g. the skills UI on first launch) don't crash with a
        platform-specific error from subprocess failing to set a missing cwd.
        """
        if not self.skills_dir.is_dir():
            return False
        return self._git("rev-parse", "--is-inside-work-tree").returncode == 0

    def git_status(self) -> str:
        """Short git status of the skills directory ("" if clean or not a repo)."""
        if not self.is_git_repo():
            return ""
        proc = self._git("status", "--short", "--branch")
        if proc.returncode != 0:
            return ""
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        changes = [ln for ln in lines if not ln.startswith("##")]
        return "\n".join(changes)

    def git_commit(self, message: str) -> bool:
        """Stage and commit the skills directory in its repository."""
        if not self.is_git_repo():
            return False
        self._git("add", "-A", "--", ".")
        proc = self._git("commit", "-m", message)
        return proc.returncode == 0

    def git_commit_skill(self, name: str, message: str) -> bool:
        """Commit a single skill directory (stages just that skill)."""
        skill = self.get_skill(name)
        if skill is None or not self.is_git_repo():
            return False
        rel = skill.path.relative_to(self.skills_dir.resolve()).as_posix()
        self._git("add", "--", rel)
        proc = self._git("commit", "-m", message)
        return proc.returncode == 0


def install_skill_file(
    skills_dir: str | Path,
    name: str,
    content: str,
    *,
    overwrite: bool = False,
) -> bool:
    """Write a skill's SKILL.md into ``skills_dir/name``.

    Returns True when written. Refuses (returns False) when the skill already
    exists and ``overwrite`` is not set.
    """
    dest = Path(skills_dir) / name / "SKILL.md"
    if dest.exists() and not overwrite:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8")
    return True


def remove_skill_dir(skills_dir: str | Path, name: str) -> bool:
    """Remove a skill directory (True if it existed)."""
    target = Path(skills_dir) / name
    if not target.exists():
        return False
    shutil.rmtree(target)
    return True
