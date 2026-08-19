from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class WorkspaceMemory:
    """Append-only per-workspace memory persisted as a JSONL file.

    Entries are ``{"ts": ..., "kind": ..., "content": ...}`` lines. A bounded
    slice of the most recent entries is injected into the agent's system
    prompt so each session starts with what earlier sessions learned.
    """

    def __init__(
        self,
        path: str | Path,
        max_inject_entries: int = 20,
        max_inject_chars: int = 2000,
    ):
        self.path = Path(path)
        self.max_inject_entries = max_inject_entries
        self.max_inject_chars = max_inject_chars
        self._entries: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                if isinstance(entry, dict) and "content" in entry:
                    self._entries.append(entry)
        except OSError:
            self._entries = []

    def add(self, content: str, kind: str = "fact") -> None:
        """Append an entry and persist it to disk."""
        content = (content or "").strip()
        if not content:
            return
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "kind": kind,
            "content": content,
        }
        self._append_entry(entry)

    def add_preferences(self, preferences: list[dict[str, Any]]) -> int:
        """Append auto-learned preference entries, skipping duplicates.

        Each preference is ``{"category": ..., "content": ...}``. Entries whose
        normalized content is already stored are skipped, so repeating a
        preference across sessions never duplicates it. Returns how many were
        newly added.
        """
        existing = {entry.get("content", "").strip().lower() for entry in self._entries}
        added = 0
        for pref in preferences:
            content = str(pref.get("content", "")).strip()
            if not content or content.lower() in existing:
                continue
            entry = {
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "kind": "preference",
                "category": str(pref.get("category", "preference")),
                "content": content,
            }
            self._append_entry(entry)
            existing.add(content.lower())
            added += 1
        return added

    def _append_entry(self, entry: dict[str, Any]) -> None:
        self._entries.append(entry)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
        except OSError:
            pass

    def entries(self) -> list[dict[str, Any]]:
        """All entries in chronological order."""
        return list(self._entries)

    def to_prompt(self) -> str:
        """Most recent entries, newest first, bounded to fit the context."""
        lines: list[str] = []
        chars = 0
        for entry in reversed(self._entries):
            line = f"- [{entry.get('kind', 'fact')}] {entry.get('content', '')}"
            chars += len(line)
            if chars > self.max_inject_chars:
                break
            lines.append(line)
            if len(lines) >= self.max_inject_entries:
                break
        return "\n".join(lines)

    def format_recall(self, limit: int = 50) -> str:
        """Format entries for the recall tool, newest first."""
        lines: list[str] = []
        for entry in reversed(self._entries[-limit:]):
            lines.append(f"[{entry.get('kind', 'fact')}] {entry.get('content', '')}")
        return "\n".join(lines)
