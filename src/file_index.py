from __future__ import annotations

import fnmatch
import os
import re
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules"}

MAX_GREP_FILE_SIZE = 512_000  # files larger than this are skipped by grep_files


def norm_rel(path: str | Path) -> str:
    """Normalize a path to forward slashes (portable index keys)."""
    return str(path).replace(os.sep, "/")


def _depth_key(rel: str) -> tuple[int, str]:
    """Sort key ordering shallower paths first, then alphabetically."""
    return (rel.count("/"), rel.lower())


@dataclass
class FileEntry:
    rel_path: str  # workspace-relative path, forward slashes
    size: int
    mtime: float
    is_dir: bool = False
    is_binary: bool = False


@dataclass
class GrepMatch:
    rel_path: str
    line: int
    text: str


class FileIndex:
    """Thread-safe background file index for a workspace.

    Walks the workspace once (typically on a background thread) and keeps the
    entry table incrementally fresh by comparing size and mtime on later
    scans. Searches and directory listings read only the in-memory table, so
    they never touch the filesystem. Binary detection is cached, which makes
    repeat listings and grep operations dramatically faster than the previous
    per-call filesystem walk.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self._lock = threading.RLock()
        self._entries: dict[str, FileEntry] = {}
        self._dirs: list[str] = []
        self._built_at: float = 0.0

    # -- indexing ----------------------------------------------------------

    def _iter_files(self) -> Iterator[Path]:
        """Yield every workspace path (dirs and files) in a stable order."""
        for item in sorted(self.root.rglob("*"), key=lambda p: str(p).lower()):
            if any(part in SKIP_DIRS for part in item.parts):
                continue
            yield item

    @staticmethod
    def _is_binary(path: Path) -> bool:
        """Heuristic binary detection: a null byte in the first 1 KB."""
        try:
            with path.open("rb") as fh:
                return b"\x00" in fh.read(1024)
        except OSError:
            return False

    def refresh(self) -> int:
        """Rescan the workspace, adding/updating/removing entries as needed.

        Returns the number of files added, changed, or removed. Directories
        are re-collected each pass since they are cheap to stat.
        """
        with self._lock:
            existing = dict(self._entries)
        current: set[str] = set()
        dirs: list[str] = []
        changed = 0
        for item in self._iter_files():
            try:
                rel = norm_rel(item.relative_to(self.root))
            except ValueError:
                continue
            if item.is_dir():
                dirs.append(rel)
                continue
            current.add(rel)
            try:
                st = item.stat()
            except OSError:
                continue
            prev = existing.get(rel)
            if (
                prev is None
                or prev.size != st.st_size
                or prev.mtime != st.st_mtime
            ):
                existing[rel] = FileEntry(
                    rel_path=rel,
                    size=st.st_size,
                    mtime=st.st_mtime,
                    is_dir=False,
                    is_binary=self._is_binary(item),
                )
                changed += 1
        for rel in list(existing):
            if rel not in current:
                del existing[rel]
                changed += 1
        with self._lock:
            self._entries = existing
            self._dirs = sorted(dirs)
            self._built_at = time.time()
        return changed

    def build(self) -> int:
        """Full rebuild from scratch. Returns the number of files indexed."""
        with self._lock:
            self._entries = {}
        return self.refresh()

    def ensure_built(self) -> int:
        """Index the workspace on first use; refresh afterwards."""
        with self._lock:
            built = self._built_at > 0.0
        return self.refresh() if built else self.build()

    # -- lookups ------------------------------------------------------------

    @property
    def is_built(self) -> bool:
        with self._lock:
            return self._built_at > 0.0

    def stats(self) -> dict[str, int]:
        """Return file/dir counts and the last build time (epoch seconds)."""
        with self._lock:
            return {
                "files": len(self._entries),
                "dirs": len(self._dirs),
                "built_at": int(self._built_at),
            }

    def search_files(self, query: str, limit: int = 100) -> list[FileEntry]:
        """Find files whose relative path matches a case-insensitive query.

        A query containing ``*``, ``?`` or ``[...]`` is matched as a glob
        against the full relative path; anything else is a plain substring.
        Results are sorted by directory depth first so shallow files rank
        highest. Empty queries return nothing.
        """
        query = query.strip()
        if not query:
            return []
        with self._lock:
            entries = list(self._entries.values())
        has_glob = any(ch in query for ch in "*?[")
        if has_glob:
            pattern = norm_rel(query).lower()
            hits = [
                e
                for e in entries
                if not e.is_dir
                and fnmatch.fnmatchcase(e.rel_path.lower(), pattern)
            ]
        else:
            needle = query.lower()
            hits = [
                e
                for e in entries
                if not e.is_dir and needle in e.rel_path.lower()
            ]
        hits.sort(key=lambda e: (e.rel_path.count("/"), e.rel_path.lower()))
        return hits[: max(1, int(limit))]

    def grep_files(
        self,
        pattern: str,
        limit: int = 50,
        max_file_size: int = MAX_GREP_FILE_SIZE,
    ) -> list[GrepMatch]:
        """Search file contents for a regular expression.

        Uses the index to skip binary and oversized files without reading
        them. Only the first ``limit`` matches are returned.
        """
        limit = max(1, int(limit))
        if not pattern.strip():
            return []
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error:
            raise
        with self._lock:
            entries = list(self._entries.values())
        matches: list[GrepMatch] = []
        for entry in sorted(entries, key=lambda e: e.rel_path.lower()):
            if entry.is_dir or entry.is_binary or entry.size > max_file_size:
                continue
            full_path = (self.root / entry.rel_path).resolve()
            try:
                text = full_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for lineno, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    matches.append(GrepMatch(entry.rel_path, lineno, line))
                    if len(matches) >= limit:
                        return matches
        return matches

    def list_dir(self, prefix: str = "", limit: int = 500) -> list[str]:
        """Format entries under ``prefix`` like the legacy ``list_files`` tool.

        Directories end with ``/`` and binary files are marked ``[binary]``.
        Returns at most ``limit`` lines.
        """
        prefix = norm_rel(prefix).strip("/")
        prefix = "" if prefix == "." else prefix
        with self._lock:
            entries = list(self._entries.values())
            dirs = list(self._dirs)
        lines: list[str] = []
        for rel in sorted(dirs, key=_depth_key):
            if not prefix or rel.startswith(prefix + "/"):
                lines.append(rel + "/")
        for entry in sorted(entries, key=lambda e: _depth_key(e.rel_path)):
            if not prefix or entry.rel_path.startswith(prefix + "/"):
                marker = " [binary]" if entry.is_binary else ""
                lines.append(entry.rel_path + marker)
            if len(lines) >= limit:
                break
        if len(lines) >= limit:
            lines.append(f"... truncated at {limit} entries")
        return lines
