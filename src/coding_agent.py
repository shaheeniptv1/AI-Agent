from __future__ import annotations

import difflib
import json
import logging
import os
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from src.import_management import (
    insert_import,
    missing_names,
    stdlib_import,
    unused_imports,
)
from src.memory import WorkspaceMemory
from src.pr_creation import (
    create_pull_request,
    current_branch,
    default_branch,
    draft_body,
    parse_remote_url,
    remote_url,
)
from src.project_profile import ProjectProfile
from src.tool_call import (
    ToolCallParseResult,
    parse_tool_call as parse_tool_call_typed,
    parse_tool_call_result,
)

try:
    from src.file_index import FileIndex, GrepMatch
except ImportError:
    FileIndex = None  # type: ignore[assignment,misc]
    GrepMatch = None  # type: ignore[assignment,misc]

try:
    from src.mcp_client import MCPClient
    from src.skills_manager import SkillsManager
    from src.ast_tools import ASTTools

    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False
    MCPClient = None  # type: ignore[assignment,misc]
    SkillsManager = None  # type: ignore[assignment,misc]
    ASTTools = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)


@dataclass
class ToolResult:
    """Result of a workspace tool call, with ok flag and output text."""

    ok: bool
    output: str = ""


class WorkspaceError(Exception):
    """Raised when a path escapes the workspace."""


def make_diff(path: str, old_content: str, new_content: str) -> str:
    """Return a unified diff between old and new content."""
    if old_content == new_content:
        return ""
    old_lines = old_content.splitlines(keepends=True)
    new_lines = new_content.splitlines(keepends=True)
    return "\n".join(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            n=3,
        )
    )


def parse_tool_call(text: str) -> tuple[str, dict[str, Any]] | None:
    """Parse a strict or fenced JSON tool call from model output.

    Implemented on top of :func:`src.tool_call.parse_tool_call`, which
    validates candidates through the Pydantic ``ToolCall`` model. Kept in this
    module for backward compatibility with UI callers.
    """
    return parse_tool_call_typed(text)


class WorkspaceTools:
    """Small, workspace-confined toolset exposed to the model."""

    def __init__(
        self,
        root: str | Path,
        command_timeout: int = 60,
        file_index: Any | None = None,
    ):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.command_timeout = command_timeout
        self._ast_tools: ASTTools | None = None
        if ASTTools is not None:
            self._ast_tools = ASTTools(self.root)
        # Reuse a background-built index when one exists for this workspace so
        # the first tool call does not trigger a full filesystem walk.
        if FileIndex is not None and file_index is not None:
            self._file_index = (
                file_index
                if getattr(file_index, "root", None) == self.root
                else FileIndex(self.root)
            )
        elif FileIndex is not None:
            self._file_index = FileIndex(self.root)
        else:
            self._file_index = None

    def resolve(self, relative_path: str) -> Path:
        candidate = (self.root / relative_path).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise WorkspaceError(f"Path escapes workspace: {relative_path}") from exc
        return candidate

    @staticmethod
    def _is_binary(path: Path) -> bool:
        """Heuristic binary detection: a null byte in the first 1 KB."""
        try:
            with path.open("rb") as fh:
                return b"\x00" in fh.read(1024)
        except OSError:
            return False

    def list_files(self, path: str = ".") -> ToolResult:
        try:
            target = self.resolve(path)
            if not target.exists():
                return ToolResult(False, f"Not found: {path}")
            if target.is_file():
                marker = " [binary]" if self._is_binary(target) else ""
                return ToolResult(True, str(target.relative_to(self.root)) + marker)
            if self._file_index is None:
                return ToolResult(False, "File index unavailable")
            self._file_index.ensure_built()
            rel = str(target.relative_to(self.root)) if target != self.root else ""
            entries = self._file_index.list_dir(rel, limit=500)
            if not entries:
                return ToolResult(True, "(empty workspace)")
            return ToolResult(True, "\n".join(entries))
        except Exception as exc:
            return ToolResult(False, str(exc))

    def search_files(self, query: str, limit: int = 100) -> ToolResult:
        """Find files by name/substring/glob using the workspace file index.

        The query is matched case-insensitively against the workspace-relative
        path; ``*``, ``?`` and ``[...]`` are treated as glob wildcards.
        """
        try:
            if self._file_index is None:
                return ToolResult(False, "File index unavailable")
            self._file_index.ensure_built()
            query = str(query or "").strip()
            if not query:
                return ToolResult(False, "search_files requires a non-empty 'query'")
            hits = self._file_index.search_files(query, limit=int(limit or 100))
            if not hits:
                return ToolResult(True, f"No files match: {query}")
            lines = [f"Found {len(hits)} file(s) matching '{query}':"]
            for entry in hits:
                marker = " [binary]" if entry.is_binary else ""
                lines.append(f"  {entry.rel_path}{marker}")
            return ToolResult(True, "\n".join(lines))
        except Exception as exc:
            return ToolResult(False, str(exc))

    def grep_files(self, pattern: str, limit: int = 50) -> ToolResult:
        """Search file contents for a regex, skipping binary/oversized files."""
        try:
            if self._file_index is None:
                return ToolResult(False, "File index unavailable")
            self._file_index.ensure_built()
            pattern = str(pattern or "")
            if not pattern.strip():
                return ToolResult(False, "grep_files requires a non-empty 'pattern'")
            import re as _re

            try:
                _re.compile(pattern)
            except _re.error as exc:
                return ToolResult(False, f"Invalid regular expression: {exc}")
            matches = self._file_index.grep_files(
                pattern, limit=int(limit or 50)
            )
            if not matches:
                return ToolResult(True, f"No matches for: {pattern}")
            lines = [f"Found {len(matches)} match(es) for '{pattern}':"]
            for m in matches:
                text = m.text.strip()
                if len(text) > 200:
                    text = text[:200] + "…"
                lines.append(f"  {m.rel_path}:{m.line}: {text}")
            return ToolResult(True, "\n".join(lines))
        except Exception as exc:
            return ToolResult(False, str(exc))

    def read_file(
        self,
        path: str,
        start_line: int | None = None,
        line_count: int | None = None,
    ) -> ToolResult:
        """Read a file, paging large files in chunks.

        Files up to 1 MB are returned in full unless a line range is requested.
        Larger files are read in chunks: the first chunk (default 500 lines) is
        returned with a header explaining how to continue, and ``start_line`` /
        ``line_count`` select any line range explicitly.
        """
        try:
            target = self.resolve(path)
            if not target.is_file():
                return ToolResult(False, f"Not a file: {path}")
            if start_line is not None:
                try:
                    start_line = int(start_line)
                except (TypeError, ValueError):
                    start_line = None
            if line_count is not None:
                try:
                    line_count = int(line_count)
                except (TypeError, ValueError):
                    line_count = None
            size = target.stat().st_size
            if self._is_binary(target):
                return ToolResult(
                    False,
                    f"Binary file ({size} bytes); cannot read as text: {path}",
                )
            text = target.read_text(encoding="utf-8")
            if size <= 1_000_000 and start_line is None:
                return ToolResult(True, text)
            lines = text.splitlines()
            total = len(lines)
            start = max(1, start_line if start_line is not None else 1)
            count = max(1, line_count if line_count is not None else 500)
            end = min(total, start + count - 1)
            if start > total:
                return ToolResult(
                    True, f"(File has only {total} lines; requested start line {start})"
                )
            chunk = "\n".join(lines[start - 1 : end])
            if size > 1_000_000 and start_line is None:
                header = (
                    f"(Large file: {size // 1024} KB, {total} lines. Showing lines "
                    f"1-{end}. Use read_file with start_line and line_count to read "
                    f"further.)\n"
                )
            else:
                header = f"(Showing lines {start}-{end} of {total})\n"
            return ToolResult(True, header + chunk)
        except Exception as exc:
            return ToolResult(False, str(exc))

    def read_raw_text(self, path: str) -> str:
        """Return the full file text, or an empty string when absent.

        Used internally for diffs and previews so large files are not affected
        by the chunked read_file behavior.
        """
        try:
            target = self.resolve(path)
            if not target.is_file():
                return ""
            if self._is_binary(target):
                return ""
            return target.read_text(encoding="utf-8")
        except Exception:
            return ""

    def write_file(self, path: str, content: str) -> ToolResult:
        try:
            target = self.resolve(path)
            # Refuse to overwrite a binary file with text: that would corrupt
            # images, pickles, etc. The model should edit text files only.
            if target.exists() and self._is_binary(target):
                return ToolResult(
                    False,
                    f"Refusing to overwrite binary file with text: {path}",
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return ToolResult(True, f"Wrote {len(content)} characters to {path}")
        except Exception as exc:
            return ToolResult(False, str(exc))

    def preview_write(self, path: str, content: str) -> str:
        target = self.resolve(path)
        old_content = target.read_text(encoding="utf-8") if target.exists() else ""
        return make_diff(path, old_content, content)

    def replace_in_file(self, path: str, old: str, new: str) -> ToolResult:
        try:
            if old == "":
                return ToolResult(
                    False,
                    "replace_in_file requires a non-empty 'old' string; "
                    "refusing to insert text at every position.",
                )
            target = self.resolve(path)
            if self._is_binary(target):
                return ToolResult(False, f"Binary file; cannot edit as text: {path}")
            text = target.read_text(encoding="utf-8")
            count = text.count(old)
            if count == 0:
                return ToolResult(False, "Exact text was not found")
            target.write_text(text.replace(old, new), encoding="utf-8")
            return ToolResult(True, f"Replaced {count} occurrence(s) in {path}")
        except Exception as exc:
            return ToolResult(False, str(exc))

    def preview_replace(self, path: str, old: str, new: str) -> str:
        target = self.resolve(path)
        text = target.read_text(encoding="utf-8")
        if old not in text:
            return ""
        return make_diff(path, text, text.replace(old, new))

    def run_command(self, command: str) -> ToolResult:
        try:
            # Tokenize the command into argv. On Windows, shlex's posix mode
            # treats backslashes as escapes and strips quotes, which mangles
            # native Windows paths (e.g. dir "C:\foo"). We split with
            # posix=False (backslashes stay literal) and then strip a single
            # pair of surrounding quotes from each token, preserving the
            # quote-stripping behavior users expect while keeping Windows
            # paths intact. Off-Windows keeps the original posix behavior.
            is_windows = sys.platform == "win32"

            def _split(cmd: str) -> list[str]:
                tokens = shlex.split(cmd, posix=not is_windows)
                if not is_windows:
                    return tokens
                cleaned: list[str] = []
                for tok in tokens:
                    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ("'", '"'):
                        tok = tok[1:-1]
                    cleaned.append(tok)
                return cleaned

            args = _split(command)
            if not args:
                return ToolResult(False, "Empty command")
            completed = subprocess.run(
                args,
                cwd=self.root,
                shell=False,
                capture_output=True,
                text=True,
                timeout=self.command_timeout,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
            output = (completed.stdout + completed.stderr).strip()
            if len(output) > 20_000:
                output = output[-20_000:] + "\n... output truncated"
            return ToolResult(
                completed.returncode == 0,
                f"Exit code: {completed.returncode}\n{output}",
            )
        except subprocess.TimeoutExpired:
            return ToolResult(False, f"Command timed out after {self.command_timeout}s")
        except Exception as exc:
            return ToolResult(False, str(exc))

    def _git(self, *args: str) -> ToolResult:
        """Run a git command in the workspace; report cleanly when not a repo."""
        try:
            completed = subprocess.run(
                ["git", *args],
                cwd=self.root,
                shell=False,
                capture_output=True,
                text=True,
                timeout=self.command_timeout,
                env={
                    **os.environ,
                    "PYTHONIOENCODING": "utf-8",
                    # Stop git from discovering a repository above the workspace,
                    # so a non-repo workspace fails cleanly instead of leaking
                    # parent-directory repo state into the tool results.
                    "GIT_CEILING_DIRECTORIES": str(self.root.parent),
                },
            )
            output = (completed.stdout + completed.stderr).strip()
            if len(output) > 20_000:
                output = output[-20_000:] + "\n... output truncated"
            return ToolResult(
                completed.returncode == 0,
                f"Exit code: {completed.returncode}\n{output}",
            )
        except subprocess.TimeoutExpired:
            return ToolResult(
                False, f"git command timed out after {self.command_timeout}s"
            )
        except FileNotFoundError:
            return ToolResult(False, "git is not installed or not on PATH")
        except Exception as exc:
            return ToolResult(False, str(exc))

    def git_status(self) -> ToolResult:
        """Short status with branch name; fails cleanly outside a git repo."""
        return self._git("status", "--short", "--branch")

    def git_diff(self, path: str = "") -> ToolResult:
        """Unified diff of uncommitted changes, optionally for one path."""
        if path:
            try:
                self.resolve(path)
            except WorkspaceError as exc:
                return ToolResult(False, str(exc))
            return self._git("diff", "--", path)
        return self._git("diff")

    def git_log(self, count: int = 10) -> ToolResult:
        """Recent commit history as oneline entries."""
        if count < 1:
            count = 1
        return self._git("log", "--oneline", "-n", str(count))

    def git_commit(self, message: str) -> ToolResult:
        """Stage all changes and commit with the given message."""
        if not message.strip():
            return ToolResult(False, "Commit message cannot be empty")
        staged = self._git("add", "-A")
        if not staged.ok:
            return staged
        return self._git("commit", "-m", message)

    _BRANCH_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")

    def git_branch(self) -> ToolResult:
        """List local branches, marking the current one with *."""
        return self._git("branch", "--list")

    def git_checkout_branch(self, name: str, create: bool = False) -> ToolResult:
        """Switch to an existing branch, or create and switch when create=True."""
        if not self._BRANCH_NAME_RE.match(name):
            return ToolResult(False, f"Invalid branch name: {name!r}")
        if create:
            return self._git("checkout", "-b", name)
        return self._git("checkout", name)

    def create_pr(
        self,
        title: str = "",
        body: str = "",
        summary: str = "",
        head: str = "",
        base: str = "",
    ) -> ToolResult:
        """Create a GitHub PR from the workspace's origin remote and current branch.

        The description is taken from ``body`` when provided, otherwise drafted
        from ``summary`` (a conversation summary) or from the recent commit
        history. Requires GITHUB_TOKEN (or GITHUB_API_URL for Enterprise).
        """
        repo = parse_remote_url(remote_url(self.root) or "")
        if repo is None:
            return ToolResult(
                False,
                "No GitHub origin remote found for this workspace; "
                "cannot determine owner/repo.",
            )
        owner, repo_name = repo
        head = head.strip() or current_branch(self.root) or ""
        base = base.strip() or default_branch(self.root)
        if not title.strip():
            return ToolResult(
                False, "PR title is required (pass title or commit with a message first)"
            )
        if not head or not base:
            return ToolResult(False, "Could not determine head/base branches")
        if not body.strip():
            if summary.strip():
                body = f"## Summary\n\n{summary.strip()}"
            else:
                body = draft_body(self.root)
        try:
            result = create_pull_request(owner, repo_name, title, body, head, base)
        except Exception as exc:
            return ToolResult(False, str(exc))
        return ToolResult(
            True,
            f"Created PR #{result['number']}: {result['title']}\n{result['url']}",
        )

    def _ast(self) -> ASTTools | None:
        """Lazily create and reuse the AST tools instance."""
        if self._ast_tools is None and ASTTools is not None:
            self._ast_tools = ASTTools(self.root)
        return self._ast_tools

    def get_imports(self, file_path: str) -> ToolResult:
        try:
            ast = self._ast()
            return (
                ToolResult(True, ast.get_imports(file_path))
                if ast
                else ToolResult(False, "AST tools unavailable")
            )
        except Exception as exc:
            return ToolResult(False, str(exc))

    def get_callers(self, file_path: str) -> ToolResult:
        try:
            ast = self._ast()
            return (
                ToolResult(True, ast.get_callers(file_path))
                if ast
                else ToolResult(False, "AST tools unavailable")
            )
        except Exception as exc:
            return ToolResult(False, str(exc))

    def get_callees(self, file_path: str) -> ToolResult:
        try:
            ast = self._ast()
            return (
                ToolResult(True, ast.get_callees(file_path))
                if ast
                else ToolResult(False, "AST tools unavailable")
            )
        except Exception as exc:
            return ToolResult(False, str(exc))

    def get_dependency_graph(self) -> ToolResult:
        try:
            ast = self._ast()
            return (
                ToolResult(True, ast.get_dependency_graph())
                if ast
                else ToolResult(False, "AST tools unavailable")
            )
        except Exception as exc:
            return ToolResult(False, str(exc))

    def find_symbol(self, name: str) -> ToolResult:
        try:
            ast = self._ast()
            return (
                ToolResult(True, ast.find_symbol(name))
                if ast
                else ToolResult(False, "AST tools unavailable")
            )
        except Exception as exc:
            return ToolResult(False, str(exc))

    def find_symbols(self, pattern: str) -> ToolResult:
        try:
            ast = self._ast()
            return (
                ToolResult(True, ast.find_symbols(pattern))
                if ast
                else ToolResult(False, "AST tools unavailable")
            )
        except Exception as exc:
            return ToolResult(False, str(exc))

    def get_definition(self, name: str, file_path: str = "") -> ToolResult:
        try:
            ast = self._ast()
            return (
                ToolResult(True, ast.get_definition(name, file_path))
                if ast
                else ToolResult(False, "AST tools unavailable")
            )
        except Exception as exc:
            return ToolResult(False, str(exc))

    def find_references(self, name: str) -> ToolResult:
        try:
            ast = self._ast()
            return (
                ToolResult(True, ast.find_references(name))
                if ast
                else ToolResult(False, "AST tools unavailable")
            )
        except Exception as exc:
            return ToolResult(False, str(exc))

    def get_file_symbols(self, file_path: str) -> ToolResult:
        try:
            ast = self._ast()
            return (
                ToolResult(True, ast.get_file_symbols(file_path))
                if ast
                else ToolResult(False, "AST tools unavailable")
            )
        except Exception as exc:
            return ToolResult(False, str(exc))

    def index_workspace(self) -> ToolResult:
        try:
            ast = self._ast()
            return (
                ToolResult(True, ast.index_workspace())
                if ast
                else ToolResult(False, "AST tools unavailable")
            )
        except Exception as exc:
            return ToolResult(False, str(exc))

    def find_tests(self, file_path: str) -> ToolResult:
        """Find test files related to a source file.

        Matches by name (``test_<name>.py`` / ``<name>_test.py`` in the same
        directory or a ``tests/`` directory) and by imports (test files that
        import the module). Returns workspace-relative paths, one per line.
        """
        try:
            target = self.resolve(file_path)
            if not target.exists():
                return ToolResult(False, f"Not found: {file_path}")
            if target.is_dir():
                return ToolResult(False, f"Not a file: {file_path}")
            stem = target.stem
            found: list[str] = []

            def add(path: Path) -> None:
                rel = str(path.relative_to(self.root)).replace("\\", "/")
                if rel not in found:
                    found.append(rel)

            # 1. Name-based candidates in the same directory or tests/ dirs.
            test_dirs = [target.parent, target.parent / "tests"]
            if (self.root / "tests").is_dir():
                test_dirs.append(self.root / "tests")
            for directory in test_dirs:
                for pattern in (f"test_{stem}.py", f"{stem}_test.py"):
                    candidate = directory / pattern
                    if candidate.is_file():
                        add(candidate)

            # 2. Import-based scan across workspace test files.
            tokens = [stem]
            rel_path = target.relative_to(self.root)
            if target.suffix == ".py":
                tokens.append(str(rel_path).replace("\\", "/")[:-3].replace("/", "."))
            import_re = re.compile(
                "|".join(
                    rf"(?:from\s+{re.escape(token)}\b|import\s+{re.escape(token)}\b)"
                    for token in tokens
                )
            )
            skip_dirs = {".git", ".venv", "venv", "__pycache__", "node_modules"}
            for item in sorted(self.root.rglob("*.py")):
                if any(part in skip_dirs for part in item.parts):
                    continue
                if item == target:
                    continue
                base = item.stem
                is_test = (
                    base.startswith("test_")
                    or base.endswith("_test")
                    or "tests" in item.parts
                    or "test" in item.parts
                )
                if not is_test:
                    continue
                if item.stat().st_size > 512_000:
                    continue
                text = item.read_text(encoding="utf-8", errors="replace")
                if import_re.search(text):
                    add(item)

            if not found:
                return ToolResult(True, f"No related test files found for {file_path}.")
            return ToolResult(True, "\n".join(found))
        except Exception as exc:
            return ToolResult(False, str(exc))

    def typecheck(self, path: str = "") -> ToolResult:
        """Run pyright over the workspace (or a single file) and report type errors."""
        try:
            argv = ["pyright", "--outputjson"]
            if path:
                self.resolve(path)
                argv.append(path)
            else:
                argv.append(str(self.root))
            completed = subprocess.run(
                argv,
                cwd=self.root,
                shell=False,
                capture_output=True,
                text=True,
                timeout=min(self.command_timeout, 120),
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
        except FileNotFoundError:
            return ToolResult(
                False,
                "pyright is not installed. Install it with `pip install pyright` "
                "(it ships a bundled Node binary) or `npm install -g pyright`.",
            )
        except subprocess.TimeoutExpired:
            return ToolResult(
                False, f"pyright timed out after {min(self.command_timeout, 120)}s"
            )
        except Exception as exc:
            return ToolResult(False, str(exc))

        try:
            data = json.loads(completed.stdout or "{}")
        except json.JSONDecodeError:
            output = (completed.stdout + completed.stderr).strip()
            if not output:
                return ToolResult(False, "pyright produced no output")
            return ToolResult(completed.returncode == 0, output)

        summary = data.get("summary", {}) or {}
        errors = int(summary.get("errorCount", 0) or 0)
        warnings = int(summary.get("warningCount", 0) or 0)
        diagnostics = data.get("generalDiagnostics", []) or []
        if not diagnostics and errors == 0 and warnings == 0:
            return ToolResult(True, "pyright: no type errors or warnings.")
        lines = [f"pyright: {errors} error(s), {warnings} warning(s)."]
        for diagnostic in diagnostics[:30]:
            severity = diagnostic.get("severity", "information")
            start = (diagnostic.get("range", {}) or {}).get("start", {}) or {}
            file = diagnostic.get("file", "")
            try:
                rel = os.path.relpath(file, self.root)
            except ValueError:
                rel = file
            line_no = int(start.get("line", 0) or 0) + 1
            message = (diagnostic.get("message") or "").splitlines()[0]
            lines.append(f"  {severity}: {rel}:{line_no} {message}")
        if len(diagnostics) > 30:
            lines.append(f"  ... and {len(diagnostics) - 30} more")
        return ToolResult(errors == 0, "\n".join(lines))

    def _module_for_file(self, rel_path: str) -> str | None:
        """Turn a workspace-relative file path into an importable module path."""
        path = Path(rel_path)
        parts = (
            path.parts[:-1] if path.name == "__init__.py" else path.with_suffix("").parts
        )
        cleaned = [p for p in parts if p and p != "."]
        return ".".join(cleaned) if cleaned else None

    def _resolve_import_for(self, name: str) -> str | None:
        """Find the import statement that binds ``name``.

        Looks for a top-level function/class definition in the workspace first
        (via the AST index), falling back to a standard-library module.
        """
        if self._ast_tools is not None:
            self._ast_tools.ensure_indexed()
            for symbol in self._ast_tools.index.find_symbol(name):
                if symbol.kind in {"function", "class"}:
                    module = self._module_for_file(symbol.file_path)
                    if module:
                        return f"from {module} import {name}"
        return stdlib_import(name)

    def detect_missing_imports(self, file_path: str) -> ToolResult:
        """Report missing (with suggested imports) and unused imports in a file."""
        try:
            target = self.resolve(file_path)
            if not target.is_file():
                return ToolResult(False, f"Not a file: {file_path}")
            if target.suffix != ".py":
                return ToolResult(False, f"Not a Python file: {file_path}")
            content = target.read_text(encoding="utf-8")
        except WorkspaceError as exc:
            return ToolResult(False, str(exc))
        except Exception as exc:
            return ToolResult(False, f"Could not read {file_path}: {exc}")

        suggestions = [
            (name, self._resolve_import_for(name)) for name in missing_names(content)
        ]
        unused = unused_imports(content)
        lines = [f"Import analysis for {file_path}:"]
        if suggestions:
            lines.append(f"{len(suggestions)} undefined name(s):")
            for name, statement in suggestions:
                resolution = statement or "no workspace/stdlib match found"
                lines.append(f"  {name} -> {resolution}")
        else:
            lines.append("No missing imports detected.")
        if unused:
            lines.append(f"{len(unused)} unused import(s):")
            for info in unused:
                lines.append(f"  line {info.line}: {info.statement}")
        else:
            lines.append("No unused imports detected.")
        return ToolResult(True, "\n".join(lines))

    def add_import(
        self, file_path: str, symbol: str, module: str | None = None
    ) -> ToolResult:
        """Insert the import that binds ``symbol`` into a Python file.

        When ``module`` is omitted the symbol is resolved against the workspace
        symbol index and the standard library. Idempotent: already-imported
        symbols are reported without modifying the file.
        """
        symbol = (symbol or "").strip()
        if not symbol:
            return ToolResult(False, "add_import requires a non-empty 'symbol'")
        try:
            target = self.resolve(file_path)
            if not target.is_file():
                return ToolResult(False, f"Not a file: {file_path}")
            if target.suffix != ".py":
                return ToolResult(False, f"Not a Python file: {file_path}")
            content = target.read_text(encoding="utf-8")
        except WorkspaceError as exc:
            return ToolResult(False, str(exc))
        except Exception as exc:
            return ToolResult(False, f"Could not read {file_path}: {exc}")

        if module:
            statement = (
                f"import {module}" if module == symbol else f"from {module} import {symbol}"
            )
        else:
            resolved = self._resolve_import_for(symbol)
            if not resolved:
                return ToolResult(
                    False,
                    f"Cannot resolve where '{symbol}' is defined; pass 'module' explicitly",
                )
            statement = resolved

        if any(line.strip() == statement for line in content.splitlines()):
            return ToolResult(True, f"'{statement}' is already imported in {file_path}")

        updated = insert_import(content, statement)
        if updated == content:
            return ToolResult(False, "No import change was made")
        try:
            target.write_text(updated, encoding="utf-8")
        except Exception as exc:
            return ToolResult(False, f"Could not write {file_path}: {exc}")
        return ToolResult(True, f"Added import to {file_path}: {statement}")


def build_system_prompt(
    mcp_client: Optional[MCPClient] = None,
    skills_manager: Optional[SkillsManager] = None,
    planning_mode: bool = False,
    chain_of_thought: bool = False,
    task_decomposition: bool = False,
    project_profile: Any = None,
    memory_text: str = "",
    plugin_manager: Any = None,
) -> str:
    """Build the system prompt with dynamic tool and skill information."""
    base_prompt = """You are a careful coding agent working in a local project.
Use tools when you need to inspect, create, edit, or test files. Keep changes focused.
All paths must be relative to the workspace. Never claim a tool succeeded unless its
result says so. When the task is complete, answer with a concise summary and tests run.

To call a tool, output ONLY one JSON object in this exact form:
{"tool": "tool_name", "arguments": {"name": "value"}}

Available tools:
- list_files: {"path": "."} - List files and folders under a workspace-relative directory
- search_files: {"query": "substring or *glob*", "limit": 100} - Find files by path using the background file index (case-insensitive substring, or glob when the query contains * ? or [); faster than listing everything
- grep_files: {"pattern": "regex", "limit": 50} - Search file contents for a regex across the workspace (binary and >500 KB files are skipped)
- read_file: {"path": "relative/path.py"} - Read a file (binary files cannot be read as text). Files over 1 MB are read in chunks (first 500 lines); use start_line and line_count to page further, e.g. {"path": "big.py", "start_line": 501, "line_count": 500}
- write_file: {"path": "relative/path.py", "content": "full file content"}
- replace_in_file: {"path": "relative/path.py", "old": "exact text", "new": "replacement"}
- run_command: {"command": "python -m pytest"}  # no shell operators; use a single executable and arguments

AST-based code navigation tools:
- find_symbol: {"name": "function_or_class_name"} - Find a symbol by exact name across workspace
- find_symbols: {"pattern": "substring"} - Find symbols matching a pattern (substring match)
- get_definition: {"name": "symbol_name", "file_path": "optional/path.py"} - Get definition location of a symbol
- find_references: {"name": "symbol_name"} - Find all references to a symbol
- get_file_symbols: {"file_path": "relative/path.py"} - List all symbols in a file
- index_workspace: {} - Build/rebuild the workspace symbol index
- get_imports: {"file_path": "relative/path.py"} - Get top-level imports for a file - use when analyzing dependencies or preparing impactful edits
- get_callers: {"file_path": "relative/path.py"} - Get files that call functions in a file - use when tracing call chains or finding callers before modification
- get_callees: {"file_path": "relative/path.py"} - Get functions called in a file - use when understanding a function's runtime behavior or finding callee chains
- get_dependency_graph: {} - Get the full import/call dependency graph for the workspace - use for architecture overview, impact analysis, or refactoring planning
- find_tests: {"path": "relative/path.py"} - Find test files related to a source file (by name and imports); run related tests after edits, e.g. run_command: {"command": "python -m pytest path/to/test_file.py"}

Type-aware / import tools:
- typecheck: {"path": "optional/relative/path.py"} - Run pyright over the workspace (or a single file) and return type diagnostics; use after edits that change signatures, types, or imports to catch errors before finishing
- detect_missing_imports: {"path": "relative/path.py"} - Report undefined names (each with a suggested import resolved from the workspace and standard library) and unused imports
- add_import: {"path": "relative/path.py", "symbol": "Name", "module": "optional.module.path"} - Insert the import that binds 'symbol' into the file (resolved from the workspace/standard library when module is omitted); call it before editing a file that uses a name that is not yet imported

Git tools (only work when the workspace is a git repository):
- git_status: {} - Short status with branch name; use to see what changed in the workspace
- git_diff: {"path": "optional/relative/path.py"} - Unified diff of uncommitted changes, optionally filtered to one path; use to review your edits before finishing
- git_log: {"count": 10} - Recent commits as oneline entries
- git_commit: {"message": "commit message"} - Stage all changes and commit; only use when the user asked you to commit
- git_branch: {} - List local branches (current one marked with *)
- git_checkout_branch: {"name": "branch_name", "create": false} - Switch to an existing branch, or create and switch when create is true; create a feature branch before making risky changes so the main branch stays clean
- create_pr: {"title": "PR title", "summary": "short description of what changed", "head": "optional source branch", "base": "optional target branch"} - Create a GitHub pull request from the workspace's origin remote and current branch; when the user asks to open a PR, write a clear 'summary' of the work done in this conversation (owner/repo/head/base are auto-detected, requires GITHUB_TOKEN)
- project_profile: {} - Show this workspace's project profile (test/lint/build commands and notes)
- remember: {"content": "fact to save", "kind": "fact"} - Save a durable fact about this project for future sessions (kinds: fact, decision, preference)
- recall: {} - Show workspace memory saved in previous sessions
"""

    if task_decomposition:
        base_prompt += """

TASK DECOMPOSITION ENABLED:
When given a complex task, you MUST first break it down into smaller, independent subtasks. 
Format your first response as:

DECOMPOSITION:
1. Subtask description (what needs to be done, why it's independent)
2. Subtask description

Each subtask should be independently actionable and verifiable. After the decomposition is approved, you will tackle each subtask in sequence, treating each as a complete mini-task with its own plan if needed."""

    if chain_of_thought:
        base_prompt += """

CHAIN-OF-THOUGHT REASONING ENABLED:
For each step, you MUST show your reasoning before calling a tool. Format your response as:

THOUGHT: <your reasoning about what to do next and why>
TOOL: {"tool": "tool_name", "arguments": {...}}

Think step-by-step. Consider:
- What information do I need?
- What tool will give me that information?
- What are the risks or side effects?
- Is there a simpler approach?

Only output the tool call after your reasoning."""

    if planning_mode:
        base_prompt += """

PLANNING MODE ENABLED:
Before using any tools, you MUST first output a plan. The plan should be a numbered list of steps you intend to take. Format:
PLAN:
1. Step description
2. Step description

After outputting the plan, wait for the user to approve or modify it. Once approved, you will receive a confirmation and can proceed with the first step."""

    if mcp_client:
        mcp_tools = mcp_client.get_tools_for_prompt()
        if mcp_tools:
            base_prompt += mcp_tools

    if skills_manager:
        skills_info = skills_manager.get_skills_for_prompt()
        if skills_info:
            base_prompt += skills_info

    if plugin_manager is not None:
        plugin_info = plugin_manager.to_prompt()
        if plugin_info:
            base_prompt += plugin_info

    # Task-based tool usage guidance:
    # When the agent detects the following task types, it should use:
    # - get_imports: when a task involves adding/removing imports or understanding file dependencies
    # - get_callers/get_callees: when a task involves refactoring, tracing function call chains, or finding all callers/callees of a function
    # - get_dependency_graph: when a task involves architecture overview, impact analysis, or refactoring multiple files
    # - index_workspace: when starting a new task to ensure the workspace is indexed

    if project_profile is not None:
        profile_text = getattr(project_profile, "to_prompt", lambda: "")()
        if profile_text:
            base_prompt += (
                "\n\nProject profile for this workspace:\n"
                + profile_text
                + "\nPrefer these commands over guessing when running tests, linting, or building."
            )

    if memory_text.strip():
        base_prompt += (
            "\n\nWorkspace memory (learned in previous sessions, trust it but verify):\n"
            + memory_text.strip()
            + "\nUser preferences (naming, style, frameworks) are captured automatically; "
            "follow any '[preference]' entries unless the current task says otherwise."
        )

    test_command = ""
    if project_profile is not None:
        test_command = getattr(project_profile, "test_command", "") or ""
    if test_command:
        verify = (
            f"use find_tests to locate related tests, then run them via run_command with the project's test command "
            f"({test_command}) to verify your changes"
        )
    else:
        verify = (
            "use find_tests to locate related tests, then run them with run_command "
            "to verify your changes"
        )
    base_prompt += (
        "\n\nAfter modifying code, "
        + verify
        + ". When the workspace is a git repository, use git_status and git_diff to review what you changed, and only commit (git_commit) when the user asked you to. After finishing a task, if you learned something useful for later sessions (project decisions, conventions, current state), save it with remember. If no tool is needed, respond normally without JSON."
    )
    return base_prompt


class LocalCodingAgent:
    def __init__(
        self,
        model,
        workspace,
        max_steps=8,
        temperature=0.2,
        max_tokens=2048,
        mcp_client=None,
        skills_manager=None,
        change_approver=None,
        planning_mode=False,
        self_correct=True,
        max_retries=2,
        retry_delay=0.0,
        context_window=8192,
        context_ratio=0.7,
        context_keep_last=8,
        chain_of_thought=False,
        task_decomposition=False,
        audit_log: str | Path | None = None,
        policy=None,
        profile_path: str | Path | None = None,
        memory_path: str | Path | None = None,
        file_index: Any | None = None,
        plugin_manager: Any | None = None,
    ):
        self.model = model
        self.tools = WorkspaceTools(workspace, file_index=file_index)
        self.mcp_client = mcp_client
        self.skills_manager = skills_manager
        self.plugin_manager = plugin_manager
        self.max_steps = max_steps
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.change_approver = change_approver
        self.planning_mode = planning_mode
        self.self_correct = self_correct
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.context_window = context_window
        self.context_ratio = context_ratio
        self.context_keep_last = context_keep_last
        self.chain_of_thought = chain_of_thought
        self.task_decomposition = task_decomposition
        self.audit_log = Path(audit_log) if audit_log else None
        self.policy = policy
        from src.coding_agent import build_system_prompt

        self.project_profile = ProjectProfile.load(
            profile_path or self.tools.root / ".agent-project.json"
        )
        self.memory = WorkspaceMemory(
            memory_path or self.tools.root / ".agent-memory.jsonl"
        )
        self._system_prompt = build_system_prompt(
            mcp_client,
            skills_manager,
            planning_mode,
            chain_of_thought,
            task_decomposition,
            project_profile=self.project_profile,
            memory_text=self.memory.to_prompt(),
            plugin_manager=plugin_manager,
        )

    def _parse_tool_call(self, text: str) -> ToolCallParseResult:
        return parse_tool_call_result(text)

    def _make_diff(self, path: str, old_content: str, new_content: str) -> str:
        return make_diff(path, old_content, new_content)

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Rough token estimate: roughly 4 characters per token."""
        return max(1, len(text) // 4)

    def _message_tokens(self, messages: list[dict[str, str]]) -> int:
        return sum(self._estimate_tokens(m.get("content", "")) for m in messages)

    def _summarize_messages(
        self, messages: list[dict[str, str]], start: int, end: int
    ) -> str:
        """Ask the model to summarize a slice of messages; returns the summary."""
        block = messages[start:end]
        joined = "\n".join(
            f"{m.get('role', 'user').upper()}: {m.get('content', '')}" for m in block
        )
        summary_messages = [
            {
                "role": "system",
                "content": (
                    "You are a concise summarizer. Preserve key facts, file paths, "
                    "commands, tool results, errors, and decisions needed to continue."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Summarize the following conversation history. Keep it brief but "
                    "keep exact paths, commands, and results.\n\n" + joined
                ),
            },
        ]
        try:
            response = self.model.create_chat_completion(
                messages=summary_messages, temperature=0.0, max_tokens=256
            )
            return (
                response.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )
        except Exception:
            return ""

    @staticmethod
    def _content_of(response: Any) -> str:
        """Extract the assembled text from a non-streaming chat response."""
        try:
            return (
                response.get("choices", [{}])[0].get("message", {}).get("content", "")
                or ""
            )
        except (AttributeError, IndexError, KeyError, TypeError):
            return ""

    def _call_model(
        self,
        messages: list[dict[str, str]],
        on_token: Any = None,
    ) -> str:
        """Call the model and return the full response text.

        When ``on_token`` is provided, tokens are streamed to it incrementally
        via the model's ``stream=True`` support. If the model does not support
        streaming or streaming fails, the call falls back to a normal
        non-streaming request so behavior never regresses.
        """
        if on_token is None:
            try:
                response = self.model.create_chat_completion(
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
            except Exception:
                # Cloud models record the real failure (timeout, 401, unreachable
                # endpoint, …) on `last_error`. Re-raise it so the UI surfaces the
                # actual problem instead of a generic "empty response" message.
                self._raise_recorded_model_error()
                return ""
            return self._content_of(response)

        try:
            response = self.model.create_chat_completion(
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=True,
            )
        except Exception:
            return self._call_model(messages)
        if isinstance(response, dict):
            return self._content_of(response)
        parts: list[str] = []
        try:
            for chunk in response:
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                token = delta.get("content", "") or ""
                if token:
                    parts.append(token)
                    on_token(token)
            return "".join(parts)
        except Exception:
            return self._call_model(messages)

    def _raise_recorded_model_error(self) -> None:
        """Raise the model's recorded failure instead of returning an empty reply.

        ``CloudChatModel`` stores the actual cause (timeout, unreachable endpoint,
        401, …) on ``last_error`` when a request fails. Local llama-cpp models have
        no such attribute, so this is a no-op for them and the empty-string
        fallback behaviour is unchanged.
        """
        last_error = getattr(self.model, "last_error", None)
        if last_error is not None:
            raise last_error

    def _trim_to_budget(
        self,
        messages: list[dict[str, str]],
        on_step: Any,
        should_cancel: Any,
    ) -> None:
        """Compress history so the conversation fits the context window.

        When the estimated token count exceeds ``context_window * context_ratio``,
        the oldest messages (everything before the newest ``context_keep_last``)
        are replaced by a model-generated summary. If still over budget, the
        oldest non-system messages are dropped (never the newest batch). The
        current user input and most recent turns are always preserved.
        """
        budget = max(64, int(self.context_window * self.context_ratio))
        if self._message_tokens(messages) <= budget:
            return
        if not messages:
            return
        system_index = 1 if messages[0].get("role") == "system" else 0
        total = len(messages)
        if total <= system_index + 1:
            return
        keep = min(self.context_keep_last, total - system_index)
        split = total - keep
        if split <= system_index:
            return
        if on_step:
            on_step("(Context window nearly full; summarizing earlier conversation)")
        if should_cancel and should_cancel():
            return
        summary = self._summarize_messages(messages, system_index, split)
        if summary:
            del messages[system_index:split]
            messages.insert(
                system_index,
                {
                    "role": "user",
                    "content": f"(Summary of earlier conversation)\n{summary}",
                },
            )
        # Fallback: drop oldest non-system messages until under budget, never
        # touching the newest ``context_keep_last`` messages.
        while (
            self._message_tokens(messages) > budget
            and len(messages) > system_index + 1 + self.context_keep_last
        ):
            del messages[system_index]

    def _execute_tool(self, tool_name: str, args: dict[str, Any]) -> ToolResult:
        """Execute a tool and return its result."""
        try:
            if tool_name == "list_files":
                return self.tools.list_files(args.get("path", "."))
            elif tool_name == "search_files":
                return self.tools.search_files(
                    args.get("query", ""), args.get("limit", 100)
                )
            elif tool_name == "grep_files":
                return self.tools.grep_files(
                    args.get("pattern", ""), args.get("limit", 50)
                )
            elif tool_name == "read_file":
                return self.tools.read_file(
                    args.get("path", ""),
                    args.get("start_line"),
                    args.get("line_count"),
                )
            elif tool_name == "write_file":
                return self.tools.write_file(
                    args.get("path", ""), args.get("content", "")
                )
            elif tool_name == "replace_in_file":
                return self.tools.replace_in_file(
                    args.get("path", ""), args.get("old", ""), args.get("new", "")
                )
            elif tool_name == "run_command":
                return self.tools.run_command(args.get("command", ""))
            elif tool_name == "get_imports":
                return self.tools.get_imports(args.get("file_path", ""))
            elif tool_name == "get_callers":
                return self.tools.get_callers(args.get("file_path", ""))
            elif tool_name == "get_callees":
                return self.tools.get_callees(args.get("file_path", ""))
            elif tool_name == "get_dependency_graph":
                return self.tools.get_dependency_graph()
            elif tool_name == "find_symbol":
                return self.tools.find_symbol(args.get("name", ""))
            elif tool_name == "find_symbols":
                return self.tools.find_symbols(args.get("pattern", ""))
            elif tool_name == "get_definition":
                return self.tools.get_definition(
                    args.get("name", ""), args.get("file_path", "")
                )
            elif tool_name == "find_references":
                return self.tools.find_references(args.get("name", ""))
            elif tool_name == "get_file_symbols":
                return self.tools.get_file_symbols(args.get("file_path", ""))
            elif tool_name == "index_workspace":
                return self.tools.index_workspace()
            elif tool_name == "typecheck":
                return self.tools.typecheck(args.get("path", ""))
            elif tool_name == "detect_missing_imports":
                return self.tools.detect_missing_imports(args.get("path", ""))
            elif tool_name == "add_import":
                return self.tools.add_import(
                    args.get("path", ""),
                    args.get("symbol", ""),
                    args.get("module") or None,
                )
            elif tool_name == "find_tests":
                return self.tools.find_tests(args.get("path", ""))
            elif tool_name == "git_status":
                return self.tools.git_status()
            elif tool_name == "git_diff":
                return self.tools.git_diff(args.get("path", ""))
            elif tool_name == "git_log":
                return self.tools.git_log(args.get("count", 10))
            elif tool_name == "git_commit":
                return self.tools.git_commit(args.get("message", ""))
            elif tool_name == "git_branch":
                return self.tools.git_branch()
            elif tool_name == "git_checkout_branch":
                return self.tools.git_checkout_branch(
                    args.get("name", ""), bool(args.get("create", False))
                )
            elif tool_name == "create_pr":
                return self.tools.create_pr(
                    title=args.get("title", ""),
                    body=args.get("body", ""),
                    summary=args.get("summary", ""),
                    head=args.get("head", ""),
                    base=args.get("base", ""),
                )
            elif tool_name == "project_profile":
                if self.project_profile is None:
                    return ToolResult(
                        True,
                        "No project profile is configured (no .agent-project.json in the workspace).",
                    )
                return ToolResult(True, self.project_profile.to_prompt())
            elif tool_name == "remember":
                content = str(args.get("content", "")).strip()
                if not content:
                    return ToolResult(False, "remember requires non-empty 'content'")
                self.memory.add(content, str(args.get("kind", "fact")))
                return ToolResult(True, "Saved to workspace memory.")
            elif tool_name == "recall":
                output = self.memory.format_recall()
                if not output:
                    return ToolResult(True, "No workspace memory yet.")
                return ToolResult(True, output)
            else:
                # Plugin tools (loaded from the plugins directory) shadow MCP.
                if self.plugin_manager is not None and self.plugin_manager.has_tool(
                    tool_name
                ):
                    try:
                        output = self.plugin_manager.call_tool(tool_name, args)
                        return ToolResult(True, output)
                    except Exception as exc:
                        return ToolResult(False, f"Plugin tool '{tool_name}' failed: {exc}")
                # Try MCP tool dispatch for unknown tools
                return self._execute_mcp_tool(tool_name, args)
        except Exception as exc:
            return ToolResult(False, f"Tool '{tool_name}' failed: {exc}")

    def _execute_mcp_tool(self, tool_name: str, args: dict[str, Any]) -> ToolResult:
        """Execute an MCP tool via the connected MCP client.

        The name may be namespaced (``<server>.<tool>``) to select a specific
        server when names collide; bare names fall back to the first server
        that exposes them.
        """
        if self.mcp_client is None:
            return ToolResult(False, "MCP client not available")
        try:
            server_name, bare_name = self.mcp_client.split_tool_name(tool_name)
            if server_name is None:
                server_name = self.mcp_client.find_server_for_tool(tool_name)
            if server_name is None:
                return ToolResult(False, f"Unknown MCP tool: {tool_name}")
            result = self.mcp_client.call_tool_sync(server_name, bare_name, args)
            return ToolResult(True, self._format_mcp_result(result))
        except Exception as e:
            return ToolResult(False, f"MCP tool error: {e}")

    @staticmethod
    def _format_mcp_result(result: Any) -> str:
        """Extract readable text from an MCP CallToolResult."""
        if isinstance(result, dict):
            return json.dumps(result, ensure_ascii=False)
        content = getattr(result, "content", None)
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                text = getattr(block, "text", None)
                if text is not None:
                    parts.append(str(text))
                else:
                    parts.append(str(block))
            return "\n".join(parts)
        return str(result)

    def _compute_diff(self, tool_name: str, args: dict[str, Any]) -> str:
        """Build a unified diff for change approval."""
        path = args.get("path") or args.get("file_path") or ""
        if not path:
            return ""
        if tool_name == "write_file":
            existing = self.tools.read_raw_text(path)
            old_content = existing
            diff = self._make_diff(path, old_content, args.get("content", ""))
            # Ensure the file path is visible in the diff for new files
            if not existing and path not in diff:
                diff = f"File: {path}\n" + diff
            return diff
        if tool_name == "replace_in_file":
            existing = self.tools.read_raw_text(path)
            return self._make_diff(
                path,
                existing,
                existing.replace(args.get("old", ""), args.get("new", "")),
            )
        return ""

    @staticmethod
    def _redact_args(args: dict[str, Any], limit: int = 200) -> dict[str, Any]:
        """Truncate large string arguments so the audit log stays compact."""
        out: dict[str, Any] = {}
        for key, value in args.items():
            if isinstance(value, str):
                if len(value) > limit:
                    out[key] = f"{value[:limit]}…(+{len(value) - limit} chars)"
                else:
                    out[key] = value
            elif isinstance(value, dict):
                out[key] = LocalCodingAgent._redact_args(value, limit)
            else:
                out[key] = value
        return out

    def _audit(
        self,
        tool_name: str,
        args: dict[str, Any],
        result: ToolResult,
        started: float,
    ) -> None:
        """Append a JSONL record of an executed tool call to the audit log.

        Best-effort only: logging failures must never break the agent loop.
        """
        if self.audit_log is None:
            return
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tool": tool_name,
            "args": self._redact_args(args),
            "ok": result.ok,
            "output": result.output[:500],
            "elapsed_ms": int((time.monotonic() - started) * 1000),
        }
        try:
            self.audit_log.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        except Exception as exc:
            logger.warning("Audit log write failed: %s", exc)

    def _try_tool_call(
        self,
        tool_name: str,
        args: dict[str, Any],
        messages: list[dict[str, str]],
        on_step: Any,
        should_cancel: Any,
        on_tool_attempt: Any = None,
    ) -> tuple[ToolResult, str, bool]:
        """Execute a tool call, retrying failures with model-adjusted arguments.

        ``on_tool_attempt(tool_name, args, result, attempt_index)`` is called
        once per attempt (index 0 is the first attempt; retries nest under the
        same call), including blocked/rejected calls.

        When the call fails and self-correction is enabled, the error is fed back
        to the model so it can adjust its arguments, up to ``max_retries`` times
        with exponential backoff between attempts. Returns
        ``(result, final_tool_name, rejected)`` where ``rejected`` is True when
        the user declined an attempted call (no tool was executed).
        """
        retries = 0
        while True:
            if self.policy is not None:
                decision = self.policy.check(tool_name, args)
                if decision.action == "deny":
                    messages.append(
                        {
                            "role": "user",
                            "content": f"(Tool '{tool_name}' was blocked by policy: {decision.reason})",
                        }
                    )
                    result = ToolResult(False, f"Blocked by policy: {decision.reason}")
                    if on_tool_attempt is not None:
                        on_tool_attempt(tool_name, args, result, 0)
                    return result, tool_name, False
                if decision.action == "require_approval":
                    approved = (
                        self.change_approver(decision.reason)
                        if self.change_approver is not None
                        else False
                    )
                    if not approved:
                        messages.append(
                            {
                                "role": "user",
                                "content": "(The user did not approve that tool call. Adjust your approach or finish.)",
                            }
                        )
                        result = ToolResult(
                            False, f"Not approved by user: {decision.reason}"
                        )
                        if on_tool_attempt is not None:
                            on_tool_attempt(tool_name, args, result, 0)
                        return result, tool_name, True

            if self.change_approver is not None:
                diff = self._compute_diff(tool_name, args)
                if diff and not self.change_approver(diff):
                    messages.append(
                        {
                            "role": "user",
                            "content": "(The user rejected that tool call. Adjust your approach or finish.)",
                        }
                    )
                    result = ToolResult(False, "(The user rejected that tool call)")
                    if on_tool_attempt is not None:
                        on_tool_attempt(tool_name, args, result, 0)
                    return result, tool_name, True

            started = time.monotonic()
            result = self._execute_tool(tool_name, args)
            self._audit(tool_name, args, result, started)
            if on_tool_attempt is not None:
                on_tool_attempt(tool_name, args, result, retries)
            if result.ok or not self.self_correct or retries >= self.max_retries:
                return result, tool_name, False

            retries += 1
            if on_step:
                on_step(
                    f"(Tool '{tool_name}' failed; asking the model to adjust "
                    f"its arguments — retry {retries}/{self.max_retries})"
                )
            if should_cancel and should_cancel():
                return result, tool_name, False
            if self.retry_delay > 0:
                time.sleep(self.retry_delay * (2 ** (retries - 1)))
            messages.append(
                {
                    "role": "user",
                    "content": f"(Tool '{tool_name}' result)\n{result.output}",
                }
            )
            self._trim_to_budget(messages, on_step, should_cancel)
            try:
                response = self.model.create_chat_completion(
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
            except Exception:
                return result, tool_name, False
            content = (
                response.get("choices", [{}])[0].get("message", {}).get("content", "")
            )
            if on_step:
                on_step(content)
            messages.append({"role": "assistant", "content": content})
            adjusted = self._parse_tool_call(content)
            call = adjusted.call
            if call is not None:
                tool_name, args = call.tool, dict(call.arguments)
            else:
                if adjusted.error:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "(Your tool call was invalid: "
                                f"{adjusted.error} Emit a valid tool call or finish.)"
                            ),
                        }
                    )
                return result, tool_name, False

    def _run(
        self,
        user_input: str,
        history: Any = None,
        on_step: Any = None,
        on_token: Any = None,
        should_cancel: Any = None,
        on_plan: Any = None,
        on_decompose: Any = None,
        on_tool_attempt: Any = None,
    ) -> str:
        """Execute the agent loop, maintaining conversation context."""
        messages: list[dict[str, str]] = []
        if self._system_prompt:
            messages.append({"role": "system", "content": self._system_prompt})
        if isinstance(history, list):
            for msg in history:
                if isinstance(msg, dict) and "role" in msg and "content" in msg:
                    messages.append(
                        {"role": str(msg["role"]), "content": str(msg["content"])}
                    )
                elif isinstance(msg, str):
                    messages.append({"role": "user", "content": msg})
        messages.append({"role": "user", "content": user_input})

        for step in range(self.max_steps):
            if should_cancel and should_cancel():
                return "Task cancelled."
            self._trim_to_budget(messages, on_step, should_cancel)
            try:
                content = self._call_model(messages, on_token=on_token)
            except Exception:
                # Cloud models record the real cause (timeout, unreachable
                # endpoint, 401) on last_error; surface it so the UI can show
                # actionable feedback instead of a generic message.
                self._raise_recorded_model_error()
                return "Error communicating with model."

            tool_result = self._parse_tool_call(content)
            call = tool_result.call
            if call is not None:
                tool_name, args = call.tool, dict(call.arguments)
                if on_step:
                    on_step(content)
                messages.append({"role": "assistant", "content": content})

                result, final_tool_name, rejected = self._try_tool_call(
                    tool_name, args, messages, on_step, should_cancel, on_tool_attempt
                )
                if not rejected:
                    if on_step:
                        on_step(result.output)
                    messages.append(
                        {
                            "role": "user",
                            "content": f"(Tool '{final_tool_name}' result)\n{result.output}",
                        }
                    )
                continue

            if tool_result.error:
                # The model tried to emit a tool call but it failed Pydantic
                # validation. Keep the transcript truthful and ask it to fix
                # the JSON rather than treating the malformed call as an
                # answer. Bounded by max_steps.
                if on_step:
                    on_step(content)
                messages.append({"role": "assistant", "content": content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "(Your tool call was invalid: "
                            f"{tool_result.error} "
                            "Emit a valid tool call or reply normally.)"
                        ),
                    }
                )
                continue

            # Non-tool response: the first message in planning/decomposition
            # modes is a plan for the user to approve before proceeding.
            if step == 0 and self.planning_mode and on_plan is not None:
                if not on_plan(content):
                    return "Plan rejected."
                messages.append(
                    {
                        "role": "user",
                        "content": "Plan approved. Proceed with your first step.",
                    }
                )
                continue
            if step == 0 and self.task_decomposition and on_decompose is not None:
                if not on_decompose(content):
                    return "Decomposition rejected."
                messages.append(
                    {
                        "role": "user",
                        "content": "Decomposition approved. Execute the subtasks.",
                    }
                )
                continue

            if content.strip():
                return content.strip()
            # The model produced nothing (e.g. a degenerate quant or a reply
            # that was entirely trimmed). Never pretend this was a successful
            # completion: say so clearly instead of echoing "Task completed.".
            # Cloud backends record the real cause on last_error and that is
            # raised in _call_model, so this path only fires for local models.
            return (
                "(The model returned an empty response. Try a different model, "
                "check the context size / GPU layers in Settings, or verify the "
                "cloud provider's endpoint is reachable.)"
            )

        return "Max steps reached without completion."

    def run(
        self,
        user_input: str,
        history: Any = None,
        on_step: Any = None,
        on_token: Any = None,
        should_cancel: Any = None,
        on_plan: Any = None,
        on_decompose: Any = None,
        on_tool_attempt: Any = None,
    ) -> str:
        """Run the agent on a user task."""
        answer = self._run(
            user_input,
            history=history,
            on_step=on_step,
            on_token=on_token,
            should_cancel=should_cancel,
            on_plan=on_plan,
            on_decompose=on_decompose,
            on_tool_attempt=on_tool_attempt,
        )
        self._learn_preferences(user_input, history)
        return answer

    def _preference_sources(self, user_input: str, history: Any) -> list[str]:
        """Collect the user's own words for preference learning."""
        sources = [str(user_input)]
        if isinstance(history, list):
            for msg in history:
                if isinstance(msg, str):
                    sources.append(msg)
                elif isinstance(msg, dict) and str(msg.get("role", "")) == "user":
                    content = str(msg.get("content", ""))
                    if content:
                        sources.append(content)
        return sources

    def _learn_preferences(self, user_input: str, history: Any) -> None:
        """Auto-save durable user preferences (naming/style/framework).

        Runs after every task and never blocks or fails the run: the extractor
        is rule-based, and memory writes are best-effort. Only genuinely new
        preferences are appended.
        """
        try:
            from src.preference_learning import extract_preferences

            preferences = extract_preferences(self._preference_sources(user_input, history))
            if preferences:
                self.memory.add_preferences(preferences)
        except Exception:
            pass