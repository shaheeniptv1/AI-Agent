"""Agent benchmarks: standardized coding tasks scored pass/fail against the agent.

Unlike ``benchmark.py`` (which measures a raw model's speed and a handful of
deterministic reply samples), an agent benchmark exercises the whole agent —
tools, planning, self-correction — by giving it a real coding task in an
isolated workspace and then asserting on the resulting workspace state: files
that must exist, contents that must match, and commands that must run and
produce the right output.

The harness never touches the model directly. A task is run through an
injectable ``solve(prompt, workspace) -> None`` callable (typically wrapping
``LocalCodingAgent.run``), so the whole module is testable with a scripted
solver that writes the expected files. Each task also carries a ``setup``
dict of files to pre-create, so tasks model "fix this bug", "add tests", and
"refactor without changing behavior".

Design notes:

- Workspaces are isolated: ``run_task`` runs each task in its own temp dir
  (or a per-task subdirectory of a caller-provided base), so a failing agent
  cannot leak state between tasks and scoring never depends on ambient files.
- Checks run with ``cwd`` inside the task workspace. Command checks split the
  command on shell word boundaries (``shlex.split``) and use ``subprocess``
  directly — never ``shell=True``.
- ``run_suite`` aggregates per-task reports into a single summary with a
  pass count and 0-100 score, persisted via ``AgentBenchHistory``.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

CheckFn = Callable[[Path], bool]
Solver = Callable[[str, Path], None]


@dataclass(frozen=True)
class AgentBenchCheck:
    """A single pass/fail assertion evaluated against a task workspace."""

    description: str
    fn: CheckFn


@dataclass
class AgentBenchTask:
    """A standardized coding task for the agent."""

    task_id: str
    name: str
    description: str
    prompt: str
    checks: list[AgentBenchCheck]
    setup: dict[str, str] = field(default_factory=dict)
    timeout_s: float = 300.0


def check_file_exists(relative_path: str) -> AgentBenchCheck:
    """Pass when ``relative_path`` exists inside the workspace."""

    def _check(workspace: Path) -> bool:
        return (workspace / relative_path).is_file()

    return AgentBenchCheck(f"file exists: {relative_path}", _check)


def check_file_contains(relative_path: str, text: str) -> AgentBenchCheck:
    """Pass when ``relative_path`` contains ``text`` (case-sensitive)."""

    def _check(workspace: Path) -> bool:
        path = workspace / relative_path
        if not path.is_file():
            return False
        try:
            return text in path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return False

    return AgentBenchCheck(f"{relative_path} contains {text!r}", _check)


def check_regex(relative_path: str, pattern: str) -> AgentBenchCheck:
    """Pass when ``relative_path`` matches ``pattern`` (search, case-insensitive)."""

    compiled = re.compile(pattern, re.IGNORECASE)

    def _check(workspace: Path) -> bool:
        path = workspace / relative_path
        if not path.is_file():
            return False
        try:
            return compiled.search(path.read_text(encoding="utf-8", errors="replace")) is not None
        except OSError:
            return False

    return AgentBenchCheck(f"{relative_path} matches {pattern!r}", _check)


def _run_in_workspace(
    workspace: Path,
    command: str,
    timeout: float = 60.0,
) -> tuple[int, str, str]:
    """Run ``command`` (no shell) inside ``workspace``; return rc, stdout, stderr."""
    argv = shlex.split(command)
    if not argv:
        return 1, "", ""
    try:
        proc = subprocess.run(
            argv,
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return 1, "", ""
    return proc.returncode, proc.stdout or "", proc.stderr or ""


def check_command_succeeds(command: str, timeout: float = 60.0) -> AgentBenchCheck:
    """Pass when ``command`` exits 0 when run inside the workspace."""

    def _check(workspace: Path) -> bool:
        rc, _, _ = _run_in_workspace(workspace, command, timeout=timeout)
        return rc == 0

    return AgentBenchCheck(f"command succeeds: {command}", _check)


def check_command_output(
    command: str,
    expected: str,
    timeout: float = 60.0,
) -> AgentBenchCheck:
    """Pass when ``command`` exits 0 and its stdout contains ``expected``."""

    def _check(workspace: Path) -> bool:
        rc, stdout, _ = _run_in_workspace(workspace, command, timeout=timeout)
        return rc == 0 and expected in stdout

    return AgentBenchCheck(f"command output contains {expected!r}", _check)


def run_task(
    task: AgentBenchTask,
    solve: Solver,
    workspace: Optional[str | Path] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """Run one benchmark task and score it.

    When ``workspace`` is omitted a fresh temp dir is created for the task;
    when given, the task runs in ``workspace / <task_id>`` so a suite can keep
    every run in one place without cross-task interference. The task's setup
    files are written first, then ``solve(prompt, workspace)`` runs, then every
    check is evaluated. Returns a report dict with ``passed``, ``error``,
    ``duration_s``, and per-check results.
    """
    if workspace is not None:
        task_dir = Path(workspace) / task.task_id
    else:
        task_dir = Path(tempfile.mkdtemp(prefix="agent-bench-"))
    task_dir.mkdir(parents=True, exist_ok=True)
    for relative, content in task.setup.items():
        path = task_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    if progress:
        progress(f"Running: {task.name}")

    started = time.monotonic()
    error: Optional[str] = None
    try:
        solve(task.prompt, task_dir)
    except Exception as exc:  # noqa: BLE001 - a solver crash is a task failure
        error = f"{type(exc).__name__}: {exc}"
    duration_s = round(time.monotonic() - started, 3)

    check_results: list[dict[str, Any]] = []
    for check in task.checks:
        check_error: Optional[str] = None
        passed = False
        try:
            passed = bool(check.fn(task_dir))
        except Exception as exc:  # noqa: BLE001 - a crashing check is a failure
            check_error = f"{type(exc).__name__}: {exc}"
        check_results.append(
            {
                "description": check.description,
                "passed": passed,
                "error": check_error,
            }
        )

    passed = error is None and all(result["passed"] for result in check_results)
    return {
        "task_id": task.task_id,
        "name": task.name,
        "passed": passed,
        "error": error,
        "duration_s": duration_s,
        "checks": check_results,
    }


def run_suite(
    tasks: list[AgentBenchTask],
    solve: Solver,
    workspace: Optional[str | Path] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """Run every task and aggregate into a single scored report."""
    results = [run_task(task, solve, workspace=workspace, progress=progress) for task in tasks]
    passed = sum(1 for result in results if result["passed"])
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "total": len(results),
        "passed": passed,
        "score": round((passed / len(results)) * 100) if results else 0,
        "tasks": results,
    }


def default_suite() -> list[AgentBenchTask]:
    """The standardized coding-task suite shipped with the app."""
    return [
        AgentBenchTask(
            task_id="create-function",
            name="Create a greeting function",
            description="Create greeting.py with a greet(name) function and verify it.",
            prompt=(
                "Create a Python file `greeting.py` in this workspace with a function "
                "`greet(name)` that returns the string `Hello, <name>!` (with an "
                "exclamation mark). Then run "
                "`python -c \"from greeting import greet; print(greet('Ada'))\"` and make "
                "sure it prints `Hello, Ada!`."
            ),
            checks=[
                check_file_exists("greeting.py"),
                check_file_contains("greeting.py", "def greet"),
                check_command_output(
                    'python -c "from greeting import greet; print(greet(\'Ada\'))"',
                    "Hello, Ada!",
                ),
            ],
        ),
        AgentBenchTask(
            task_id="write-list",
            name="Write a tasks list",
            description="Create TASKS.md listing three items, one per line.",
            prompt=(
                "Create a file `TASKS.md` in this workspace. It must contain exactly one "
                "line per task: `Alpha`, `Beta`, and `Gamma`."
            ),
            checks=[
                check_file_exists("TASKS.md"),
                check_file_contains("TASKS.md", "Alpha"),
                check_file_contains("TASKS.md", "Beta"),
                check_file_contains("TASKS.md", "Gamma"),
            ],
        ),
        AgentBenchTask(
            task_id="fix-bug",
            name="Fix an off-by-one bug",
            description="Fix find_peak in buggy.py so it prints 30.",
            setup={
                "buggy.py": (
                    "def find_peak(numbers):\n"
                    "    for i in range(len(numbers)):\n"
                    "        if numbers[i] > numbers[i + 1]:\n"
                    "            return numbers[i]\n"
                    "    return numbers[-1]\n"
                    "\n"
                    "print(find_peak([10, 20, 30, 5]))\n"
                ),
            },
            prompt=(
                "Fix the bug in `buggy.py`. The function `find_peak(numbers)` should return "
                "the first element that is larger than its successor, or the last element if "
                "there is none. It currently raises an IndexError. Do not change the final "
                "`print` line. Run `python buggy.py` to verify it prints `30`."
            ),
            checks=[
                check_command_output("python buggy.py", "30"),
            ],
        ),
        AgentBenchTask(
            task_id="fix-runtime-error",
            name="Fix a runtime error",
            description="Fix the NameError in errors.py so it prints 'done'.",
            setup={
                "errors.py": (
                    "def finalize(records):\n"
                    "    return [r for r in records if active]\n"
                    "\n"
                    "print('done' if finalize([1, 2]) else 'nope')\n"
                ),
            },
            prompt=(
                "`errors.py` raises a NameError at runtime because `active` is not defined. "
                "Fix the bug so `python errors.py` prints `done`. The function should return "
                "a copy of the records it is given."
            ),
            checks=[
                check_command_output("python errors.py", "done"),
            ],
        ),
        AgentBenchTask(
            task_id="add-tests",
            name="Add pytest tests",
            description="Write tests for calc.py and make them pass.",
            setup={
                "calc.py": (
                    "def add(a, b):\n"
                    "    return a + b\n"
                    "\n"
                    "def multiply(a, b):\n"
                    "    return a * b\n"
                ),
            },
            prompt=(
                "Write a pytest test file `test_calc.py` in this workspace with tests for "
                "`add` and `multiply` from `calc.py`. Then run `python -m pytest test_calc.py "
                "-q` and make sure the tests pass. At least one test must cover each function."
            ),
            checks=[
                check_file_exists("test_calc.py"),
                check_file_contains("test_calc.py", "test_add"),
                check_file_contains("test_calc.py", "test_multiply"),
                check_command_succeeds("python -m pytest test_calc.py -q"),
            ],
        ),
        AgentBenchTask(
            task_id="refactor",
            name="Refactor without changing behavior",
            description="Extract a square() helper while keeping the same output.",
            setup={
                "messy.py": (
                    "def sum_of_squares(a, b):\n"
                    "    total = 0\n"
                    "    for x in range(1, a + 1):\n"
                    "        total += x * x\n"
                    "    for y in range(1, b + 1):\n"
                    "        total += y * y\n"
                    "    return total\n"
                    "\n"
                    "print(sum_of_squares(3, 4))\n"
                ),
            },
            prompt=(
                "Refactor `messy.py`: extract a helper function `square(n)` that returns "
                "`n * n`, and rewrite `sum_of_squares` to use it. Keep the behavior exactly "
                "the same — `python messy.py` must still print `44`."
            ),
            checks=[
                check_command_output("python messy.py", "44"),
                check_file_contains("messy.py", "def square"),
            ],
        ),
    ]


@dataclass
class AgentBenchHistory:
    """Persistent, append-only history of agent-benchmark suite reports."""

    path: Path
    max_entries: int = 50
    entries: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.load()

    def load(self) -> list[dict[str, Any]]:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    self.entries = [e for e in data if isinstance(e, dict)]
            except (json.JSONDecodeError, OSError):
                self.entries = []
        else:
            self.entries = []
        return self.entries

    def add(self, report: dict[str, Any]) -> None:
        if report in self.entries:
            return
        self.entries.insert(0, report)
        del self.entries[self.max_entries :]
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.entries, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
