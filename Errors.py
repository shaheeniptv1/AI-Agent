"""Concurrent implementation for the Windows verification gate.

Errors.cmd remains the public entry point.  Keeping orchestration in Python
avoids Batch's fragile process synchronization while preserving the
independent, check-only validations required by the project. All checks
(mypy, ruff check, ruff format, pyflakes, syntax, pytest) run concurrently
against the project's actual layout: ``src/`` modules, the ``main.pyw``
entry point, and the ``src/test_*.py`` suite.

The gate is Python-version-agnostic: it invokes every tool against
``sys.executable`` (the interpreter that launched Errors.py), so running it
with ``python3.14`` exercises mypy/ruff/pytest installed for that
interpreter. The only hard requirement is that the active interpreter have
those tools importable (``pip install -e ".[dev]"``).

Smoke check
-----------
The original gate imported a ``StreamTestHarvester`` from a different
project; this repo's entry point is ``main.pyw`` -> ``src.app``
(``MainWindow``, a PySide6 ``QApplication``). The smoke step therefore
imports the real entry module and constructs ``MainWindow`` under the
offscreen Qt platform (``QT_QPA_PLATFORM=offscreen``) so it validates
startup without a display — required on headless 3.14 CI.
"""

from __future__ import annotations

import contextlib
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

# The budget is a global deadline shared by all concurrent checks, so keep
# generous headroom for slower CI runners.
GATE_TIMEOUT_SECONDS = 120
TERMINATION_GRACE_SECONDS = 2
TASKKILL_TIMEOUT_SECONDS = 1

# When pytest dies without printing a run summary (a hard C-level abort
# under the concurrent load, 1-in-N runs), the gate writes a diagnosable
# dump so the next occurrence can be triaged instead of guessed at.
# Generated output, like Errors.md — never hand-edit.
CRASH_ARTIFACT_PREFIX = "Errors-pytest-crash"


def _crash_artifact_name(check_name: str) -> str:
    """Per-check crash-artifact filename, e.g. ``Errors-pytest-crash-run.txt``.

    Strips the shared ``pytest-`` prefix so shard-style names read cleanly;
    the plain ``pytest`` check falls back to ``-run``.
    """
    suffix = (
        check_name.split("pytest-", 1)[-1]
        if check_name.startswith("pytest-")
        else "run"
    )
    return f"{CRASH_ARTIFACT_PREFIX}-{suffix}.txt"


@dataclass(frozen=True)
class Check:
    name: str
    command: tuple[str, ...]
    heading: str


@dataclass(frozen=True)
class Result:
    check: Check
    output: str
    stderr: str
    returncode: int
    duration: float


def _pytest_extra_args() -> tuple[str, ...]:
    """Extra CLI args appended to the gate's pytest run.

    ``GATE_PYTEST_ARGS`` (e.g. ``-m "not display"`` on headless CI)
    lets the environment scope the run to what it can actually verify;
    absent or empty means the full suite. Quoted tokens are honoured
    (shlex), so the ``-m not display`` expression stays one argv.
    """
    raw = os.environ.get("GATE_PYTEST_ARGS", "")
    if not raw.strip():
        return ()
    try:
        return tuple(shlex.split(raw))
    except ValueError:  # pragma: no cover - malformed quoting
        return ()


def _checks(root: Path) -> tuple[Check, ...]:
    python = sys.executable
    # Headless GUI smoke: import the real entry point via an explicit file
    # spec (``import main`` would miss ``.pyw`` on non-Windows), then
    # construct the main window under the offscreen Qt platform. Catches
    # import errors, missing mixin attributes and other startup NameErrors
    # without requiring a display (required on headless 3.14 runners).
    smoke_code = (
        "import importlib.util, os, sys; "
        "os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen'); "
        "sys.path.insert(0, 'src'); "
        "s = importlib.util.spec_from_file_location('main', 'main.pyw'); "
        "m = importlib.util.module_from_spec(s); "
        # Register in sys.modules before exec: Python 3.14 dataclass/inspect "
        # introspection looks the module up by name, so an unregistered "
        # module raises AttributeError on @dataclass classes it defines."
        "sys.modules['main'] = m; "
        "s.loader.exec_module(m); "
        "win = m.MainWindow(); "
        "win.show(); "
        "win.close()"
    )
    # Real source modules present in this repo (non-test). py_compile is the
    # syntax gate; mypy already lints app.py which transitively covers them.
    src_modules = tuple(
        sorted(str(p.relative_to(root)) for p in (root / "src").glob("*.py") if not p.name.startswith("test_"))
    )
    return (
        Check(
            "mypy",
            (
                python,
                "-m",
                "mypy",
                "--no-incremental",
                "--pretty",
                # ``--check-untyped-defs`` is deliberately omitted: the mixins
                # share state through ``self`` attributes that mypy cannot see
                # on any single mixin class, so body-checking every untyped
                # method drowns in false ``attr-defined`` noise. Without the
                # flag, ``app.py`` transitively pulls in every mixin and the
                # run stays clean while still catching real import/name errors.
                "src/app.py",
            ),
            "## mypy ====================================================",
        ),
        Check(
            "ruff check",
            (python, "-m", "ruff", "check", "."),
            "## ruff check ==============================================",
        ),
        Check(
            "ruff format --check",
            (python, "-m", "ruff", "format", "--check", "."),
            "## ruff format --check ====================================",
        ),
        Check(
            "smoke",
            (python, "-c", smoke_code),
            "## smoke ==================================================",
        ),
        Check(
            "pyflakes",
            (
                python,
                "-m",
                "pyflakes",
                "src",
                "main.pyw",
                "Errors.py",
            ),
            "## pyflakes ================================================",
        ),
        Check(
            "syntax",
            (python, "-m", "py_compile", "main.pyw", *src_modules),
            "## syntax ==================================================",
        ),
        Check(
            "pytest",
            (
                python,
                "-m",
                "pytest",
                "-q",
                "src",
                *_pytest_extra_args(),
            ),
            "## pytest ==================================================",
        ),
    )


def _terminate(process: subprocess.Popen[str]) -> None:
    """Terminate a timed-out check and its descendants when running on Windows."""
    if os.name == "nt":
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=TASKKILL_TIMEOUT_SECONDS,
            )
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)


def _collect(
    check: Check,
    process: subprocess.Popen[str],
    started: float,
    results: dict[str, Result],
    results_lock: threading.Lock,
) -> None:
    try:
        output, stderr = process.communicate()
        returncode = process.returncode
        if returncode is None:
            returncode = 1
    except Exception as exc:  # noqa: BLE001 - defensive worker boundary
        output = f"[gate] could not collect check output: {exc}\n"
        stderr = ""
        returncode = 1
    if stderr is None:  # pragma: no cover - defensive; stderr is always piped
        stderr = ""
    result = Result(check, output, stderr, returncode, time.monotonic() - started)
    with results_lock:
        if check.name not in results:
            results[check.name] = result


def _run_all(checks: Sequence[Check], root: Path) -> tuple[Result, ...]:
    """Run all checks concurrently with one global deadline.

    Reader threads prevent one noisy failing check from filling its pipe while
    the parent waits for another check. They are daemon threads because a
    broken child process must never keep the gate alive after the deadline.
    """
    results: dict[str, Result] = {}
    results_lock = threading.Lock()
    workers: list[tuple[Check, subprocess.Popen[str], float]] = []
    creationflags = (
        getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
    )

    for check in checks:
        started = time.monotonic()
        try:
            process = subprocess.Popen(
                check.command,
                cwd=root,
                stdout=subprocess.PIPE,
                # stderr kept as a separate pipe (not merged) so a hard-crash
                # worker's stderr is preserved for the crash diagnostic.
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=creationflags,
                start_new_session=os.name != "nt",
            )
        except OSError as exc:
            results[check.name] = Result(
                check,
                f"[gate] could not start check: {exc}\n",
                "",
                127,
                time.monotonic() - started,
            )
        else:
            workers.append((check, process, started))
            threading.Thread(
                target=_collect,
                args=(check, process, started, results, results_lock),
                daemon=True,
            ).start()

    def completed() -> bool:
        with results_lock:
            return len(results) == len(checks)

    deadline = time.monotonic() + GATE_TIMEOUT_SECONDS
    while not completed() and time.monotonic() < deadline:
        time.sleep(0.05)

    if not completed():
        with results_lock:
            pending = {check.name for check in checks if check.name not in results}
        for check, process, _started in workers:
            if check.name in pending:
                _terminate(process)
        grace_deadline = time.monotonic() + TERMINATION_GRACE_SECONDS
        while not completed() and time.monotonic() < grace_deadline:
            time.sleep(0.05)
        with results_lock:
            for check, _process, started in workers:
                if check.name not in results:
                    results[check.name] = Result(
                        check,
                        f"[gate] timed out after {GATE_TIMEOUT_SECONDS} seconds; "
                        "process terminated.\n",
                        "",
                        124,
                        time.monotonic() - started,
                    )

    with results_lock:
        return tuple(results[check.name] for check in checks)


def _status(result: Result) -> str:
    return "PASS" if result.returncode == 0 else "FAIL"


# pytest always ends a healthy run (pass or fail) with a summary line:
# ``781 passed in 36.84s``, ``==== 1 failed, 780 passed in 35.2s ====``,
# ``no tests ran``. A hard C-level death (abort / access violation) truncates
# the output at the last progress dot, so the final non-empty line carries
# none of these tokens.
_PYTEST_SUMMARY_TAIL_RE = re.compile(
    r"\b\d+ (passed|failed|error|skipped)\b|no tests ran"
)


def _pytest_has_summary(output: str) -> bool:
    """Whether pytest output ends with a normal run summary line."""
    for line in reversed(output.splitlines()):
        if not line.strip():
            continue
        return bool(_PYTEST_SUMMARY_TAIL_RE.search(line))
    return False


def _no_summary_death(result: Result) -> bool:
    """pytest exited abnormally without printing its run summary.

    Excludes the gate's own timeout (124): that path synthesizes a result
    whose output is the ``[gate] timed out ...`` message — it lacks a
    summary but is not a mystery crash, so it must not trigger the artifact.
    Also excludes output containing ``INTERNALERROR`` (exit 3): a collection
    error like ``--strict-display-marks`` raising
    ``UnmarkedDisplayTestWarning`` prints its cause in the output — a known
    outcome, not a mystery death, so it must not be labelled as one.
    """
    return (
        result.check.name.startswith("pytest")
        and result.returncode != 0
        and result.returncode != 124
        and "INTERNALERROR" not in result.output
        and not _pytest_has_summary(result.output)
    )


def _termination_note(result: Result) -> str:
    """Human-readable termination cause: POSIX signal or exit code + hex.

    The hex form is load-bearing on Windows, where a C-level abort typically
    exits with code 3 and a hard access violation with 0xC0000005
    (3221225477); without it a mystery ``returncode`` stays a mystery.
    """
    code = result.returncode
    if code < 0:
        try:
            name = signal.Signals(-code).name
        except ValueError:
            name = str(-code)
        return f"killed by signal {-code} ({name})"
    return f"exit code {code} (0x{code & 0xFFFFFFFF:08X})"


def _write_pytest_crash_diagnostic(
    root: Path, result: Result, started_at: datetime
) -> None:
    """Persist a diagnosable dump when the pytest worker dies without a summary.

    Catches the run's exit code (decimal + hex for Win32 status codes), the
    separately-piped stderr stream (the merged pipe used to lose it), and the
    tail of the captured stdout so the in-flight test position is visible.
    """
    tail = "\n".join(result.output.splitlines()[-40:]) or "(empty)"
    stderr_stripped = result.stderr.strip()
    lines = [
        "# pytest worker death diagnostic (generated by Errors.py)",
        "",
        f"Generated: {started_at.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Check:     {result.check.name}",
        f"Command:   {' '.join(result.check.command)}",
        f"Duration:  {result.duration:.2f}s",
        f"Exit:      {_termination_note(result)}",
        "Summary:   MISSING — the worker died before printing a run summary",
        "",
        "## captured stdout (last 40 lines)",
        "",
        tail,
        "",
        "## captured stderr",
        "",
        stderr_stripped if stderr_stripped else "(empty)",
        "",
        "## captured stdout (full)",
        "",
        result.output.rstrip(),
        "",
    ]
    (root / _crash_artifact_name(result.check.name)).write_text(
        "\n".join(lines), encoding="utf-8"
    )


def _maybe_write_crash_diagnostic(
    root: Path, results: Sequence[Result], started_at: datetime
) -> None:
    """Write the crash artifact once when any pytest run died without a summary."""
    for result in results:
        if _no_summary_death(result):
            _write_pytest_crash_diagnostic(root, result, started_at)
            return


def _report(root: Path, results: Sequence[Result], started_at: datetime) -> None:
    lines = [
        "# lint & typecheck report",
        "",
        f"Generated: {started_at.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Root:      {root}",
        f"Interpreter: {sys.executable} ({sys.version.split()[0]})",
        "",
        "## Summary",
        "",
    ]
    for result in results:
        lines.append(
            f"    {result.check.name:<22} {_status(result):<6} "
            f"{result.returncode:<3} {result.duration:.2f}s"
        )
    lines.append("")

    for result in results:
        body = result.output.rstrip()
        stderr_stripped = result.stderr.strip()
        if stderr_stripped:
            body += "\n\n[stderr]\n" + stderr_stripped
        if _no_summary_death(result):
            body += (
                "\n\n[gate] pytest died without printing a run summary "
                f"({_termination_note(result)}); full diagnostic written to "
                f"{_crash_artifact_name(result.check.name)}."
            )
        lines.extend(
            [
                result.check.heading,
                "",
                body,
                "",
                f"{result.check.name} exit code: {result.returncode}",
                "",
            ]
        )

    footer_names = {
        "ruff check": "ruff-check",
        "ruff format --check": "ruff-format",
    }
    codes = " ".join(
        f"{footer_names.get(result.check.name, result.check.name)}={result.returncode}"
        for result in results
    )
    overall = next(
        (result.returncode for result in reversed(results) if result.returncode != 0),
        0,
    )
    lines.extend(
        [
            "## footer =================================================",
            "",
            f"combined: {codes}",
            f"overall exit code: {overall}",
            "",
        ]
    )
    (root / "Errors.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    root = Path(__file__).resolve().parent
    started_at = datetime.now(timezone.utc)
    results = _run_all(_checks(root), root)
    _report(root, results, started_at)
    _maybe_write_crash_diagnostic(root, results, started_at)
    return next(
        (result.returncode for result in reversed(results) if result.returncode != 0),
        0,
    )


if __name__ == "__main__":
    raise SystemExit(main())
