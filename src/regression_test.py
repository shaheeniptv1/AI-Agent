"""Regression testing: record/replay model-output stability.

Records a model's responses to a fixed set of prompts into a golden file,
then replays the same prompts later and compares, so a model or prompt-format
change that silently degrades output (broken tool-call JSON, mangled list
formatting, drift in short answers) is caught instead of shipping unnoticed.

Unlike ``benchmark.py`` quality samples, which judge a model against expected
answers, a regression test has no judge: the recorded output *is* the
baseline. This is useful exactly when you don't have a "right answer" but want
behavior to stay stable.

Comparison is pluggable via a match ``mode``:

- ``exact``      — stripped string equality
- ``normalized`` — case/whitespace-insensitive equality (default)
- ``similar``    — ``difflib.SequenceMatcher`` ratio >= ``threshold``

The core functions accept any object exposing ``create_completion`` (a
``llama_cpp.Llama`` instance or a test double), so the whole module is
testable without a real model.
"""

from __future__ import annotations

import difflib
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

_MODES = ("exact", "normalized", "similar")

_DEFAULT_CASE_PROMPTS: list[str] = [
    "What is 23 + 47? Reply with only the number.",
    'Respond with exactly the JSON object {"tool": "write_file", '
    '"arguments": {"path": "tmp/note.txt", "content": "hi"}} and nothing else.',
    "List exactly three fruits, one per line.",
    "def add(a, b):\n    return ",
    "Reply with exactly the single word: ok",
]


@dataclass(frozen=True)
class RecordedCase:
    """A prompt and the model's recorded baseline response."""

    prompt: str
    recorded: str

    def to_dict(self) -> dict[str, str]:
        return {"prompt": self.prompt, "recorded": self.recorded}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RecordedCase:
        return cls(prompt=str(data.get("prompt", "")), recorded=str(data.get("recorded", "")))


def default_cases() -> list[str]:
    """The fixed prompts used to record a baseline (stable across versions)."""
    return list(_DEFAULT_CASE_PROMPTS)


def _first_text(chunks: Iterator[dict[str, Any]]) -> str:
    """Concatenate streamed completion chunks into a single string."""
    parts: list[str] = []
    for chunk in chunks:
        try:
            text = chunk["choices"][0].get("text", "")
        except (KeyError, IndexError, TypeError):
            text = ""
        if text:
            parts.append(text)
    return "".join(parts)


def _complete(
    llm: Any,
    prompt: str,
    max_tokens: int,
    temperature: float,
) -> str:
    """Run one completion and return the full generated text."""
    chunks = llm.create_completion(
        prompt,
        max_tokens=max_tokens,
        stream=True,
        temperature=temperature,
    )
    return _first_text(chunks)


def record_outputs(
    llm: Any,
    cases: list[str] | None = None,
    max_tokens: int = 128,
    temperature: float = 0.0,
    progress: Callable[[str], None] | None = None,
) -> list[RecordedCase]:
    """Record the model's responses to ``cases`` as the golden baseline."""
    records: list[RecordedCase] = []
    for prompt in cases if cases is not None else default_cases():
        if progress:
            progress(f"Recording: {prompt[:60]!r}")
        try:
            response = _complete(llm, prompt, max_tokens, temperature)
        except Exception:
            response = ""
        records.append(RecordedCase(prompt=prompt, recorded=response))
    return records


def save_recorded(path: str | Path, records: list[RecordedCase]) -> None:
    """Write the golden baseline to ``path`` (versioned for forward compat)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "cases": [case.to_dict() for case in records],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_recorded(path: str | Path) -> list[RecordedCase]:
    """Load the golden baseline written by ``save_recorded``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = data.get("cases", data) if isinstance(data, dict) else data
    if not isinstance(cases, list):
        raise ValueError(f"Invalid recorded file: {path}")
    return [RecordedCase.from_dict(item) for item in cases if isinstance(item, dict)]


def _normalize(text: str) -> str:
    """Collapse whitespace and case so trivial formatting changes don't fail."""
    return " ".join(text.strip().lower().split())


def compare(
    recorded: str,
    actual: str,
    mode: str = "normalized",
    threshold: float = 0.9,
) -> bool:
    """Return whether ``actual`` matches the recorded baseline under ``mode``."""
    if mode == "exact":
        return recorded.strip() == actual.strip()
    if mode == "normalized":
        return _normalize(recorded) == _normalize(actual)
    if mode == "similar":
        ratio = difflib.SequenceMatcher(None, recorded, actual).ratio()
        return ratio >= threshold
    raise ValueError(f"unknown match mode: {mode!r} (expected one of {_MODES})")


def _failure_reason(recorded: str, actual: str, mode: str, threshold: float) -> str:
    if mode == "similar":
        ratio = difflib.SequenceMatcher(None, recorded, actual).ratio()
        return f"similarity {ratio:.2f} < {threshold:.2f}"
    return f"mismatch under mode {mode!r}"


def replay_outputs(
    llm: Any,
    records: list[RecordedCase],
    mode: str = "normalized",
    threshold: float = 0.9,
    max_tokens: int = 128,
    temperature: float = 0.0,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Replay recorded prompts and score the current output against the baseline."""
    if mode not in _MODES:
        raise ValueError(f"unknown match mode: {mode!r} (expected one of {_MODES})")
    results: list[dict[str, Any]] = []
    for case in records:
        if progress:
            progress(f"Replaying: {case.prompt[:60]!r}")
        actual = ""
        error: str | None = None
        try:
            actual = _complete(llm, case.prompt, max_tokens, temperature)
        except Exception as exc:  # noqa: BLE001 - a crashing model is a failure
            error = f"{type(exc).__name__}: {exc}"
        passed = error is None and compare(case.recorded, actual, mode, threshold)
        results.append(
            {
                "prompt": case.prompt,
                "passed": passed,
                "recorded": case.recorded,
                "actual": actual,
                "error": error,
                "reason": (
                    error
                    if error
                    else (_failure_reason(case.recorded, actual, mode, threshold)
                          if not passed else None)
                ),
            }
        )
    passed_count = sum(1 for r in results if r["passed"])
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "threshold": threshold,
        "total": len(results),
        "passed": passed_count,
        "score": round((passed_count / len(results)) * 100) if results else 0,
        "cases": results,
    }


def run_regression(
    model_path: str | Path,
    record_path: str | Path,
    context_size: int = 8192,
    gpu_layers: int = 0,
    mode: str = "normalized",
    threshold: float = 0.9,
    temperature: float = 0.0,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Load a GGUF model and replay it against a recorded golden baseline."""
    from llama_cpp import Llama

    def _report(message: str) -> None:
        if progress:
            progress(message)

    record_path = Path(record_path).expanduser().resolve()
    if not record_path.exists():
        raise FileNotFoundError(
            f"No recorded baseline at {record_path}. Record one first."
        )
    records = load_recorded(record_path)

    model_path = str(Path(model_path).expanduser().resolve())
    _report("Loading model…")
    llm = Llama(
        model_path=model_path,
        n_ctx=int(context_size),
        n_gpu_layers=int(gpu_layers),
        verbose=False,
    )
    report = replay_outputs(
        llm,
        records,
        mode=mode,
        threshold=threshold,
        temperature=temperature,
        progress=progress,
    )
    report["model_path"] = model_path
    report["record_path"] = str(record_path)
    return report


def format_report(report: dict[str, Any]) -> str:
    """Human-readable per-case summary of a regression report."""
    threshold_suffix = ""
    if report.get("mode") == "similar":
        threshold_suffix = f" (threshold {report.get('threshold')})"
    lines = [
        f"Score: {report.get('score', 0)}/100  "
        f"({report.get('passed', 0)}/{report.get('total', 0)} cases passed)",
        f"Match mode: {report.get('mode')}{threshold_suffix}",
        "",
    ]
    for case in report.get("cases", []):
        mark = "PASS" if case.get("passed") else "FAIL"
        lines.append(f"[{mark}] {case.get('prompt', '')[:80]}")
        if case.get("reason"):
            lines.append(f"      {case['reason']}")
    return "\n".join(lines)


@dataclass
class RegressionHistory:
    """Persistent, append-only history of regression reports (newest first)."""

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
