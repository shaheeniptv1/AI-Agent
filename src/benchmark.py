"""Built-in model benchmarking: speed and quality comparison for local GGUF models.

Speed metrics come from llama-cpp's own timings (tokens/second for prompt
evaluation and generation) plus wall-clock time to first token. Quality is a
lightweight, self-contained proxy scored from a small set of deterministic
tasks (arithmetic, tool-call JSON format, list formatting, code completion,
and instruction-following) so no external judge model is required.

The core functions accept any object exposing ``create_completion`` and
``get_timings`` (a ``llama_cpp.Llama`` instance or a test double), which keeps
the module fully testable without loading a real model.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

_SPEED_PROMPT_BASE = (
    "The craft of building reliable software grows from small, deliberate "
    "habits: reading before writing, testing before shipping, and naming "
    "things precisely. A clear name carries intent that a comment would need "
    "paragraphs to explain. Short functions that do one thing compose into "
    "systems that are easy to reason about and even easier to change. When "
    "each piece stays small, the whole stays humble. Good architecture is "
    "not a grand blueprint drawn up front; it is the patient result of "
    "thousands of small decisions that each keep the code honest. We measure "
    "progress in working software, not in lines written. We refactor when a "
    "name lies, when a function grows teeth, when a test starts guessing. "
    "Automation is a force multiplier, but only when the underlying process "
    "is already clear. The machine should do the repetitive work while the "
    "mind focuses on the parts that need judgment: choosing abstractions, "
    "weighing trade-offs, and knowing when a clever idea is really a trap. "
)

_QUALITY_MAX_RESPONSE = 400


def _build_speed_prompt(min_chars: int = 1400) -> str:
    """Build a fixed prose prompt of at least ``min_chars`` characters."""
    repeats = (min_chars // len(_SPEED_PROMPT_BASE)) + 1
    return _SPEED_PROMPT_BASE * repeats


_SPEED_PROMPT = _build_speed_prompt()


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


def speed_benchmark(
    llm: Any,
    prompt: str | None = None,
    max_tokens: int = 64,
) -> dict[str, Any]:
    """Measure load-independent speed metrics for a loaded model.

    Returns a dict with prompt/generation tokens per second (from the
    model's own timings), wall-clock time to first token, and token counts.
    """
    prompt = prompt or _SPEED_PROMPT
    first_token_s: float | None = None
    started = time.monotonic()
    last_tick = started

    def _chunks() -> Iterator[dict[str, Any]]:
        nonlocal first_token_s, last_tick
        for chunk in llm.create_completion(
            prompt,
            max_tokens=max_tokens,
            stream=True,
            temperature=0.0,
        ):
            now = time.monotonic()
            if first_token_s is None:
                text = chunk.get("choices", [{}])[0].get("text", "")
                if text:
                    first_token_s = now - started
            last_tick = now
            yield chunk

    generated = _first_text(_chunks())
    total_s = time.monotonic() - started
    timings: dict[str, Any] = {}
    if hasattr(llm, "get_timings"):
        try:
            timings = dict(llm.get_timings() or {})
        except Exception:
            timings = {}

    def _safe(key: str, default: float = 0.0) -> float:
        value = timings.get(key, default)
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    return {
        "prompt_tokens": int(_safe("prompt_n")),
        "generated_tokens": int(_safe("predicted_n")) or len(generated),
        "prompt_tokens_per_sec": round(_safe("prompt_per_second"), 2),
        "generation_tokens_per_sec": round(_safe("predicted_per_second"), 2),
        "first_token_s": round(first_token_s, 3) if first_token_s is not None else None,
        "total_s": round(total_s, 3),
        "last_chunk_s": round(last_tick - started, 3),
    }


def _contains(substrings: list[str]) -> Callable[[str], bool]:
    def _check(response: str) -> bool:
        lowered = response.lower()
        return any(sub in lowered for sub in substrings)

    return _check


def _parse_tool_json(response: str) -> bool:
    text = response.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return False
    if not isinstance(data, dict):
        return False
    return data.get("tool") == "write_file" and isinstance(data.get("arguments"), dict)


def _check_lines(n: int) -> Callable[[str], bool]:
    def _check(response: str) -> bool:
        lines = [ln.strip() for ln in response.splitlines() if ln.strip()]
        return len(lines) >= n

    return _check


def _check_exact(response: str) -> bool:
    return response.strip().lower() == "ok"


_QUALITY_SAMPLES: list[tuple[str, str, Callable[[str], bool]]] = [
    (
        "arithmetic",
        "What is 23 + 47? Reply with only the number.",
        _contains(["70"]),
    ),
    (
        "tool-call json",
        'Respond with exactly the JSON object {"tool": "write_file", '
        '"arguments": {"path": "tmp/note.txt", "content": "hi"}} and nothing else.',
        _parse_tool_json,
    ),
    (
        "list formatting",
        "List exactly three fruits, one per line.",
        _check_lines(3),
    ),
    (
        "code completion",
        "def add(a, b):\n    return ",
        _contains(["a + b", "a+b", "a + b"]),
    ),
    (
        "instruction following",
        "Reply with exactly the single word: ok",
        _check_exact,
    ),
]


def quality_benchmark(
    llm: Any,
    temperature: float = 0.0,
    max_tokens: int = 128,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the deterministic quality samples against ``llm`` and score them."""
    results: list[dict[str, Any]] = []
    for name, prompt, checker in _QUALITY_SAMPLES:
        if progress:
            progress(f"Quality sample: {name}")
        passed = False
        response = ""
        try:
            chunks = llm.create_completion(
                prompt,
                max_tokens=max_tokens,
                stream=True,
                temperature=temperature,
            )
            response = _first_text(chunks)[:_QUALITY_MAX_RESPONSE]
            passed = checker(response)
        except Exception:
            passed = False
        results.append(
            {
                "name": name,
                "prompt": prompt,
                "passed": passed,
                "response": response,
            }
        )
    passed_count = sum(1 for r in results if r["passed"])
    return {
        "score": round((passed_count / len(results)) * 100) if results else 0,
        "samples": results,
    }


def run_benchmark(
    model_path: str | Path,
    context_size: int = 8192,
    gpu_layers: int = 0,
    temperature: float = 0.0,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Load a GGUF model and run the full speed + quality benchmark.

    Returns a report dict suitable for persistence via ``BenchmarkHistory``.
    """
    from llama_cpp import Llama

    def _report(message: str) -> None:
        if progress:
            progress(message)

    model_path = str(Path(model_path).expanduser().resolve())
    _report("Loading model…")
    loaded = time.monotonic()
    llm = Llama(
        model_path=model_path,
        n_ctx=int(context_size),
        n_gpu_layers=int(gpu_layers),
        verbose=False,
    )
    load_s = round(time.monotonic() - loaded, 2)

    _report("Measuring generation speed…")
    speed = speed_benchmark(llm)
    quality = quality_benchmark(llm, temperature=temperature, progress=progress)

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_path": model_path,
        "context_size": int(context_size),
        "gpu_layers": int(gpu_layers),
        "load_s": load_s,
        "speed": speed,
        "quality": quality,
    }
    return report


def format_speed(speed: dict[str, Any]) -> str:
    """Human-readable one-line summary of a speed result."""
    gen = speed.get("generation_tokens_per_sec", 0.0)
    prompt = speed.get("prompt_tokens_per_sec", 0.0)
    first = speed.get("first_token_s")
    first_text = f"{first:.2f}s" if first is not None else "n/a"
    return (
        f"prompt {prompt:.1f} tok/s | gen {gen:.1f} tok/s | "
        f"first token {first_text}"
    )


@dataclass
class BenchmarkHistory:
    """Persistent, append-only history of benchmark reports (newest first)."""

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
