import sys
from types import SimpleNamespace


from src.benchmark import (
    BenchmarkHistory,
    format_speed,
    quality_benchmark,
    run_benchmark,
    speed_benchmark,
)


class FakeLlama:
    """Minimal stand-in for llama_cpp.Llama with scripted responses."""

    def __init__(self, responses=None, timings=None):
        self.responses = responses or {}
        self.timings = timings or {
            "prompt_per_second": 512.0,
            "predicted_per_second": 24.0,
            "prompt_n": 256,
            "predicted_n": 64,
            "prompt_ms": 500.0,
            "predicted_ms": 2666.0,
        }
        self.created = 0

    def create_completion(self, prompt, max_tokens=128, stream=True, temperature=0.0):
        self.created += 1
        text = self.responses.get(prompt, "fallback reply")
        if isinstance(text, str):
            chunks = [{"choices": [{"text": text[: max_tokens]}]}]
        else:
            chunks = [{"choices": [{"text": part}]} for part in text]
        for chunk in chunks:
            yield chunk

    def get_timings(self):
        return dict(self.timings)


def _scripted_llm() -> FakeLlama:
    return FakeLlama(
        {
            "What is 23 + 47? Reply with only the number.": "70",
            "Respond with exactly the JSON object {\"tool\": \"write_file\", "
            '"arguments": {"path": "tmp/note.txt", "content": "hi"}} and nothing else.': (
                '```json\n{"tool": "write_file", '
                '"arguments": {"path": "tmp/note.txt", "content": "hi"}}\n```'
            ),
            "List exactly three fruits, one per line.": "apple\nbanana\ncherry",
            "def add(a, b):\n    return ": "a + b",
            "Reply with exactly the single word: ok": "ok",
        }
    )


def test_speed_benchmark_extracts_metrics():
    result = speed_benchmark(FakeLlama())
    assert result["prompt_tokens"] == 256
    assert result["generated_tokens"] == 64
    assert result["prompt_tokens_per_sec"] == 512.0
    assert result["generation_tokens_per_sec"] == 24.0
    assert result["first_token_s"] is not None
    assert result["first_token_s"] >= 0
    assert result["total_s"] >= 0


def test_speed_benchmark_uses_long_prompt_by_default():
    llm = FakeLlama()
    seen = {}

    def _record(prompt, **kwargs):
        seen["prompt"] = prompt
        yield {"choices": [{"text": "x"}]}

    llm.create_completion = _record
    speed_benchmark(llm)
    assert len(seen["prompt"]) >= 1400


def test_quality_benchmark_all_pass():
    result = quality_benchmark(_scripted_llm())
    assert result["score"] == 100
    assert all(sample["passed"] for sample in result["samples"])


def test_quality_benchmark_scores_failures():
    llm = FakeLlama(
        {
            "What is 23 + 47? Reply with only the number.": "42",
            "Reply with exactly the single word: ok": "ok",
        }
    )
    result = quality_benchmark(llm)
    arithmetic = next(s for s in result["samples"] if s["name"] == "arithmetic")
    assert not arithmetic["passed"]
    assert result["score"] == 20


def test_quality_benchmark_survives_crash():
    llm = FakeLlama()

    def _boom(*args, **kwargs):
        raise RuntimeError("model exploded")

    llm.create_completion = _boom
    result = quality_benchmark(llm)
    assert result["score"] == 0
    assert all(not s["passed"] for s in result["samples"])


def test_format_speed_summary():
    text = format_speed(
        {"prompt_tokens_per_sec": 512.0, "generation_tokens_per_sec": 24.0, "first_token_s": 0.35}
    )
    assert "prompt 512.0 tok/s" in text
    assert "gen 24.0 tok/s" in text
    assert "0.35s" in text


def test_run_benchmark_loads_and_reports(monkeypatch, tmp_path):
    progress = []

    def _fake_llama(**kwargs):
        assert kwargs["verbose"] is False
        return _scripted_llm()

    monkeypatch.setitem(
        sys.modules,
        "llama_cpp",
        SimpleNamespace(Llama=_fake_llama),
    )
    model_path = tmp_path / "tiny.gguf"
    model_path.write_bytes(b"gguf")
    report = run_benchmark(model_path, progress=progress.append)
    assert report["model_path"] == str(model_path.resolve())
    assert report["load_s"] >= 0
    assert report["speed"]["prompt_tokens_per_sec"] == 512.0
    assert report["quality"]["score"] == 100
    assert progress
    assert any("Loading" in m for m in progress)


def test_benchmark_history_roundtrip(tmp_path):
    path = tmp_path / "benchmarks.json"
    history = BenchmarkHistory(path)
    report = {"timestamp": "2026-01-01T00:00:00", "model_path": "m.gguf", "quality": {"score": 90}}
    history.add(report)
    reloaded = BenchmarkHistory(path)
    assert reloaded.entries == [report]
    reloaded.add(report)
    assert len(reloaded.entries) == 1


def test_benchmark_history_caps_entries(tmp_path):
    path = tmp_path / "benchmarks.json"
    history = BenchmarkHistory(path, max_entries=3)
    for i in range(5):
        history.add({"timestamp": str(i), "model_path": f"m{i}.gguf"})
    assert len(history.entries) == 3
    assert history.entries[0]["timestamp"] == "4"
    history2 = BenchmarkHistory(path, max_entries=3)
    assert history2.entries == history.entries
