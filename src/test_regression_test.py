import sys
from types import SimpleNamespace

import pytest

from src.regression_test import (
    RecordedCase,
    RegressionHistory,
    compare,
    default_cases,
    format_report,
    load_recorded,
    record_outputs,
    replay_outputs,
    run_regression,
    save_recorded,
)


class FakeLlama:
    """Minimal stand-in for llama_cpp.Llama with scripted responses."""

    def __init__(self, responses=None, fallback="fallback reply"):
        self.responses = responses or {}
        self.fallback = fallback
        self.created = 0

    def create_completion(self, prompt, max_tokens=128, stream=True, temperature=0.0):
        self.created += 1
        text = self.responses.get(prompt, self.fallback)
        if isinstance(text, str):
            chunks = [{"choices": [{"text": text[: max_tokens]}]}]
        else:
            chunks = [{"choices": [{"text": part}]} for part in text]
        for chunk in chunks:
            yield chunk


def _recorded_llm():
    return FakeLlama(
        {
            "What is 23 + 47? Reply with only the number.": "70",
            "Respond with exactly the JSON object {\"tool\": \"write_file\", "
            '"arguments": {"path": "tmp/note.txt", "content": "hi"}} and nothing else.': (
                '{"tool": "write_file", "arguments": {"path": "tmp/note.txt", "content": "hi"}}'
            ),
            "List exactly three fruits, one per line.": "apple\nbanana\ncherry",
            "def add(a, b):\n    return ": "a + b",
            "Reply with exactly the single word: ok": "ok",
        }
    )


def test_default_cases_stable():
    cases = default_cases()
    assert len(cases) == 5
    assert all(isinstance(c, str) and c for c in cases)


def test_record_outputs_captures_responses():
    llm = _recorded_llm()
    records = record_outputs(llm)
    assert len(records) == 5
    by_prompt = {r.prompt: r.recorded for r in records}
    assert by_prompt["What is 23 + 47? Reply with only the number."] == "70"
    assert "apple\nbanana\ncherry" in by_prompt["List exactly three fruits, one per line."]


def test_record_outputs_uses_provided_cases():
    llm = FakeLlama({"hi": "hello"})
    records = record_outputs(llm, cases=["hi"])
    assert len(records) == 1
    assert records[0].prompt == "hi"
    assert records[0].recorded == "hello"


def test_record_outputs_survives_crash():
    llm = FakeLlama()

    def _boom(*args, **kwargs):
        raise RuntimeError("model exploded")

    llm.create_completion = _boom
    records = record_outputs(llm)
    assert len(records) == 5
    assert all(r.recorded == "" for r in records)


def test_recorded_roundtrip(tmp_path):
    path = tmp_path / "golden.json"
    records = [RecordedCase(prompt="p", recorded="r")]
    save_recorded(path, records)
    reloaded = load_recorded(path)
    assert reloaded == records


def test_load_recorded_rejects_garbage(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"cases": "nope"}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_recorded(path)


def test_compare_modes():
    assert compare(" 70 ", "70", mode="exact")
    assert not compare("70", "71", mode="exact")
    assert compare("Apple\nBanana", "apple banana", mode="normalized")
    assert not compare("Apple\nBanana", "pear", mode="normalized")
    assert compare("Hello world", "Hello, world!", mode="similar", threshold=0.8)
    assert not compare("Hello world", "Complete garbage", mode="similar", threshold=0.8)
    with pytest.raises(ValueError):
        compare("a", "b", mode="bogus")


def test_replay_outputs_all_pass():
    llm = _recorded_llm()
    records = record_outputs(llm)
    report = replay_outputs(llm, records)
    assert report["total"] == 5
    assert report["passed"] == 5
    assert report["score"] == 100
    assert all(c["passed"] for c in report["cases"])
    assert report["mode"] == "normalized"


def test_replay_outputs_detects_drift():
    golden = [RecordedCase(prompt="What is 23 + 47? Reply with only the number.", recorded="70")]
    llm = FakeLlama({"What is 23 + 47? Reply with only the number.": "71"})
    report = replay_outputs(llm, golden)
    case = report["cases"][0]
    assert not case["passed"]
    assert case["reason"]
    assert report["score"] == 0


def test_replay_outputs_survives_crash():
    golden = [RecordedCase(prompt="hi", recorded="hello")]
    llm = FakeLlama()

    def _boom(*args, **kwargs):
        raise RuntimeError("model exploded")

    llm.create_completion = _boom
    report = replay_outputs(llm, golden)
    assert report["score"] == 0
    assert "model exploded" in report["cases"][0]["error"]


def test_replay_rejects_unknown_mode():
    with pytest.raises(ValueError):
        replay_outputs(FakeLlama(), [], mode="bogus")


def test_run_regression_loads_and_replays(monkeypatch, tmp_path):
    golden_path = tmp_path / "golden.json"
    save_recorded(golden_path, [RecordedCase(prompt="hi", recorded="hello")])
    model_path = tmp_path / "tiny.gguf"
    model_path.write_bytes(b"gguf")
    progress = []

    def _fake_llama(**kwargs):
        assert kwargs["verbose"] is False
        return FakeLlama({"hi": "hello"})

    monkeypatch.setitem(
        sys.modules,
        "llama_cpp",
        SimpleNamespace(Llama=_fake_llama),
    )
    report = run_regression(model_path, golden_path, progress=progress.append)
    assert report["model_path"] == str(model_path.resolve())
    assert report["record_path"] == str(golden_path.resolve())
    assert report["score"] == 100
    assert any("Loading" in m for m in progress)


def test_run_regression_missing_golden(monkeypatch, tmp_path):
    model_path = tmp_path / "tiny.gguf"
    model_path.write_bytes(b"gguf")
    with pytest.raises(FileNotFoundError):
        run_regression(model_path, tmp_path / "missing.json")


def test_format_report_shows_cases():
    report = {
        "score": 50,
        "passed": 1,
        "total": 2,
        "mode": "normalized",
        "cases": [
            {"prompt": "p1", "passed": True, "reason": None},
            {"prompt": "p2", "passed": False, "reason": "mismatch under mode 'normalized'"},
        ],
    }
    text = format_report(report)
    assert "50/100" in text
    assert "1/2" in text
    assert "[PASS] p1" in text
    assert "[FAIL] p2" in text
    assert "mismatch" in text


def test_format_report_similar_mode_includes_threshold():
    # Regression guard for the nested-f-string SyntaxError that previously
    # broke importing src.regression_test (and thus src.app) on Python 3.12+.
    report = {
        "score": 90,
        "passed": 2,
        "total": 2,
        "mode": "similar",
        "threshold": 0.85,
        "cases": [{"prompt": "p1", "passed": True, "reason": None}],
    }
    text = format_report(report)
    assert "Match mode: similar (threshold 0.85)" in text


def test_regression_history_roundtrip(tmp_path):
    path = tmp_path / "regression.json"
    history = RegressionHistory(path)
    report = {"timestamp": "2026-01-01T00:00:00", "score": 80, "passed": 4, "total": 5}
    history.add(report)
    reloaded = RegressionHistory(path)
    assert reloaded.entries == [report]
    reloaded.add(report)
    assert len(reloaded.entries) == 1


def test_regression_history_caps_entries(tmp_path):
    path = tmp_path / "regression.json"
    history = RegressionHistory(path, max_entries=3)
    for i in range(5):
        history.add({"timestamp": str(i), "score": i})
    assert len(history.entries) == 3
    assert history.entries[0]["timestamp"] == "4"
    reloaded = RegressionHistory(path, max_entries=3)
    assert reloaded.entries == history.entries
