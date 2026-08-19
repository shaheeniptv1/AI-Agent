
import pytest

from src.app import BenchmarkDialog

REPORT = {
    "timestamp": "2026-08-14T12:00:00",
    "model_path": r"C:\models\tiny.gguf",
    "context_size": 8192,
    "gpu_layers": 0,
    "load_s": 1.2,
    "speed": {
        "prompt_tokens": 256,
        "generated_tokens": 64,
        "prompt_tokens_per_sec": 512.0,
        "generation_tokens_per_sec": 24.0,
        "first_token_s": 0.35,
        "total_s": 3.0,
        "last_chunk_s": 3.0,
    },
    "quality": {
        "score": 100,
        "samples": [
            {"name": "arithmetic", "prompt": "?", "passed": True, "response": "70"},
            {"name": "tool-call json", "prompt": "?", "passed": True, "response": "{}"},
        ],
    },
}


@pytest.fixture
def dialog(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr("src.app.BENCHMARK_FILE", tmp_path / "benchmarks.json")
    dlg = BenchmarkDialog()
    qtbot.addWidget(dlg)
    return dlg


def test_dialog_builds_with_controls(dialog):
    assert dialog.model_combo is not None
    assert dialog.context_combo.currentText() == "8192"
    assert dialog.gpu_spin.value() == 0
    assert dialog.history_table is not None


def test_rejected_model_path_shows_warning(dialog, monkeypatch):
    dialog.model_combo.setCurrentText("C:/does/not/exist.gguf")
    warnings = []

    def _warning(*args, **kwargs):
        warnings.append(args)
        return None

    monkeypatch.setattr("src.app.QMessageBox.warning", _warning)
    dialog._start_benchmark()
    assert warnings
    assert dialog._thread is None


def test_benchmark_finished_renders_and_persists(dialog, monkeypatch):
    monkeypatch.setattr("src.app.QMessageBox.warning", lambda *a, **k: None)
    dialog._on_benchmark_finished(REPORT)
    assert "24.0" in dialog.results.toPlainText()
    assert "100/100" in dialog.results.toPlainText()
    assert "[PASS] arithmetic" in dialog.results.toPlainText()
    assert dialog.run_button.isEnabled()
    assert dialog._history.entries == [REPORT]


def test_history_table_refreshed(dialog, monkeypatch):
    monkeypatch.setattr("src.app.QMessageBox.warning", lambda *a, **k: None)
    dialog._on_benchmark_finished(REPORT)
    dialog._on_benchmark_finished(REPORT)
    assert dialog.history_table.rowCount() == 1
    assert dialog.history_table.item(0, 3).text() == "100/100"


def test_failed_benchmark_reenables_button(dialog, monkeypatch):
    monkeypatch.setattr("src.app.QMessageBox.warning", lambda *a, **k: None)
    dialog.run_button.setEnabled(False)
    dialog._on_benchmark_failed("boom")
    assert dialog.run_button.isEnabled()
    assert "boom" in dialog.results.toPlainText()
