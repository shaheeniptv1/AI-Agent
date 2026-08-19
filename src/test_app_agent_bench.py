import pytest

from src.app import AgentBenchDialog

SUMMARY = {
    "timestamp": "2026-08-16T12:00:00",
    "total": 6,
    "passed": 5,
    "score": 83,
    "tasks": [
        {
            "task_id": "create-function",
            "name": "Create a greeting function",
            "passed": True,
            "error": None,
            "duration_s": 1.5,
            "checks": [{"description": "file exists: greeting.py", "passed": True}],
        },
        {
            "task_id": "fix-bug",
            "name": "Fix an off-by-one bug",
            "passed": False,
            "error": None,
            "duration_s": 2.0,
            "checks": [
                {"description": "command output contains '30'", "passed": False},
            ],
        },
    ],
}


@pytest.fixture
def dialog(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr("src.app.AGENT_BENCH_FILE", tmp_path / "agent_benchmarks.json")
    dlg = AgentBenchDialog()
    qtbot.addWidget(dlg)
    return dlg


def test_dialog_builds_with_controls(dialog):
    assert dialog.model_combo is not None
    assert dialog.context_combo.currentText() == "8192"
    assert dialog.gpu_spin.value() == 0
    assert dialog.history_table is not None
    assert "standardized coding tasks" in dialog.task_label.text()


def test_rejected_model_path_shows_warning(dialog, monkeypatch):
    dialog.model_combo.setCurrentText("C:/does/not/exist.gguf")
    warnings = []

    def _warning(*args, **kwargs):
        warnings.append(args)
        return None

    monkeypatch.setattr("src.app.QMessageBox.warning", _warning)
    dialog._start()
    assert warnings
    assert dialog._thread is None


def test_agent_bench_finished_renders_and_persists(dialog, monkeypatch):
    monkeypatch.setattr("src.app.QMessageBox.warning", lambda *a, **k: None)
    dialog._on_finished(SUMMARY)
    text = dialog.results.toPlainText()
    assert "83/100" in text
    assert "5/6" in text
    assert "[PASS] Create a greeting function" in text
    assert "[FAIL] Fix an off-by-one bug" in text
    assert dialog.run_button.isEnabled()
    assert dialog._history.entries == [SUMMARY]


def test_history_table_refreshed(dialog, monkeypatch):
    monkeypatch.setattr("src.app.QMessageBox.warning", lambda *a, **k: None)
    dialog._on_finished(SUMMARY)
    dialog._on_finished(SUMMARY)
    assert dialog.history_table.rowCount() == 1
    assert "83/100" in dialog.history_table.item(0, 2).text()


def test_failed_run_reenables_button(dialog, monkeypatch):
    monkeypatch.setattr("src.app.QMessageBox.warning", lambda *a, **k: None)
    dialog.run_button.setEnabled(False)
    dialog._on_failed("boom")
    assert dialog.run_button.isEnabled()
    assert "boom" in dialog.results.toPlainText()
