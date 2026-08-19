import pytest

from src.app import RegressionDialog

REPORT = {
    "timestamp": "2026-08-16T12:00:00",
    "mode": "normalized",
    "threshold": 0.9,
    "total": 2,
    "passed": 1,
    "score": 50,
    "model_path": r"C:\models\tiny.gguf",
    "record_path": r"C:\config\regression_golden.json",
    "cases": [
        {"prompt": "p1", "passed": True, "recorded": "70", "actual": "70", "reason": None},
        {
            "prompt": "p2",
            "passed": False,
            "recorded": "apple",
            "actual": "pear",
            "reason": "mismatch under mode 'normalized'",
        },
    ],
}


@pytest.fixture
def dialog(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr("src.app.REGRESSION_FILE", tmp_path / "regression_reports.json")
    dlg = RegressionDialog()
    qtbot.addWidget(dlg)
    return dlg


def test_dialog_builds_with_controls(dialog):
    assert dialog.model_combo is not None
    assert dialog.context_combo.currentText() == "8192"
    assert dialog.gpu_spin.value() == 0
    assert dialog.mode_combo.currentText() == "normalized"
    assert dialog.threshold_spin.value() == 0.9
    assert dialog.history_table is not None
    assert dialog.golden_edit.text()


def test_rejected_model_path_shows_warning(dialog, monkeypatch):
    dialog.model_combo.setCurrentText("C:/does/not/exist.gguf")
    warnings = []

    def _warning(*args, **kwargs):
        warnings.append(args)
        return None

    monkeypatch.setattr("src.app.QMessageBox.warning", _warning)
    dialog._run()
    assert warnings
    assert dialog._thread is None


def test_record_finished_renders_and_keeps_buttons(dialog, monkeypatch):
    monkeypatch.setattr("src.app.QMessageBox.warning", lambda *a, **k: None)
    dialog._on_finished({"mode": "record", "record_path": "x.json", "total": 5})
    text = dialog.results.toPlainText()
    assert "5 baseline cases" in text
    assert "x.json" in text
    assert dialog.run_button.isEnabled()
    assert dialog.record_button.isEnabled()
    assert dialog._history.entries == []


def test_replay_finished_renders_and_persists(dialog, monkeypatch):
    monkeypatch.setattr("src.app.QMessageBox.warning", lambda *a, **k: None)
    dialog._on_finished({"mode": "replay", "report": REPORT})
    text = dialog.results.toPlainText()
    assert "50/100" in text
    assert "1/2" in text
    assert "[PASS] p1" in text
    assert "[FAIL] p2" in text
    assert dialog.run_button.isEnabled()
    assert dialog._history.entries == [REPORT]


def test_history_table_refreshed(dialog, monkeypatch):
    monkeypatch.setattr("src.app.QMessageBox.warning", lambda *a, **k: None)
    dialog._on_finished({"mode": "replay", "report": REPORT})
    dialog._on_finished({"mode": "replay", "report": REPORT})
    assert dialog.history_table.rowCount() == 1
    assert "50/100" in dialog.history_table.item(0, 2).text()


def test_failed_run_reenables_buttons(dialog, monkeypatch):
    monkeypatch.setattr("src.app.QMessageBox.warning", lambda *a, **k: None)
    dialog.run_button.setEnabled(False)
    dialog.record_button.setEnabled(False)
    dialog._on_failed("boom")
    assert dialog.run_button.isEnabled()
    assert dialog.record_button.isEnabled()
    assert "boom" in dialog.results.toPlainText()
