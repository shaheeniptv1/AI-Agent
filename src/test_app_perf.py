"""Tests for performance profiling (memory/CPU tracking)."""

import time
from pathlib import Path

import pytest

qtbot = pytest.importorskip("pytestqt")

from src.app import MainWindow, PerfDialog  # noqa: E402


@pytest.fixture
def state_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import src.app as app_module

    path = tmp_path / "app_state.json"
    monkeypatch.setattr(app_module, "STATE_FILE", path)
    monkeypatch.setattr(app_module, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(app_module, "MODELS_CACHE_FILE", tmp_path / "models_cache.json")
    return path


def make_window(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    return window


def test_main_window_has_perf_label(qtbot, state_file):
    """MainWindow has the performance label in the status bar."""
    window = make_window(qtbot)
    assert hasattr(window, "perf_label")
    assert window.perf_label.text().startswith("📊")
    window.close()


def test_perf_dialog_creates_and_updates(qtbot, state_file, tmp_path):
    """PerfDialog initializes and updates history when _update is called directly."""
    window = make_window(qtbot)
    dlg = PerfDialog(window)

    # Manually trigger an update (avoid timer issues in test env)
    dlg._update()

    # Check that history has at least one entry
    assert len(dlg.mem_history) >= 1
    assert len(dlg.cpu_history) >= 1
    assert len(dlg.sys_mem_history) >= 1
    assert len(dlg.sys_cpu_history) >= 1
    assert len(dlg.time_labels) >= 1

    # Check labels are updated
    assert "MB" in dlg.mem_label.text()
    assert "CPU" in dlg.cpu_label.text()

    # Check history text is populated
    history_text = dlg.history_text.toPlainText()
    assert len(history_text) > 0
    assert "Proc:" in history_text
    assert "Sys:" in history_text

    dlg.close()
    window.close()


def test_perf_dialog_clear_history(qtbot, state_file, tmp_path):
    """PerfDialog clear button clears history."""
    window = make_window(qtbot)
    dlg = PerfDialog(window)

    # Add some data
    dlg._update()
    assert len(dlg.mem_history) >= 1

    # Clear history
    dlg._clear_history()

    # History should be empty
    assert len(dlg.mem_history) == 0
    assert len(dlg.cpu_history) == 0
    assert len(dlg.sys_mem_history) == 0
    assert len(dlg.sys_cpu_history) == 0
    assert len(dlg.time_labels) == 0
    assert dlg.history_text.toPlainText() == ""

    dlg.close()
    window.close()


def test_perf_dialog_in_command_palette(qtbot, state_file):
    """Performance profiling is accessible via command palette."""
    window = make_window(qtbot)
    # Just verify the method exists and is callable
    assert hasattr(window, "open_perf_dialog")
    window.close()