"""Tests for session replay (audit log browser)."""

import json
from pathlib import Path

import pytest

qtbot = pytest.importorskip("pytestqt")

from src.app import MainWindow, SessionReplayDialog  # noqa: E402


@pytest.fixture
def state_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import src.app as app_module

    path = tmp_path / "app_state.json"
    monkeypatch.setattr(app_module, "STATE_FILE", path)
    monkeypatch.setattr(app_module, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(app_module, "MODELS_CACHE_FILE", tmp_path / "models_cache.json")
    return path


def make_window(qtbot):
    from src.app import MainWindow

    window = MainWindow()
    qtbot.addWidget(window)
    return window


def test_session_replay_dialog_loads_audit_log(qtbot, state_file, tmp_path):
    """SessionReplayDialog reads and displays the audit log."""
    workspace = tmp_path / "ws"
    workspace.mkdir()

    # Create a fake audit log
    audit_log = workspace / ".agent-audit.jsonl"
    entries = [
        {
            "ts": "2026-08-16T10:00:00",
            "tool": "write_file",
            "args": {"path": "test.py", "content": "print(1)"},
            "ok": True,
            "output": "File written",
            "elapsed_ms": 12,
        },
        {
            "ts": "2026-08-16T10:00:05",
            "tool": "run_command",
            "args": {"command": "python test.py"},
            "ok": True,
            "output": "1",
            "elapsed_ms": 45,
        },
        {
            "ts": "2026-08-16T10:00:10",
            "tool": "read_file",
            "args": {"path": "test.py"},
            "ok": False,
            "output": "Not found",
            "elapsed_ms": 3,
        },
    ]
    audit_log.write_text("\n".join(json.dumps(e) for e in entries), encoding="utf-8")

    dlg = SessionReplayDialog(workspace)
    # Check entries loaded
    assert dlg.list_widget.count() == 3
    assert "write_file" in dlg.list_widget.item(0).text()
    assert "run_command" in dlg.list_widget.item(1).text()
    assert "read_file" in dlg.list_widget.item(2).text()
    # Check detail view updates on selection
    dlg.list_widget.setCurrentRow(0)
    assert "write_file" in dlg.detail_text.toPlainText()
    dlg.list_widget.setCurrentRow(2)
    assert "read_file" in dlg.detail_text.toPlainText()
    dlg.close()


def test_session_replay_dialog_empty_workspace(qtbot, state_file, tmp_path):
    """Dialog handles missing audit log gracefully."""
    workspace = tmp_path / "empty_ws"
    workspace.mkdir()

    dlg = SessionReplayDialog(workspace)
    assert dlg.list_widget.count() == 0
    assert "No audit log found" in dlg.file_label.text()
    dlg.close()


def test_session_replay_dialog_navigation(qtbot, state_file, tmp_path):
    """Prev/Next buttons navigate through entries."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    audit_log = workspace / ".agent-audit.jsonl"
    entries = [
        {"ts": "2026-08-16T10:00:00", "tool": "tool1", "ok": True, "output": "", "elapsed_ms": 1},
        {"ts": "2026-08-16T10:00:01", "tool": "tool2", "ok": True, "output": "", "elapsed_ms": 2},
        {"ts": "2026-08-16T10:00:02", "tool": "tool3", "ok": True, "output": "", "elapsed_ms": 3},
    ]
    audit_log.write_text("\n".join(json.dumps(e) for e in entries), encoding="utf-8")

    dlg = SessionReplayDialog(workspace)
    assert dlg.current_index == 0
    assert dlg.prev_btn.isEnabled() is False
    assert dlg.next_btn.isEnabled() is True

    dlg._go_next()
    assert dlg.current_index == 1
    assert dlg.prev_btn.isEnabled() is True
    assert dlg.next_btn.isEnabled() is True

    dlg._go_next()
    assert dlg.current_index == 2
    assert dlg.prev_btn.isEnabled() is True
    assert dlg.next_btn.isEnabled() is False

    dlg._go_prev()
    assert dlg.current_index == 1
    dlg.close()


def test_main_window_has_replay_button(qtbot, state_file):
    """MainWindow has the Replay session button in the chat panel."""
    window = make_window(qtbot)
    assert hasattr(window, "replay_button")
    assert window.replay_button.text() == "Replay session"
    window.close()