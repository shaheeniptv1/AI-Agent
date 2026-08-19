"""Tests for the scripting console REPL."""

from pathlib import Path

import pytest

qtbot = pytest.importorskip("pytestqt")

from src.app import MainWindow, ScriptingConsoleDialog  # noqa: E402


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


def _process_events(qtbot):
    """Process Qt events to ensure GUI updates are processed."""
    qtbot.wait(50)


def test_scripting_console_dialog_creates(qtbot, state_file):
    """ScriptingConsoleDialog initializes with expected locals."""
    window = make_window(qtbot)
    dlg = ScriptingConsoleDialog(window)
    assert dlg.windowTitle() == "Scripting console"
    assert "app" in dlg.locals_dict
    assert "workspace" in dlg.locals_dict
    assert "history" in dlg.locals_dict
    assert "print" in dlg.locals_dict
    dlg.close()
    window.close()


def test_scripting_console_eval_expression(qtbot, state_file):
    """Scripting console can evaluate simple expressions."""
    window = make_window(qtbot)
    dlg = ScriptingConsoleDialog(window)
    dlg._execute("2 + 2")
    qtbot.wait(50)
    output = dlg.get_output()
    assert ">>> 2 + 2" in output
    assert "4" in output
    dlg.close()
    window.close()


def test_scripting_console_exec_statement(qtbot, state_file):
    """Scripting console can execute statements."""
    window = make_window(qtbot)
    dlg = ScriptingConsoleDialog(window)
    dlg._execute("x = 42")
    qtbot.wait(50)
    output = dlg.get_output()
    assert ">>> x = 42" in output
    # Check variable persists
    dlg._execute("x")
    qtbot.wait(50)
    output = dlg.get_output()
    assert "42" in output
    dlg.close()
    window.close()


def test_scripting_console_history_navigation(qtbot, state_file):
    """Scripting console history works with up/down keys."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    window = make_window(qtbot)
    dlg = ScriptingConsoleDialog(window)
    dlg.show()

    # Execute a few commands
    dlg._execute("a = 1")
    qtbot.wait(50)
    dlg._execute("b = 2")
    qtbot.wait(50)

    # Press Up to get last command
    from PySide6.QtTest import QTest
    QTest.keyClick(dlg.input, Qt.Key.Key_Up)
    qtbot.wait(50)
    assert dlg.input.text() == "b = 2"

    # Press Up again
    QTest.keyClick(dlg.input, Qt.Key.Key_Up)
    qtbot.wait(50)
    assert dlg.input.text() == "a = 1"

    # Press Down
    QTest.keyClick(dlg.input, Qt.Key.Key_Down)
    qtbot.wait(50)
    assert dlg.input.text() == "b = 2"

    dlg.close()
    window.close()


def test_scripting_console_error_handling(qtbot, state_file):
    """Scripting console handles errors gracefully."""
    window = make_window(qtbot)
    dlg = ScriptingConsoleDialog(window)
    dlg._execute("raise ValueError('test error')")
    qtbot.wait(50)
    output = dlg.get_output()
    assert "Error: test error" in output
    dlg.close()
    window.close()


def test_scripting_console_in_command_palette(qtbot, state_file):
    """Scripting console is accessible via command palette."""
    window = make_window(qtbot)
    assert hasattr(window, "_open_scripting_console")
    window.close()