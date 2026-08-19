"""UI tests for keyboard shortcuts and the command palette."""

from pathlib import Path

import pytest

qtbot = pytest.importorskip("pytestqt")

from conftest import make_window


def test_shortcut_map_registered(qtbot, state_file):
    from PySide6.QtGui import QShortcut

    window = make_window(qtbot)
    sequences = {s.key().toString() for s in window.findChildren(QShortcut)}
    for expected in ("Ctrl+K", "Ctrl+L", "Ctrl+O", "Ctrl+F", "F1", "Ctrl+Return"):
        assert expected in sequences, f"missing shortcut {expected}"
    window.close()


def test_command_palette_filters_commands(qtbot, state_file):
    from src.app import CommandPaletteDialog

    dialog = CommandPaletteDialog(
        None,
        [
            ("Clear conversation", lambda: None),
            ("Reindex workspace", lambda: None),
            ("Toggle theme", lambda: None),
        ],
    )
    qtbot.addWidget(dialog)
    assert dialog.list_widget.count() == 3
    dialog.search.setText("reindex")
    assert dialog.list_widget.count() == 1
    assert dialog.list_widget.item(0).text() == "Reindex workspace"
    # No match shows an unselectable placeholder.
    dialog.search.setText("zzz")
    assert dialog.list_widget.count() == 1
    assert "No matching" in dialog.list_widget.item(0).text()
    dialog.close()


def test_command_palette_selects_and_accepts(qtbot, state_file):
    from src.app import CommandPaletteDialog

    dialog = CommandPaletteDialog(
        None,
        [("Toggle theme", lambda: None), ("Clear conversation", lambda: None)],
    )
    qtbot.addWidget(dialog)
    dialog.search.setText("Toggle")
    dialog._run_selected()
    assert dialog.selected_title == "Toggle theme"
    dialog.close()


def test_open_command_palette_runs_selected_command(qtbot, state_file):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QDialog

    from src.app import CommandPaletteDialog

    window = make_window(qtbot)
    before = window._theme

    def pick_command() -> None:
        for child in window.findChildren(QDialog):
            if isinstance(child, CommandPaletteDialog):
                child.search.setText("Toggle theme")
                child._run_selected()
                return

    QTimer.singleShot(0, pick_command)
    window.open_command_palette()
    assert window._theme != before
    window.close()


def test_toggle_theme_flips_both_ways(qtbot, state_file):
    window = make_window(qtbot)
    window._toggle_theme()
    assert window._theme == "light"
    window._toggle_theme()
    assert window._theme == "dark"
    window.close()


def test_clear_shortcut_action_clears_conversation(qtbot, state_file):
    window = make_window(qtbot)
    window._append_message("You", "hello")
    assert "hello" in window.transcript.toPlainText()
    window.clear_conversation()
    assert window.transcript.toPlainText() == ""
    assert window.history == []
    window.close()
