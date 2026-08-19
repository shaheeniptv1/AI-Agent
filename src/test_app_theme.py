"""UI tests for the dark/light theme toggle and its persistence."""

import json
from pathlib import Path

import pytest

qtbot = pytest.importorskip("pytestqt")

from conftest import make_window


def test_theme_default_is_dark(qtbot, state_file):
    from PySide6.QtGui import QColor

    window = make_window(qtbot)
    assert window._theme == "dark"
    assert "background: #10151d" in window.styleSheet()
    assert window._highlight_color == QColor("#3a5a2f")
    window.close()


def test_theme_toggle_applies_stylesheet(qtbot, state_file):
    from PySide6.QtGui import QColor

    window = make_window(qtbot)
    window.theme_box.setCurrentText("Light")
    assert window._theme == "light"
    assert "background: #f2f5f9" in window.styleSheet()
    assert window._highlight_color == QColor("#ffe08a")
    window.close()


def test_theme_in_state_dict(qtbot, state_file):
    window = make_window(qtbot)
    window.theme_box.setCurrentText("Light")
    assert window._state_dict()["theme"] == "light"
    window.close()


def test_theme_restored_from_state(qtbot, state_file):
    from src.app import THEME_DISPLAY_NAMES

    state_file.write_text(json.dumps({"theme": "light"}), encoding="utf-8")
    window = make_window(qtbot)
    assert window._theme == "light"
    assert window.theme_box.currentText() == THEME_DISPLAY_NAMES["light"]
    assert "background: #f2f5f9" in window.styleSheet()
    window.close()


def test_unknown_theme_falls_back_to_dark(qtbot, state_file):
    state_file.write_text(json.dumps({"theme": "neon"}), encoding="utf-8")
    window = make_window(qtbot)
    assert window._theme == "dark"
    window.close()
