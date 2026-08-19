"""Shared test fixtures for the AI-Agent test suite."""

from pathlib import Path

import pytest


@pytest.fixture
def state_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect app state into a temp directory.

    Patches STATE_FILE, MODELS_DIR, and MODELS_CACHE_FILE so every UI test
    runs in an isolated config directory without touching the real one.
    """
    import src.app as app_module

    path = tmp_path / "app_state.json"
    monkeypatch.setattr(app_module, "STATE_FILE", path)
    monkeypatch.setattr(app_module, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(app_module, "MODELS_CACHE_FILE", tmp_path / "models_cache.json")
    return path


def make_window(qtbot):
    """Create a MainWindow instance for testing.

    This is a plain helper, not a pytest fixture, because several tests
    must write to ``state_file`` *before* the window is created (to
    simulate a saved state on disk).  A fixture would run before the test
    body, creating the window too early.
    """
    from src.app import MainWindow

    window = MainWindow()
    qtbot.addWidget(window)
    return window


@pytest.fixture
def quiet_dialogs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Silence QMessageBox popups so tests run without blocking dialogs."""
    monkeypatch.setattr("src.app.QMessageBox.information", lambda *a, **k: None)
    monkeypatch.setattr("src.app.QMessageBox.warning", lambda *a, **k: None)
    monkeypatch.setattr("src.app.QMessageBox.critical", lambda *a, **k: None)
