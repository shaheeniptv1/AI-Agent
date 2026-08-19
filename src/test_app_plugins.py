"""UI tests for the plugin manager dialog and its MainWindow wiring."""

from pathlib import Path

import pytest

qtbot = pytest.importorskip("pytestqt")

from conftest import make_window

VALID_PLUGIN = '''\
PLUGIN_NAME = "echo"
PLUGIN_VERSION = "1.0.0"
PLUGIN_DESCRIPTION = "Echo text back."

def echo(text):
    return "You said: " + text

TOOLS = [
    {
        "name": "echo",
        "description": "Echo the given text back verbatim.",
        "parameters": {"text": {"type": "string", "description": "Text to echo."}},
        "function": echo,
    },
]
'''


def write_plugin(tmp_path: Path, filename: str, content: str) -> Path:
    path = tmp_path / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_plugins_dialog_lists_plugins_and_tools(qtbot, tmp_path):
    from src.app import PluginsDialog

    write_plugin(tmp_path, "echo_plugin.py", VALID_PLUGIN)
    dialog = PluginsDialog(plugins_dir=tmp_path)
    qtbot.addWidget(dialog)
    assert dialog.windowTitle() == "Plugin Manager"
    assert dialog.dir_label.text() == (
        f"Plugins directory: {tmp_path} (1 plugin(s))"
    )
    assert dialog.tree.topLevelItemCount() == 1
    assert "echo" in dialog.tree.topLevelItem(0).text(0)
    assert dialog.tree.topLevelItem(0).childCount() == 1
    child = dialog.tree.topLevelItem(0).child(0)
    assert child.text(0) == "echo"
    assert dialog.error_label.isHidden()
    dialog.close()


def test_plugins_dialog_shows_load_errors(qtbot, tmp_path):
    from src.app import PluginsDialog

    write_plugin(tmp_path, "broken.py", "raise RuntimeError('boom')\n")
    dialog = PluginsDialog(plugins_dir=tmp_path)
    qtbot.addWidget(dialog)
    assert dialog.tree.topLevelItemCount() == 0
    assert not dialog.error_label.isHidden()
    assert "broken.py" in dialog.error_label.text()
    dialog.close()


def test_plugins_dialog_reload_picks_up_new_files(qtbot, tmp_path):
    from src.app import PluginsDialog

    dialog = PluginsDialog(plugins_dir=tmp_path)
    qtbot.addWidget(dialog)
    assert dialog.tree.topLevelItemCount() == 0
    write_plugin(tmp_path, "echo_plugin.py", VALID_PLUGIN)
    dialog._load()
    assert dialog.tree.topLevelItemCount() == 1
    dialog.close()


def test_plugins_dialog_open_dir_creates_directory(qtbot, tmp_path, monkeypatch):
    import src.app as app_module
    from src.app import PluginsDialog

    target = tmp_path / "new_plugins"
    dialog = PluginsDialog(plugins_dir=target)
    qtbot.addWidget(dialog)
    import subprocess as real_subprocess

    app_module.subprocess = real_subprocess
    monkeypatch.setattr(app_module.subprocess, "Popen", lambda *a, **k: None)
    monkeypatch.setattr(app_module.sys, "platform", "linux")
    dialog.open_plugins_dir()
    assert target.is_dir()
    dialog.close()


def test_main_window_plugins_handlers(qtbot, state_file):
    window = make_window(qtbot)
    assert callable(window.open_plugins)
    assert hasattr(window, "open_plugins")
    window.close()


def test_settings_tools_tab_has_manage_plugins_button(qtbot, state_file):
    window = make_window(qtbot)
    tools_tab = window.settings_dialog.tabs.widget(5)
    labels = {
        b.text()
        for b in tools_tab.findChildren(__import__("PySide6").QtWidgets.QPushButton)
    }
    assert "Manage plugins" in labels
    window.close()
