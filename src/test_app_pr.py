"""UI tests for the pull request creation dialog."""

from pathlib import Path

import pytest

qtbot = pytest.importorskip("pytestqt")

from conftest import make_window


def test_create_pr_dialog_validates_required_fields(qtbot, state_file):
    from src.app import CreatePrDialog

    dialog = CreatePrDialog()
    qtbot.addWidget(dialog)
    dialog.repo_edit.setText("octo/demo")
    dialog.head_edit.setText("feature")
    dialog.base_edit.setText("main")
    dialog.title_edit.setText("")
    dialog._create()
    assert "title" in dialog.status.text()
    assert dialog._thread is None
    dialog.close()


def test_create_pr_dialog_rejects_bad_repo(qtbot, state_file):
    from src.app import CreatePrDialog

    dialog = CreatePrDialog()
    qtbot.addWidget(dialog)
    dialog.repo_edit.setText("nodash")
    dialog.title_edit.setText("Add stuff")
    dialog.head_edit.setText("feature")
    dialog.base_edit.setText("main")
    dialog._create()
    assert "owner/repository" in dialog.status.text()
    assert dialog._thread is None
    dialog.close()


def test_create_pr_dialog_success_updates_status(qtbot, state_file, monkeypatch):
    from src.app import CreatePrDialog

    opened = []
    monkeypatch.setattr("src.app.webbrowser.open", lambda url: opened.append(url))
    dialog = CreatePrDialog()
    qtbot.addWidget(dialog)
    dialog._on_created(
        {"number": 12, "url": "https://github.com/octo/demo/pull/12", "title": "T"}
    )
    assert "PR #12" in dialog.status.text()
    assert dialog.create_button.isEnabled()
    assert opened == ["https://github.com/octo/demo/pull/12"]
    dialog.close()


def test_create_pr_dialog_failure_reenables_button(qtbot, state_file):
    from src.app import CreatePrDialog

    dialog = CreatePrDialog()
    qtbot.addWidget(dialog)
    dialog.create_button.setEnabled(False)
    dialog._on_create_failed("GITHUB_TOKEN is not set; configure it before creating pull requests")
    assert dialog.create_button.isEnabled()
    assert "GITHUB_TOKEN" in dialog.status.text()
    dialog.close()


def test_create_pr_button_opens_dialog(qtbot, state_file):
    from PySide6.QtWidgets import QPushButton

    window = make_window(qtbot)
    sd = window.settings_dialog
    tools_tab = sd.tabs.widget(5)
    pr_buttons = [
        b
        for b in tools_tab.findChildren(QPushButton)
        if b.text() == "Create pull request"
    ]
    assert len(pr_buttons) == 1
    assert "github" in pr_buttons[0].toolTip().lower()
    window.close()
