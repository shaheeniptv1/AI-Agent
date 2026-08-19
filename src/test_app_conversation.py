"""Tests for shared conversation export/import (chat-session files)."""

import json

import pytest

qtbot = pytest.importorskip("pytestqt")

from conftest import make_window  # noqa: E402
from src.app import _validate_chat_history  # noqa: E402


def test_validate_accepts_chat_session_format():
    data = {
        "format": "chat-session",
        "version": 1,
        "history": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ],
    }
    assert _validate_chat_history(data) == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]


def test_validate_accepts_plain_config_export():
    data = {"history": [{"role": "user", "content": "q"}]}
    assert _validate_chat_history(data) == [{"role": "user", "content": "q"}]


def test_validate_drops_invalid_entries():
    data = {
        "history": [
            {"role": "user", "content": "ok"},
            {"role": "system", "content": "sneaky"},
            {"role": "assistant", "content": 42},
            "not a dict",
            {"role": "user"},
            None,
        ]
    }
    assert _validate_chat_history(data) == [{"role": "user", "content": "ok"}]


def test_validate_rejects_non_dict():
    assert _validate_chat_history([]) == []
    assert _validate_chat_history("history") == []
    assert _validate_chat_history({"no_history": True}) == []


def test_export_conversation_writes_chat_session_file(
    qtbot, state_file, tmp_path, monkeypatch
):
    window = make_window(qtbot)
    window.history = [
        {"role": "user", "content": "Build a calculator"},
        {"role": "assistant", "content": "Done."},
    ]
    out = tmp_path / "conversation.chat.json"
    monkeypatch.setattr(
        "src.app.QFileDialog.getSaveFileName",
        lambda *a, **k: (str(out), "Chat session (*.chat.json)"),
    )

    window._export_conversation()

    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["format"] == "chat-session"
    assert doc["version"] == 1
    assert doc["app"] == "AI-Agent"
    assert doc["exported_at"]
    assert doc["history"] == window.history
    window.close()


def test_export_conversation_empty_aborts(qtbot, state_file, quiet_dialogs, tmp_path, monkeypatch):
    window = make_window(qtbot)
    out = tmp_path / "should_not_exist.json"
    monkeypatch.setattr(
        "src.app.QFileDialog.getSaveFileName",
        lambda *a, **k: (str(out), "Chat session (*.chat.json)"),
    )

    window._export_conversation()

    assert not out.exists()
    window.close()


def test_import_conversation_replaces_current(qtbot, state_file, tmp_path, monkeypatch):
    window = make_window(qtbot)
    window.history = [{"role": "user", "content": "old message"}]
    window._append_message("You", "old message")

    session = {
        "format": "chat-session",
        "version": 1,
        "history": [
            {"role": "user", "content": "new question"},
            {"role": "assistant", "content": "new answer"},
        ],
    }
    src = tmp_path / "shared.chat.json"
    src.write_text(json.dumps(session), encoding="utf-8")
    monkeypatch.setattr(
        "src.app.QFileDialog.getOpenFileName",
        lambda *a, **k: (str(src), "Chat session (*.chat.json)"),
    )

    window._import_conversation()

    plain = window.transcript.toPlainText()
    assert "old message" not in plain
    assert "new question" in plain
    assert "new answer" in plain
    assert [(m["role"], m["content"]) for m in window.history] == [
        ("user", "new question"),
        ("assistant", "new answer"),
    ]
    window.close()


def test_import_conversation_round_trip(qtbot, state_file, tmp_path, monkeypatch):
    window = make_window(qtbot)
    window.history = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
    ]
    exported = tmp_path / "exported.chat.json"
    monkeypatch.setattr(
        "src.app.QFileDialog.getSaveFileName",
        lambda *a, **k: (str(exported), "Chat session (*.chat.json)"),
    )
    window._export_conversation()

    window._reset_conversation()
    window.history = []

    monkeypatch.setattr(
        "src.app.QFileDialog.getOpenFileName",
        lambda *a, **k: (str(exported), "Chat session (*.chat.json)"),
    )
    window._import_conversation()

    assert [(m["role"], m["content"]) for m in window.history] == [
        ("user", "q1"),
        ("assistant", "a1"),
    ]
    window.close()


def test_import_conversation_rejects_garbage(qtbot, state_file, quiet_dialogs, tmp_path, monkeypatch):
    window = make_window(qtbot)
    window.history = [{"role": "user", "content": "keep me"}]
    window._append_message("You", "keep me")

    bad = tmp_path / "bad.chat.json"
    bad.write_text(json.dumps({"format": "chat-session", "history": []}), encoding="utf-8")
    monkeypatch.setattr(
        "src.app.QFileDialog.getOpenFileName",
        lambda *a, **k: (str(bad), "Chat session (*.chat.json)"),
    )

    window._import_conversation()

    # Nothing was replaced; the current conversation is untouched.
    assert [m["content"] for m in window.history] == ["keep me"]
    assert "keep me" in window.transcript.toPlainText()
    window.close()
