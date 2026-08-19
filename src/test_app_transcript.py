"""Tests for the modern styled conversation transcript."""

from pathlib import Path

import pytest

qtbot = pytest.importorskip("pytestqt")

from conftest import make_window


def test_append_message_renders_styled_bubble(qtbot, state_file):
    window = make_window(qtbot)
    window._append_message("You", "hello world")
    plain = window.transcript.toPlainText()
    assert "hello world" in plain
    assert "YOU" in plain
    # The bubble carries the dark theme's role colors.
    assert "#79b8ff" in window.transcript.toHtml()  # You label color
    assert "#142030" in window.transcript.toHtml()  # You bubble background
    window.close()


def test_append_message_escapes_html(qtbot, state_file):
    window = make_window(qtbot)
    window._append_message("Agent", "<script>alert(1)</script>")
    plain = window.transcript.toPlainText()
    assert "<script>alert(1)</script>" in plain
    assert "<script>" not in window.transcript.toHtml().lower().replace(
        "&lt;script&gt;", ""
    )
    window.close()


def test_fenced_code_block_renders_monospace(qtbot, state_file):
    window = make_window(qtbot)
    window._append_message("Agent", "```python\nprint('hi')\n```")
    plain = window.transcript.toPlainText()
    assert "print('hi')" in plain
    html_text = window.transcript.toHtml()
    assert "Consolas" in html_text  # monospace font for code
    assert "#0c111a" in html_text  # dark theme code background
    window.close()


def test_code_block_uses_light_theme_colors(qtbot, state_file):
    window = make_window(qtbot)
    window._append_message("Agent", "```\nx = 1\n```")
    window._on_theme_changed("Light")
    html_text = window.transcript.toHtml()
    assert "Consolas" in html_text
    assert "#f2f4f8" in html_text  # light theme code background
    window.close()


def test_mixed_text_and_fenced_code(qtbot, state_file):
    window = make_window(qtbot)
    window._append_message("Agent", "Here it is:\n```py\nx = 1\n```\nDone.")
    plain = window.transcript.toPlainText()
    assert "Here it is:" in plain
    assert "x = 1" in plain
    assert "Done." in plain
    # Fenced code appears inside a pre block in the document.
    assert "<pre" in window.transcript.toHtml().lower()
    window.close()


def test_unclosed_fence_renders_as_plain_text(qtbot, state_file):
    window = make_window(qtbot)
    window._append_message("Agent", "```py\nnever closed")
    plain = window.transcript.toPlainText()
    assert "never closed" in plain
    assert "<pre" not in window.transcript.toHtml().lower()
    window.close()


def test_theme_change_rebuilds_transcript_colors(qtbot, state_file):
    window = make_window(qtbot)
    window._append_message("You", "hello")
    window._append_message("Agent", "hi there")
    window._on_theme_changed("Light")
    assert window._theme == "light"
    html_text = window.transcript.toHtml()
    # Bubbles re-render with the light theme's colors and text is kept.
    assert "#e9f2fc" in html_text  # light You bubble background
    assert "hello" in window.transcript.toPlainText()
    assert "hi there" in window.transcript.toPlainText()
    window.close()


def test_streamed_agent_block_survives_theme_rebuild(qtbot, state_file):
    window = make_window(qtbot)
    window.on_token_stream("Hello")
    window.on_token_stream(", world")
    window._close_stream_block(keep_text=True)
    window._rebuild_transcript()
    assert "Hello, world" in window.transcript.toPlainText()
    window.close()


def test_cancelled_stream_is_discarded(qtbot, state_file):
    window = make_window(qtbot)
    window.on_token_stream("partial output")
    window._close_stream_block(keep_text=False)
    assert window.transcript.toPlainText().strip() == ""
    window.close()


def test_search_preserves_bubble_colors(qtbot, state_file):
    window = make_window(qtbot)
    window._append_message("You", "needle in a haystack")
    window.search_box.setText("needle")
    window.on_search_text_changed("needle")
    assert len(window._search_matches) >= 1
    # The role label keeps its accent color after highlighting.
    assert "#79b8ff" in window.transcript.toHtml()
    window.close()
