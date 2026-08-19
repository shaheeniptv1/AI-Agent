"""UI tests for the collapsible tool-call tree view."""

from pathlib import Path

import pytest

qtbot = pytest.importorskip("pytestqt")

from conftest import make_window


def test_first_attempt_creates_tool_node(qtbot, state_file):
    window = make_window(qtbot)
    window.on_tool_attempt("read_file", '{"path": "a.py"}', "contents of a.py", True, 0)
    assert window.tool_tree.topLevelItemCount() == 1
    top = window.tool_tree.topLevelItem(0)
    assert top.text(0) == "read_file"
    children = [top.child(i).text(0) for i in range(top.childCount())]
    assert children == ["args", "✓ result"]
    assert top.isExpanded()
    window.close()


def test_retry_nests_under_same_tool_node(qtbot, state_file):
    window = make_window(qtbot)
    window.on_tool_attempt("write_file", '{"path": "b.py"}', "boom", False, 0)
    window.on_tool_attempt("write_file", '{"path": "b.py"}', "written", True, 1)
    assert window.tool_tree.topLevelItemCount() == 1
    top = window.tool_tree.topLevelItem(0)
    assert top.childCount() == 4  # args + result, then retry args + result
    assert top.child(3).text(0) == "✓ result 2"
    window.close()


def test_distinct_calls_get_distinct_nodes(qtbot, state_file):
    window = make_window(qtbot)
    window.on_tool_attempt("list_files", "{}", "a.py\nb.py", True, 0)
    window.on_tool_attempt("grep_files", '{"pattern": "x"}', "a.py:1", True, 0)
    assert window.tool_tree.topLevelItemCount() == 2
    assert window.tool_tree.topLevelItem(1).text(0) == "grep_files"
    window.close()


def test_result_color_reflects_ok(qtbot, state_file):
    window = make_window(qtbot)
    window.on_tool_attempt("run_command", "ls", "fatal: no repo", False, 0)
    result_child = window.tool_tree.topLevelItem(0).child(1)
    assert result_child.foreground(1).color().name() == "#c62828"
    window.close()


def test_preview_truncates_long_text(qtbot, state_file):
    window = make_window(qtbot)
    long_text = "x" * 500
    window.on_tool_attempt("write_file", '{"path": "c.py"}', long_text, True, 0)
    top = window.tool_tree.topLevelItem(0)
    assert top.text(1) == '{"path": "c.py"}'  # args stay short and untruncated
    result_child = top.child(1)
    assert len(result_child.text(1)) <= 140
    assert "…" in result_child.text(1)
    assert result_child.toolTip(1) == long_text
    window.close()


def test_clear_conversation_clears_tree(qtbot, state_file):
    window = make_window(qtbot)
    window.on_tool_attempt("read_file", "{}", "x", True, 0)
    assert window.tool_tree.topLevelItemCount() == 1
    window.clear_conversation()
    assert window.tool_tree.topLevelItemCount() == 0
    window.close()
