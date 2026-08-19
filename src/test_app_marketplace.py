"""UI smoke tests for the MCP marketplace dialog."""

import pytest

qtbot = pytest.importorskip("pytestqt")


def _make_dialog(qtbot):
    from src.app import MCPMarketplaceDialog

    dialog = MCPMarketplaceDialog()
    qtbot.addWidget(dialog)
    return dialog


def test_marketplace_lists_curated_entries(qtbot):
    dialog = _make_dialog(qtbot)
    names = [
        dialog.list_widget.item(i).text()
        for i in range(dialog.list_widget.count())
    ]
    assert len(names) >= 5
    assert any("Memory" in n for n in names)
    assert any("Time" in n for n in names)


def test_marketplace_search_filters(qtbot):
    dialog = _make_dialog(qtbot)
    dialog.search_edit.setText("time")
    names = [
        dialog.list_widget.item(i).text()
        for i in range(dialog.list_widget.count())
    ]
    assert names
    assert all("Time" in n for n in names)


def test_marketplace_select_shows_detail(qtbot):
    dialog = _make_dialog(qtbot)
    item = dialog.list_widget.item(0)
    dialog.list_widget.setCurrentItem(item)
    assert dialog.detail_label.text()
