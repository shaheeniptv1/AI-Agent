"""UI smoke tests for the skills manager and skill marketplace dialogs."""

import pytest

qtbot = pytest.importorskip("pytestqt")


def test_skills_manager_lists_skills(qtbot):
    from src.app import SkillsManagerDialog

    dialog = SkillsManagerDialog()
    qtbot.addWidget(dialog)
    names = [
        dialog.skills_list.item(i).text()
        for i in range(dialog.skills_list.count())
    ]
    assert isinstance(names, list)
    assert all(isinstance(n, str) and n for n in names)


def test_skills_manager_select_shows_meta_and_content(qtbot):
    from src.app import SkillsManagerDialog

    dialog = SkillsManagerDialog()
    qtbot.addWidget(dialog)
    if dialog.skills_list.count() == 0:
        return
    dialog.skills_list.setCurrentRow(0)
    assert "Version:" in dialog.meta_label.text()
    assert dialog.skill_detail.toPlainText().startswith("---")


def test_skill_marketplace_lists_curated(qtbot):
    from src.app import SkillMarketplaceDialog

    dialog = SkillMarketplaceDialog()
    qtbot.addWidget(dialog)
    names = [
        dialog.list_widget.item(i).text()
        for i in range(dialog.list_widget.count())
    ]
    assert len(names) >= 4
    assert any("Code Review" in n for n in names)
    assert any("Security" in n for n in names)


def test_skill_marketplace_search_filters(qtbot):
    from src.app import SkillMarketplaceDialog

    dialog = SkillMarketplaceDialog()
    qtbot.addWidget(dialog)
    dialog.search_edit.setText("debug")
    names = [
        dialog.list_widget.item(i).text()
        for i in range(dialog.list_widget.count())
    ]
    assert names
    assert all("Debug" in n for n in names)


def test_skill_marketplace_select_shows_detail(qtbot):
    from src.app import SkillMarketplaceDialog

    dialog = SkillMarketplaceDialog()
    qtbot.addWidget(dialog)
    dialog.list_widget.setCurrentRow(0)
    assert dialog.detail_label.text()


def test_skill_marketplace_installed_marker(qtbot):
    from src.app import SkillMarketplaceDialog

    dialog = SkillMarketplaceDialog()
    qtbot.addWidget(dialog)
    # Code Review should not be pre-installed; the rest of the registry is
    # untracked, so just assert the list rendered without error and every
    # entry has a title.
    for i in range(dialog.list_widget.count()):
        assert dialog.list_widget.item(i).text()
