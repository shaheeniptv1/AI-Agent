"""UI tests for the model advisor dialog and task routing."""

from pathlib import Path

import pytest

qtbot = pytest.importorskip("pytestqt")

from conftest import make_window


def test_advisor_dialog_builds_and_recommends(qtbot):
    from src.app import ModelAdvisorDialog

    dialog = ModelAdvisorDialog()
    qtbot.addWidget(dialog)
    assert dialog.advice.text() == ""
    dialog.param_spin.setValue(7.0)
    dialog._recommend()
    assert "fits" in dialog.advice.text()
    dialog.close()


def test_advisor_pick_best_without_models(qtbot, state_file):
    from src.app import ModelAdvisorDialog

    dialog = ModelAdvisorDialog()
    qtbot.addWidget(dialog)
    dialog.task_edit.setPlainText("write a parser function and add tests for it")
    dialog._pick_best()
    assert "No models found" in dialog.selection.text() or not dialog.apply_button.isEnabled()
    dialog.close()


def test_advisor_pick_best_uses_available_model(qtbot, state_file, tmp_path):
    from src.app import ModelAdvisorDialog

    (tmp_path / "models").mkdir()
    model = tmp_path / "models" / "llama-7b.Q4_K_M.gguf"
    model.write_bytes(b"gguf")
    dialog = ModelAdvisorDialog()
    qtbot.addWidget(dialog)
    dialog.task_edit.setPlainText("write a parser function and add tests for it")
    dialog._pick_best()
    assert dialog.apply_button.isEnabled()
    assert "llama-7b" in dialog.selection.text()
    assert dialog._selected_path == str(model.resolve())
    dialog.close()


def test_routing_send_prompt_uses_small_model_for_simple_task(qtbot, state_file, tmp_path):
    window = make_window(qtbot)
    large = tmp_path / "large.gguf"
    small = tmp_path / "small.gguf"
    large.write_bytes(b"gguf")
    small.write_bytes(b"gguf")
    window.routing_check.setChecked(True)
    window.routing_threshold.setValue(300)
    window.small_model_combo.setCurrentText(str(small))
    assert window._route_model_path("hello there", str(large)) == str(small.resolve())
    assert window._route_model_path("word " * 400, str(large)) == str(large)
    window.routing_check.setChecked(False)
    assert window._route_model_path("hello there", str(large)) == str(large)
    window.close()


def test_route_decision_helpers():
    from src.model_advisor import classify_complexity

    assert not classify_complexity("hello there", 300)
    assert classify_complexity("word " * 300, 300)
