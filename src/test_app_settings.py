"""UI tests for the multi-tab Settings dialog and its MainWindow wiring."""

from pathlib import Path

import pytest

qtbot = pytest.importorskip("pytestqt")

from conftest import make_window


ProviderEditDialog = pytest.importorskip("src.app").ProviderEditDialog


def test_settings_dialog_has_expected_tabs(qtbot, state_file):
    window = make_window(qtbot)
    sd = window.settings_dialog
    assert sd is not None
    tabs = [sd.tabs.tabText(i) for i in range(sd.tabs.count())]
    assert tabs == [
        "General",
        "Providers",
        "Appearance",
        "SSH",
        "GGUF Models",
        "Tools",
    ]
    window.close()


def test_main_window_binds_dialog_widgets(qtbot, state_file):
    window = make_window(qtbot)
    sd = window.settings_dialog
    assert window.context_box is sd.context_box
    assert window.gpu_layers is sd.gpu_layers
    assert window.api_key_edit is sd.api_key_edit
    assert window.base_url_edit is sd.base_url_edit
    assert window.routing_check is sd.routing_check
    assert window.small_model_combo is sd.small_model_combo
    assert window.routing_threshold is sd.routing_threshold
    assert window.max_steps is sd.max_steps
    assert window.temperature is sd.temperature
    assert window.planning_mode is sd.planning_mode
    assert window.self_correct is sd.self_correct
    assert window.chain_of_thought is sd.chain_of_thought
    assert window.task_decomposition is sd.task_decomposition
    assert window.max_retries is sd.max_retries
    assert window.theme_box is sd.theme_box
    assert window.ssh_host_edit is sd.ssh_host_edit
    assert window.ssh_port_spin is sd.ssh_port_spin
    assert window.ssh_user_edit is sd.ssh_user_edit
    assert window.ssh_key_edit is sd.ssh_key_edit
    assert window.ssh_root_edit is sd.ssh_root_edit
    window.close()


def test_open_settings_shows_dialog_and_selects_tab(qtbot, state_file):
    window = make_window(qtbot)
    window.open_settings("models")
    assert window.settings_dialog.isVisible()
    assert window.settings_dialog.tabs.currentIndex() == 4
    window.open_settings("general")
    assert window.settings_dialog.tabs.currentIndex() == 0
    window.open_settings("tools")
    assert window.settings_dialog.tabs.currentIndex() == 5
    window.settings_dialog.close()
    window.close()


def test_main_page_has_chat_selections(qtbot, state_file):
    window = make_window(qtbot)
    sd = window.settings_dialog
    # Provider, model, and workspace live on the main page now.
    assert window.provider_box is not None
    assert window.provider_box is not sd.__dict__.get("provider_box")
    assert window.model_box is not None
    assert window.model_box is not sd.__dict__.get("model_box")
    assert window.workspace_box is not None
    assert window.workspace_box is not sd.__dict__.get("workspace_box")
    window.close()


def test_tools_tab_has_action_buttons(qtbot, state_file):
    window = make_window(qtbot)
    sd = window.settings_dialog
    tools_tab = sd.tabs.widget(5)
    labels = {
        b.text()
        for b in tools_tab.findChildren(
            __import__("PySide6").QtWidgets.QPushButton
        )
    }
    expected = {
        "Benchmark model",
        "Model advisor",
        "Create pull request",
        "Configure MCP servers",
        "Manage skills",
        "Analyze project graph",
        "Reindex workspace",
    }
    assert expected.issubset(labels)
    window.close()


def test_theme_box_in_settings_controls_main_window(qtbot, state_file):
    window = make_window(qtbot)
    window.theme_box.setCurrentText("Light")
    assert window._theme == "light"
    assert "background: #f2f5f9" in window.styleSheet()
    window.close()


def test_provider_switch_changes_model_list(qtbot, state_file):
    window = make_window(qtbot)
    # Provider 0 is Local (GGUF); its model box lists local .gguf files.
    assert window.provider_box.itemText(0) == "Local (GGUF)"
    assert window.model_box.currentData().get("type") == "local"
    # Cloud provider entry is present and its model box shows the cloud model.
    cloud_idx = window.provider_box.findText("OpenAI")
    assert cloud_idx > 0
    window.provider_box.setCurrentIndex(cloud_idx)
    assert window.model_box.currentData().get("type") == "cloud"
    assert window.model_box.currentData().get("model") == "gpt-4o-mini"
    # Switching back to local restores local model entries.
    window.provider_box.setCurrentIndex(0)
    assert window.model_box.currentData().get("type") == "local"
    window.close()


def test_state_dict_reads_dialog_widgets(qtbot, state_file):
    window = make_window(qtbot)
    window.context_box.setCurrentText("4096")
    window.max_steps.setValue(5)
    window.planning_mode.setChecked(True)
    state = window._state_dict()
    assert state["context_size"] == "4096"
    assert state["max_steps"] == 5
    window.close()


def test_gguf_tab_search_ui(qtbot, state_file):
    window = make_window(qtbot)
    tab = window.settings_dialog.gguf_tab
    assert not tab.download_button.isEnabled()
    assert tab.search_button.text() == "Search Hugging Face"
    assert tab.stop_search_button.isEnabled() is False
    assert tab.query.text().strip() != ""
    window.close()


def test_gguf_tab_shutdown_stops_thread(qtbot, state_file):
    window = make_window(qtbot)
    tab = window.settings_dialog.gguf_tab
    assert tab.worker_thread.isRunning()
    tab.shutdown()
    assert not tab.worker_thread.isRunning()
    window.close()


def test_model_downloaded_signal_updates_main_window(qtbot, state_file):
    window = make_window(qtbot)
    # The download handler selects the reported path on the sidebar model combo.
    path = str(Path("C:/fake/model.gguf").resolve())
    window.settings_dialog.model_downloaded.emit(str(path))
    data = window.model_box.currentData()
    assert data.get("type") == "local"
    assert data.get("path") == path
    window.close()


def test_settings_button_is_icon_only(qtbot, state_file):
    window = make_window(qtbot)
    buttons = window.findChildren(__import__("PySide6").QtWidgets.QPushButton)
    settings_buttons = [b for b in buttons if b.objectName() == "settingsButton"]
    assert len(settings_buttons) == 1
    btn = settings_buttons[0]
    assert btn.text() == ""  # icon only, no label
    assert not btn.icon().isNull()
    assert "settings" in btn.toolTip().lower()
    window.close()


def test_model_and_workspace_on_main_page(qtbot, state_file):
    window = make_window(qtbot)
    sd = window.settings_dialog
    # The dialog no longer owns model/workspace; the main page does.
    assert not hasattr(sd, "model_box")
    assert not hasattr(sd, "workspace_box")
    assert window.model_box is not None
    assert window.workspace_box is not None
    assert window.provider_box is not None
    window.close()


def test_missing_cloud_settings(qtbot, state_file):
    window = make_window(qtbot)
    # With a local provider selected nothing cloud-specific is missing.
    assert window._missing_cloud_settings() is None
    # A hosted cloud provider only needs the API key (base URL and model are
    # pre-filled from the preset).
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    assert window._missing_cloud_settings() == "API key"
    window.api_key_edit.setText("sk-test")
    assert window._missing_cloud_settings() is None
    window.close()


def test_missing_cloud_settings_skips_key_for_local_endpoint(qtbot, state_file):
    """localhost endpoints (Ollama, LM Studio, vLLM) need no API key."""
    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(window.provider_box.findText("Ollama"))
    assert window._missing_cloud_settings() is None
    window.close()


def test_missing_cloud_settings_custom_provider_uses_own_base_url(qtbot, state_file):
    """A custom provider selected on the main page validates its own data, not
    the (possibly stale/empty) Settings fields."""
    window = make_window(qtbot)
    sd = window.settings_dialog
    sd.base_url_edit.setText("")
    sd.add_cloud_provider("Internal", "https://internal.example.com/v1", model="internal-default")
    idx = window.provider_box.findText("Internal")
    window.provider_box.setCurrentIndex(idx)
    assert window._missing_cloud_settings() == "API key"
    window.api_key_edit.setText("sk-x")
    assert window._missing_cloud_settings() is None
    window.close()


def test_main_page_provider_not_yanked_by_settings_repopulation(qtbot, state_file):
    """A saved cloud provider must not drag the main-page selection back after
    the user has switched to another provider (Settings changes repopulate the
    main-page provider box on every edit)."""
    window = make_window(qtbot)
    # Simulate the startup-restored provider ("Groq" was saved last time).
    window._restore_model_type = "cloud"
    window._restore_cloud_provider = "Groq"
    window._restore_cloud_model = "llama-3.3-70b-versatile"
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    assert window.provider_box.currentText() == "OpenAI"
    # Repopulate exactly like a Settings provider edit does.
    window._populate_provider_box()
    assert window.provider_box.currentText() == "OpenAI"  # not yanked to Groq
    window.close()


def test_main_page_provider_syncs_settings_fields(qtbot, state_file):
    """Selecting a cloud provider on the main page mirrors it onto the Settings
    combo so the visible API-key / base-URL fields belong to the provider that
    will actually be sent."""
    window = make_window(qtbot)
    sd = window.settings_dialog
    window.provider_box.setCurrentIndex(window.provider_box.findText("Groq"))
    assert sd.cloud_provider_combo.currentText() == "Groq"
    assert window.base_url_edit.text() == "https://api.groq.com/openai/v1"
    # Local has no Settings counterpart: selecting it leaves Settings alone.
    window.provider_box.setCurrentIndex(window.provider_box.findText("Local (GGUF)"))
    assert sd.cloud_provider_combo.currentText() == "Groq"
    window.close()


def test_send_prompt_cloud_skips_model_file(qtbot, state_file, tmp_path):
    window = make_window(qtbot)
    cloud_idx = window.provider_box.findText("OpenAI")
    window.provider_box.setCurrentIndex(cloud_idx)  # OpenAI cloud provider
    window.api_key_edit.setText("sk-test")
    window.workspace_box.setCurrentText(str(tmp_path))
    window.prompt.setPlainText("hello")
    sent: list[dict] = []
    window.task_requested.disconnect()
    window.task_requested.connect(lambda req: sent.append(req))
    window.send_prompt()
    assert len(sent) == 1
    request = sent[0]
    assert request["provider"] == "OpenAI API"
    assert request["api_key"] == "sk-test"
    assert request["base_url"] == "https://api.openai.com/v1"
    assert request["cloud_model"] == "gpt-4o-mini"
    assert request["model_path"] == ""
    window._set_busy(False)
    window.close()


def test_send_prompt_cloud_requires_settings(qtbot, state_file, tmp_path, monkeypatch):
    window = make_window(qtbot)
    cloud_idx = window.provider_box.findText("OpenAI")
    window.provider_box.setCurrentIndex(cloud_idx)  # OpenAI cloud provider
    window.workspace_box.setCurrentText(str(tmp_path))
    window.prompt.setPlainText("hello")
    sent: list[dict] = []
    window.task_requested.disconnect()
    window.task_requested.connect(lambda req: sent.append(req))
    monkeypatch.setattr(
        "PySide6.QtWidgets.QMessageBox.warning", lambda *a, **k: None
    )
    window.send_prompt()
    assert sent == []  # nothing emitted; warning shown instead
    window.close()


def test_build_request_includes_settings_fields(qtbot, state_file):
    window = make_window(qtbot)
    window.api_key_edit.setText("sk-test")
    window.base_url_edit.setText("https://api.openai.com/v1")
    request = window._build_request("hi", "C:/ws", "")
    assert request["api_key"] == "sk-test"
    assert request["base_url"] == "https://api.openai.com/v1"
    assert "provider" not in request  # added by send_prompt for cloud
    window.close()


def test_state_dict_excludes_api_key(qtbot, state_file):
    window = make_window(qtbot)
    window.api_key_edit.setText("sk-secret")
    state = window._state_dict()
    assert "api_key" not in state
    assert state["model_type"] == "local"
    window.close()


def test_credentials_normalize_bearer_prefix(qtbot, state_file):
    import json

    window = make_window(qtbot)
    # A key pasted with the scheme prefix is saved without it, so the
    # Authorization header never becomes "Bearer Bearer sk-...".
    window.api_key_edit.setText("Bearer sk-secret")
    window._save_credentials()
    creds = json.loads(window._credentials_path().read_text(encoding="utf-8"))
    assert creds["api_key"] == "sk-secret"
    # Loading a legacy prefixed key also normalizes it.
    window._credentials_path().write_text(
        json.dumps({"api_key": "Bearer sk-old"}), encoding="utf-8"
    )
    window._load_credentials()
    assert window.api_key_edit.text() == "sk-old"
    window.close()


def test_provider_keys_are_stored_per_provider(qtbot, state_file):
    """Editing the key field applies to the selected provider only, and the
    field shows each provider's own key when switching."""
    import json

    window = make_window(qtbot)
    sd = window.settings_dialog
    # OpenAI selected in Settings by default: typed key lands on OpenAI.
    sd.api_key_edit.setText("sk-openai")
    assert window._provider_keys["OpenAI"] == "sk-openai"
    # Switch to Groq: its field is empty (no key stored for it).
    sd.cloud_provider_combo.setCurrentIndex(sd.cloud_provider_combo.findText("Groq"))
    assert sd.api_key_edit.text() == ""
    # A key typed now belongs to Groq, not OpenAI.
    sd.api_key_edit.setText("sk-groq")
    assert window._provider_keys["Groq"] == "sk-groq"
    assert window._provider_keys["OpenAI"] == "sk-openai"
    # Back to OpenAI: its own key shows again.
    sd.cloud_provider_combo.setCurrentIndex(sd.cloud_provider_combo.findText("OpenAI"))
    assert sd.api_key_edit.text() == "sk-openai"
    # Both keys persist in the credentials file under "providers".
    window._save_credentials()
    creds = json.loads(window._credentials_path().read_text(encoding="utf-8"))
    assert creds["providers"] == {"OpenAI": "sk-openai", "Groq": "sk-groq"}
    assert "sk-openai" not in json.dumps(window._state_dict())  # never in state
    window.close()


def test_provider_key_falls_back_to_legacy(qtbot, state_file):
    """Providers without their own key fall back to the legacy single key."""
    import json

    window = make_window(qtbot)
    window._legacy_key = "sk-legacy"
    assert window._provider_key("OpenRouter") == "sk-legacy"
    # A per-provider key wins over the legacy fallback.
    window._provider_keys["OpenRouter"] = "sk-own"
    assert window._provider_key("OpenRouter") == "sk-own"
    # A legacy prefixed key is normalized on load.
    window._credentials_path().write_text(
        json.dumps({"api_key": "Bearer sk-old", "providers": {}}), encoding="utf-8"
    )
    window._load_credentials()
    assert window._provider_key("OpenRouter") == "sk-old"
    window.close()


def test_cloud_fetch_uses_provider_key(qtbot, state_file, monkeypatch):
    """The model-list fetch authenticates with the selected provider's key."""
    import src.app as app_module

    def fast_fetch(base_url, api_key="", timeout=8.0):
        return ["m1"]

    monkeypatch.setattr(app_module, "fetch_models", fast_fetch)
    window = make_window(qtbot)
    window._provider_keys["OpenAI"] = "sk-openai"
    window.show()  # visible: selecting a cloud provider starts the fetch
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    assert window._models_workers  # a fetch was started
    assert window._models_workers[0]._api_key == "sk-openai"
    window.close()


def test_send_prompt_uses_provider_key(qtbot, state_file, tmp_path):
    """The cloud request carries the selected provider's stored key."""
    window = make_window(qtbot)
    window._provider_keys["OpenAI"] = "sk-stored"
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    window.workspace_box.setCurrentText(str(tmp_path))
    window.prompt.setPlainText("hello")
    sent: list[dict] = []
    window.task_requested.disconnect()
    window.task_requested.connect(lambda req: sent.append(req))
    window.send_prompt()
    assert sent and sent[0]["api_key"] == "sk-stored"
    window._set_busy(False)
    window.close()


def test_streaming_shows_generating_progress(qtbot, state_file):
    window = make_window(qtbot)
    for i in range(5):
        window.on_token_stream(f"t{i}")
    assert "Generating" in window.progress.text()
    assert "5 tokens" in window.progress.text()
    window.close()


def test_streaming_shows_speed_in_status_bar(qtbot, state_file):
    """While tokens stream, the status bar shows tokens/sec and elapsed time."""
    window = make_window(qtbot)
    for i in range(5):
        window.on_token_stream(f"t{i}")
    status = window.statusBar().currentMessage()
    assert "Generating…" in status
    assert "tokens in" in status
    assert "tok/s" in status
    window.close()


def test_completed_shows_generation_stats(qtbot, state_file):
    """The completion message includes the final token count and speed."""
    window = make_window(qtbot)
    for i in range(8):
        window.on_token_stream(f"t{i}")
    window.on_completed("hello")
    status = window.statusBar().currentMessage()
    assert status.startswith("Task completed.")
    assert "8 tokens in" in status
    assert "tok/s" in status
    assert window.progress.text() == "Task completed."
    window.close()


def test_completed_without_stream_has_no_stats(qtbot, state_file):
    """Non-streamed completions keep the plain 'Task completed.' message."""
    window = make_window(qtbot)
    window.on_completed("hello")
    assert window.statusBar().currentMessage() == "Task completed."
    window.close()


def test_state_save_keeps_api_key_out_of_app_state(qtbot, state_file, tmp_path):
    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(1)
    window.api_key_edit.setText("sk-secret")
    window._save_state()
    state_data = __import__("json").loads(Path(state_file).read_text(encoding="utf-8"))
    assert "api_key" not in state_data
    creds = __import__("json").loads(
        window._credentials_path().read_text(encoding="utf-8")
    )
    assert creds["api_key"] == "sk-secret"
    window.close()


def test_credentials_load_from_separate_file(qtbot, state_file):
    creds_path = Path(state_file).with_name("cloud_credentials.json")
    creds_path.write_text(
        __import__("json").dumps({"api_key": "sk-stored"}), encoding="utf-8"
    )
    window = make_window(qtbot)
    assert window.api_key_edit.text() == "sk-stored"
    window.close()


def test_legacy_api_key_migrates_and_remains_out_of_state(qtbot, state_file):
    state = {
        "model_path": "",
        "workspace": "",
        "context_size": "4096",
        "gpu_layers": 0,
        "max_steps": 3,
        "temperature": 0.2,
        "theme": "dark",
        "api_key": "sk-legacy",
    }
    Path(state_file).write_text(
        __import__("json").dumps(state), encoding="utf-8"
    )
    window = make_window(qtbot)
    assert window.api_key_edit.text() == "sk-legacy"
    assert window._credentials_path().exists()
    window._save_state()
    state_data = __import__("json").loads(Path(state_file).read_text(encoding="utf-8"))
    assert "api_key" not in state_data
    window.close()


def test_cloud_tab_has_provider_presets(qtbot, state_file):
    window = make_window(qtbot)
    combo = window.settings_dialog.cloud_provider_combo
    assert combo.count() >= 8
    assert combo.itemText(0) == "OpenAI"
    combo.setCurrentIndex(combo.findText("Groq"))
    assert window.base_url_edit.text() == "https://api.groq.com/openai/v1"
    window.close()


def test_providers_tab_shows_provider_list(qtbot, state_file):
    window = make_window(qtbot)
    sd = window.settings_dialog
    # The tab presents a visible list of providers mirroring the backing combo.
    assert sd.provider_list.count() == sd.cloud_provider_combo.count()
    assert sd.provider_list.item(0).text().startswith("OpenAI")
    combo = sd.cloud_provider_combo
    groq_row = combo.findText("Groq")
    assert groq_row >= 0
    # Selecting a row in the list drives the same details as the combo.
    sd.provider_list.setCurrentRow(groq_row)
    assert combo.currentIndex() == groq_row
    assert window.base_url_edit.text() == "https://api.groq.com/openai/v1"
    window.close()


def test_providers_tab_edit_user_provider(qtbot, state_file, monkeypatch):
    window = make_window(qtbot)
    sd = window.settings_dialog
    sd.add_cloud_provider("Internal", "https://internal.example.com/v1", "code")
    combo = sd.cloud_provider_combo
    internal_row = combo.findText("Internal")
    assert internal_row >= 0

    class _StubDialog:
        def __init__(self, *args, **kwargs):
            self._kwargs = kwargs

        def exec(self):
            return 1  # QDialog.DialogCode.Accepted

        def result_data(self):
            return {
                "name": "Internal2",
                "api_key": "sk-new",
                "base_url": "https://new.example/v1",
                "model": "model-v2",
            }

    monkeypatch.setattr("src.app.ProviderEditDialog", _StubDialog)
    monkeypatch.setattr("src.app.QMessageBox.information", lambda *a, **k: None)
    monkeypatch.setattr("src.app.QMessageBox.warning", lambda *a, **k: None)
    # Built-in providers cannot be edited: request refused, no crash.
    combo.setCurrentIndex(combo.findText("OpenAI"))
    sd.provider_list.setCurrentRow(combo.findText("OpenAI"))
    sd._edit_cloud_provider()
    assert combo.findText("Internal") >= 0
    # Editing a user provider replaces its entry.
    combo.setCurrentIndex(internal_row)
    sd.provider_list.setCurrentRow(internal_row)
    sd._edit_cloud_provider()
    names = [p["name"] for p in sd.user_cloud_providers()]
    assert "Internal" not in names
    assert "Internal2" in names
    assert sd.base_url_edit.text() == "https://new.example/v1"
    assert window.api_key_edit.text() == "sk-new"
    window.close()


def test_provider_dialog_detects_models(qtbot, state_file, monkeypatch):
    """The Detect button fetches the endpoint's model list on a worker thread
    and prefills the combo, saving the list for instant selection later."""
    from src.app import ProviderEditDialog

    monkeypatch.setattr(
        "src.app.fetch_models",
        lambda base_url, api_key="", timeout=8.0: ["b-model", "a-model"],
    )
    dialog = ProviderEditDialog(base_url="https://internal.example.com/v1")
    qtbot.addWidget(dialog)
    dialog._detect_models()
    qtbot.waitUntil(lambda: dialog.detect_button.isEnabled(), timeout=30000)
    assert dialog.detect_spinner.isHidden()
    assert dialog.model_box.count() == 2
    assert dialog._detected_models == ["a-model", "b-model"]
    # The first detected model becomes the default selection.
    assert dialog.model_box.currentText() == "a-model"
    data = dialog.result_data()
    assert data["base_url"] == "https://internal.example.com/v1"
    assert data["models"] == ["a-model", "b-model"]
    dialog.close()


def test_provider_dialog_detect_error_shows_status(qtbot, state_file, monkeypatch):
    """A failed detection explains the problem and saves no model list."""
    from src.app import ProviderEditDialog

    def bad_fetch(base_url, api_key="", timeout=8.0):
        raise RuntimeError("Cloud error 401: invalid key")

    monkeypatch.setattr("src.app.fetch_models", bad_fetch)
    dialog = ProviderEditDialog(base_url="https://internal.example.com/v1")
    qtbot.addWidget(dialog)
    dialog._detect_models()
    qtbot.waitUntil(lambda: dialog.detect_button.isEnabled(), timeout=30000)
    assert dialog.model_box.count() == 0
    assert "401" in dialog.model_status.text()
    assert dialog.result_data()["models"] == []
    dialog.close()


def test_add_provider_caches_detected_models(qtbot, state_file, tmp_path):
    """A provider saved with a detected model list is cached immediately, so
    selecting it on the main page fills the box without another network hit."""
    import json

    import src.app as app_module

    window = make_window(qtbot)
    sd = window.settings_dialog
    sd.add_cloud_provider(
        "Internal", "https://internal.example.com/v1", "code", ["m2", "m1"]
    )
    base_url = "https://internal.example.com/v1"
    assert window._models_cache[base_url]["models"] == ["m1", "m2"]
    # The cache file was persisted too.
    cache = json.loads(app_module.MODELS_CACHE_FILE.read_text(encoding="utf-8"))
    assert base_url in cache["providers"]
    # Selecting the provider on the main page serves the cache without a worker.
    window.provider_box.setCurrentIndex(window.provider_box.findText("Internal"))
    assert len(window._models_workers) == 0
    window._start_cloud_models_fetch(window.provider_box.currentData())
    assert len(window._models_workers) == 0  # cache hit, no network fetch
    assert window.model_box.findText("m1") >= 0
    assert window.model_box.findText("m2") >= 0
    window.close()


def test_detected_models_round_trip_through_state(qtbot, state_file):
    """The detected list survives an app restart via the provider profile, and
    reseeds the main-window cache even if the cache file was cleared."""
    import src.app as app_module

    window = make_window(qtbot)
    window.settings_dialog.add_cloud_provider(
        "Internal", "https://internal.example.com/v1", "code", ["m1", "m2"]
    )
    state = window._state_dict()
    entry = next(
        p for p in state["cloud_providers"] if p["name"] == "Internal"
    )
    assert entry["models"] == ["m1", "m2"]
    window._save_state()
    window.close()

    # Fresh launch with the cache file wiped: the profile alone reseeds it.
    app_module.MODELS_CACHE_FILE.unlink()
    window2 = make_window(qtbot)
    entry2 = next(
        p
        for p in window2.settings_dialog.user_cloud_providers()
        if p["name"] == "Internal"
    )
    assert entry2["models"] == ["m1", "m2"]
    base_url = "https://internal.example.com/v1"
    assert window2._models_cache.get(base_url, {}).get("models") == ["m1", "m2"]
    window2.close()


def test_providers_tab_detect_caches_models(qtbot, state_file, monkeypatch):
    """The Providers-tab Detect button fetches the selected provider's model
    list (built-in presets included) and caches it for the main page."""
    from src.cloud_model import NVIDIA_BASE_URL

    window = make_window(qtbot)
    sd = window.settings_dialog
    monkeypatch.setattr(
        "src.app.fetch_models",
        lambda base_url, api_key="", timeout=8.0: ["b-model", "a-model"],
    )
    row = sd.cloud_provider_combo.findText("OpenAI")
    sd.provider_list.setCurrentRow(row)
    sd._detect_provider_models()
    qtbot.waitUntil(
        lambda: sd.detect_provider_button.isEnabled(), timeout=30000
    )
    assert "2 model(s)" in sd.detect_provider_status.text()
    assert window._models_cache["https://api.openai.com/v1"]["models"] == [
        "a-model",
        "b-model",
    ]
    assert NVIDIA_BASE_URL not in window._models_cache
    window.close()


def test_providers_tab_detect_nvidia_fallback(qtbot, state_file, monkeypatch):
    """When Nvidia's endpoint is unreachable the Providers-tab Detect falls
    back to the bundled catalog and caches it as a usable model list."""
    from src.cloud_model import NVIDIA_BASE_URL, nvidia_model_catalog

    def timeout_fetch(base_url, api_key="", timeout=8.0):
        raise TimeoutError("Connection timed out (retried once)")

    monkeypatch.setattr("src.app.fetch_models", timeout_fetch)
    window = make_window(qtbot)
    sd = window.settings_dialog
    row = sd.cloud_provider_combo.findText("Nvidia")
    assert row >= 0
    sd.provider_list.setCurrentRow(row)
    sd._detect_provider_models()
    qtbot.waitUntil(
        lambda: sd.detect_provider_button.isEnabled(), timeout=30000
    )
    assert "built-in Nvidia model catalog" in sd.detect_provider_status.text()
    assert window._models_cache[NVIDIA_BASE_URL]["models"] == sorted(
        nvidia_model_catalog()
    )
    window.close()


def test_main_cloud_fetch_nvidia_fallback(qtbot, state_file):
    """A main-page fetch for Nvidia that errors with a connect/timeout failure
    fills the model box from the bundled catalog instead of a dead end."""
    from src.cloud_model import NVIDIA_BASE_URL, nvidia_model_catalog

    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(window.provider_box.findText("Nvidia"))
    token = window._models_fetch_token
    window._on_cloud_models_fetched(
        token, "Nvidia", "Connection timed out (retried once)", []
    )
    assert window.model_box.findText("meta/llama-3.1-8b-instruct") >= 0
    assert window.model_box.findText("deepseek-ai/deepseek-r1") >= 0
    assert window._models_cache[NVIDIA_BASE_URL]["models"] == sorted(
        nvidia_model_catalog()
    )
    assert not window.model_fetch_error.isHidden()
    assert "built-in" in window.model_fetch_error.text()
    window.close()


def test_providers_tab_remove_updates_list(qtbot, state_file):
    window = make_window(qtbot)
    sd = window.settings_dialog
    before = sd.provider_list.count()
    sd.add_cloud_provider("Temp", "http://temp.example:1/v1")
    assert sd.provider_list.count() == before + 1
    sd.remove_cloud_provider()
    assert sd.provider_list.count() == before
    window.close()


def test_add_custom_provider(qtbot, state_file):
    window = make_window(qtbot)
    sd = window.settings_dialog
    before = sd.cloud_provider_combo.count()
    assert sd.add_cloud_provider("Internal", "https://internal.example.com/v1", "code")
    assert sd.cloud_provider_combo.count() == before + 1
    assert sd.cloud_provider_combo.currentText() == "Internal"
    assert sd.base_url_edit.text() == "https://internal.example.com/v1"
    # The main page provider box picks up the new provider and its model.
    main_idx = window.provider_box.findText("Internal")
    assert main_idx > 0
    window.provider_box.setCurrentIndex(main_idx)
    assert window.model_box.currentData().get("model") == "code"
    assert sd.add_cloud_provider("Internal", "https://x") is False  # duplicate
    assert sd.add_cloud_provider("OpenAI", "https://x") is False  # built-in name
    assert sd.add_cloud_provider("", "https://x") is False  # blank name
    window.close()


def test_remove_custom_provider(qtbot, state_file):
    window = make_window(qtbot)
    sd = window.settings_dialog
    sd.add_cloud_provider("Temp", "http://temp.example:1/v1")
    assert sd.cloud_provider_combo.currentText() == "Temp"
    assert sd.remove_cloud_provider() is True
    assert sd.cloud_provider_combo.currentText() == "OpenAI"
    assert sd.remove_cloud_provider() is False  # built-ins are not removable
    window.close()


def test_main_provider_box_mirrors_settings(qtbot, state_file):
    window = make_window(qtbot)
    main_combo = window.provider_box
    sd = window.settings_dialog
    # Local (GGUF) plus every Settings cloud provider.
    assert main_combo.count() == sd.cloud_provider_combo.count() + 1
    assert main_combo.itemText(0) == "Local (GGUF)"
    # Adding a provider in Settings is reflected on the main page.
    assert sd.add_cloud_provider(
        "Custom GPU",
        "https://custom.example/v1",
        "meta/llama-3.1-8b-instruct",
    )
    assert main_combo.count() == sd.cloud_provider_combo.count() + 1
    assert main_combo.findText("Custom GPU") > 0
    # Selecting the new provider on the main page shows its model.
    main_combo.setCurrentIndex(main_combo.findText("Custom GPU"))
    assert window.model_box.currentData().get("model") == "meta/llama-3.1-8b-instruct"
    # Nvidia is a built-in preset.
    assert main_combo.findText("Nvidia") > 0
    main_combo.setCurrentIndex(main_combo.findText("Groq"))
    assert window.model_box.currentData().get("model") == "llama-3.3-70b-versatile"
    window.close()


def test_cloud_model_box_shows_configured_model(qtbot, state_file):
    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    assert window.model_box.currentData().get("type") == "cloud"
    assert window.model_box.currentData().get("base_url") == "https://api.openai.com/v1"
    window.provider_box.setCurrentIndex(0)
    assert window.model_box.currentData().get("type") == "local"
    window.close()


def test_cloud_models_fetch_populates_model_box(qtbot, state_file):
    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    token = window._models_fetch_token
    # Simulate the background fetch completing for the selected provider.
    window._on_cloud_models_fetched(token, "OpenAI", "", ["gpt-5", "o3"])
    assert window.model_box.findText("gpt-5") >= 0
    assert window.model_box.findText("o3") >= 0
    # The provider default is kept and entries carry their provider context.
    assert window.model_box.findText("gpt-4o-mini") >= 0
    data = window.model_box.itemData(window.model_box.findText("o3"))
    assert data.get("type") == "cloud"
    assert data.get("base_url") == "https://api.openai.com/v1"
    assert data.get("model") == "o3"
    window.close()


def test_cloud_models_fetch_stale_result_ignored(qtbot, state_file):
    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    token = window._models_fetch_token
    # A newer fetch superseded this one: stale results must be dropped.
    window._models_fetch_token += 1
    window._on_cloud_models_fetched(token, "OpenAI", "", ["stale-model"])
    assert window.model_box.findText("stale-model") < 0
    window.close()


def test_cloud_models_fetch_shows_spinner(qtbot, state_file, monkeypatch):
    """The model box shows a visible spinner while the fetch is in flight."""
    import time

    window = make_window(qtbot)

    def slow_fetch(base_url, api_key="", timeout=8.0):
        time.sleep(0.3)
        return ["m1"]

    monkeypatch.setattr("src.app.fetch_models", slow_fetch)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    window.show()  # showEvent starts the fetch and the spinner
    assert window.model_spinner.isVisible()
    assert window.model_spinner._timer.isActive()
    qtbot.waitUntil(lambda: len(window._models_workers) == 0, timeout=5000)
    assert not window.model_spinner.isVisible()
    assert not window.model_spinner._timer.isActive()
    window.close()


def test_cloud_models_fetch_spinner_stops_on_result(qtbot, state_file):
    """A completed (or failed) fetch turns the spinner off."""
    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    window.model_spinner.start()
    assert not window.model_spinner.isHidden()
    token = window._models_fetch_token
    # Success path.
    window._on_cloud_models_fetched(token, "OpenAI", "", ["gpt-5"])
    assert window.model_spinner.isHidden()
    assert not window.model_spinner._timer.isActive()
    # Failure path also stops it.
    window.model_spinner.start()
    window._on_cloud_models_fetched(token, "OpenAI", "401 Unauthorized", [])
    assert window.model_spinner.isHidden()
    window.close()


def test_cloud_models_cache_avoids_refetch(qtbot, state_file, monkeypatch):
    """A cached model list is reused instead of hitting the network again."""
    calls = []

    def counting_fetch(base_url, api_key="", timeout=8.0):
        calls.append(base_url)
        return ["cached-model"]

    monkeypatch.setattr("src.app.fetch_models", counting_fetch)
    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    window.show()  # first fetch populates + stores the cache
    qtbot.waitUntil(lambda: len(window._models_workers) == 0, timeout=5000)
    assert calls == ["https://api.openai.com/v1"]
    assert window.model_box.findText("cached-model") >= 0
    # Selecting the same provider again must not start a new fetch.
    window.provider_box.setCurrentIndex(window.provider_box.findText("Groq"))
    qtbot.waitUntil(lambda: len(window._models_workers) == 0, timeout=5000)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    qtbot.wait(50)
    assert len(calls) == 2  # OpenAI once + Groq once, OpenAI not refetched
    assert window.model_box.findText("cached-model") >= 0
    window.close()


def test_cloud_models_cache_persists_across_restart(qtbot, state_file, monkeypatch):
    """The fetched list survives an app restart via the cache file."""
    import src.app as app_module

    calls = []

    def counting_fetch(base_url, api_key="", timeout=8.0):
        calls.append(base_url)
        return ["persisted-model"]

    monkeypatch.setattr("src.app.fetch_models", counting_fetch)
    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    window.show()
    qtbot.waitUntil(lambda: len(window._models_workers) == 0, timeout=5000)
    assert calls == ["https://api.openai.com/v1"]
    # The cache file was written; a fresh window loads it and skips the fetch.
    cache_path = app_module.MODELS_CACHE_FILE
    assert cache_path.exists()
    window.close()

    window2 = make_window(qtbot)
    window2.provider_box.setCurrentIndex(window2.provider_box.findText("OpenAI"))
    window2.show()
    qtbot.wait(50)
    assert len(calls) == 1  # no refetch: served from the persisted cache
    assert window2.model_box.findText("persisted-model") >= 0
    window2.close()


def test_cloud_models_fetch_error_not_cached(qtbot, state_file):
    """Failed fetches are not cached, so the next selection retries."""
    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    token = window._models_fetch_token
    window._on_cloud_models_fetched(token, "OpenAI", "401 Unauthorized", [])
    assert window._models_cache == {}
    window.close()


def test_cloud_model_box_is_editable_for_cloud_provider(qtbot, state_file):
    """The cloud model box is editable so a model ID can be typed when the
    endpoint's list is slow or offline; the local box stays read-only."""
    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    assert window.model_box.isEditable()
    window.provider_box.setCurrentIndex(0)  # Local (GGUF)
    assert not window.model_box.isEditable()
    window.close()


def test_typed_cloud_model_is_used_for_send(qtbot, state_file, tmp_path):
    """A model typed into the editable box (endpoint list unavailable) is the
    one validated and sent to the provider."""
    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    token = window._models_fetch_token
    # The endpoint fetch fails, leaving only the default model entry.
    window._on_cloud_models_fetched(token, "OpenAI", "ConnectTimeout", [])
    window.model_box.setCurrentText("acme/turbo-7")
    data = window._current_model_data()
    assert data["type"] == "cloud"
    assert data["model"] == "acme/turbo-7"
    assert data["provider"] == "OpenAI"
    window.api_key_edit.setText("sk-test")
    assert window._missing_cloud_settings() is None
    window.workspace_box.setCurrentText(str(tmp_path))
    window.prompt.setPlainText("hello")
    sent: list[dict] = []
    window.task_requested.disconnect()
    window.task_requested.connect(lambda req: sent.append(req))
    window.send_prompt()
    assert len(sent) == 1
    assert sent[0]["cloud_model"] == "acme/turbo-7"
    assert sent[0]["provider"] == "OpenAI API"
    assert sent[0]["base_url"] == "https://api.openai.com/v1"
    assert sent[0]["api_key"] == "sk-test"
    window._set_busy(False)
    window.close()


def test_typed_cloud_model_preserved_when_fetch_arrives(qtbot, state_file):
    """A model typed while the fetch is in flight is not clobbered when the
    list arrives (e.g. Nvidia answering after a long timeout)."""
    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    token = window._models_fetch_token
    window.model_box.setCurrentText("my-typed-model")
    window._on_cloud_models_fetched(token, "OpenAI", "", ["gpt-5", "o3"])
    assert window.model_box.currentText() == "my-typed-model"
    data = window.model_box.currentData()
    assert data.get("model") == "my-typed-model"
    # The fetched list still arrived and is selectable.
    assert window.model_box.findText("gpt-5") >= 0
    assert window.model_box.findText("o3") >= 0
    window.close()


def test_cloud_fetch_error_shows_retry_button(qtbot, state_file):
    """A failed fetch reveals the Retry button; a later success hides it."""
    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    token = window._models_fetch_token
    window._on_cloud_models_fetched(token, "OpenAI", "ConnectTimeout", [])
    assert not window.model_retry_button.isHidden()
    assert not window.model_fetch_error.isHidden()
    window._on_cloud_models_fetched(token, "OpenAI", "", ["m1"])
    assert window.model_retry_button.isHidden()
    assert window.model_fetch_error.isHidden()
    window.close()


def test_retry_button_refetches_models(qtbot, state_file, monkeypatch):
    """Clicking Retry re-runs the model-list fetch for the current provider."""
    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    calls: list[dict] = []
    monkeypatch.setattr(
        window,
        "_start_cloud_models_fetch",
        lambda provider_data: calls.append(provider_data),
    )
    token = window._models_fetch_token
    window._on_cloud_models_fetched(token, "OpenAI", "ConnectTimeout", [])
    assert not window.model_retry_button.isHidden()
    window.model_retry_button.click()
    assert len(calls) == 1
    assert calls[0].get("provider") == "OpenAI"
    # Retry hides the error affordance while the new fetch is in flight.
    assert window.model_retry_button.isHidden()
    assert window.model_fetch_error.isHidden()
    window.close()


def test_typed_cloud_model_persists_and_restores(qtbot, state_file):
    """A manually typed cloud model is saved with state and restored on the
    next launch even when the endpoint's list can't be fetched."""
    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    window.model_box.setCurrentText("acme/turbo-7")
    state = window._state_dict()
    assert state["model_type"] == "cloud"
    assert state["cloud_provider"] == "OpenAI"
    assert state["cloud_model"] == "acme/turbo-7"
    window.close()
    # Simulate a restart with that saved choice while the endpoint is offline.
    window2 = make_window(qtbot)
    window2._restore_model_type = "cloud"
    window2._restore_cloud_provider = "OpenAI"
    window2._restore_cloud_model = "acme/turbo-7"
    window2.provider_box.setCurrentIndex(window2.provider_box.findText("OpenAI"))
    data = window2.model_box.currentData()
    assert data.get("model") == "acme/turbo-7"
    assert window2.model_box.currentText() == "acme/turbo-7"
    window2.close()


def test_local_provider_hides_spinner(qtbot, state_file):
    """Switching to the local provider stops a running spinner."""
    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    window.model_spinner.start()
    assert not window.model_spinner.isHidden()
    window.provider_box.setCurrentIndex(0)  # Local (GGUF)
    assert window.model_spinner.isHidden()
    assert not window.model_spinner._timer.isActive()
    window.close()


def test_cloud_models_fetch_failure_keeps_default(qtbot, state_file):
    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    token = window._models_fetch_token
    window._on_cloud_models_fetched(token, "OpenAI", "401 Unauthorized", [])
    assert window.model_box.count() == 1
    assert window.model_box.currentData().get("model") == "gpt-4o-mini"
    window.close()


def test_cloud_fetch_error_shows_401_detail(qtbot, state_file):
    """A 401 fetch failure explains the API key problem under the model box."""
    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    token = window._models_fetch_token
    window._on_cloud_models_fetched(token, "OpenAI", "Cloud error 401: Invalid API key", [])
    assert not window.model_fetch_error.isHidden()
    assert "401" in window.model_fetch_error.text()
    assert "API key" in window.model_fetch_error.text()
    window.close()


def test_cloud_fetch_error_shows_timeout_detail(qtbot, state_file):
    """A timeout fetch failure says so instead of blaming the API key."""
    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    token = window._models_fetch_token
    window._on_cloud_models_fetched(token, "OpenAI", "ReadTimeout", [])
    assert not window.model_fetch_error.isHidden()
    assert "timeout" in window.model_fetch_error.text().lower()
    window.close()


def test_cloud_fetch_success_hides_error_detail(qtbot, state_file):
    """A later successful fetch clears the previous error detail."""
    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    token = window._models_fetch_token
    window._on_cloud_models_fetched(token, "OpenAI", "Cloud error 401: nope", [])
    assert not window.model_fetch_error.isHidden()
    window._on_cloud_models_fetched(token, "OpenAI", "", ["m1"])
    assert window.model_fetch_error.isHidden()
    assert window.model_box.findText("m1") >= 0
    window.close()


def test_cloud_fetch_empty_result_is_not_an_error(qtbot, state_file):
    """An empty but successful response hides the error label (not an error)."""
    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    token = window._models_fetch_token
    window._on_cloud_models_fetched(token, "OpenAI", "", [])
    assert window.model_fetch_error.isHidden()
    window.close()


def test_describe_fetch_error_categories():
    from src.app import MainWindow

    describe = MainWindow._describe_fetch_error
    assert "401" in describe("Cloud error 401: invalid key")
    assert "403" in describe("Cloud error 403: forbidden")
    assert "404" in describe("Cloud error 404: not found")
    assert "timeout" in describe("ReadTimeout").lower()
    assert "connect" in describe("ConnectError").lower()
    assert "Error:" in describe("something weird")


def test_models_detect_worker_retries_once_on_timeout(qtbot, monkeypatch):
    """A timeout triggers one retry (same 15s timeout) before giving up."""
    import httpx

    import src.app as app_module

    calls: list[float] = []

    def flaky_fetch(base_url, api_key="", timeout=8.0):
        calls.append(timeout)
        if len(calls) == 1:
            raise httpx.ReadTimeout("timed out")
        return ["m2", "m1"]

    monkeypatch.setattr(app_module, "fetch_models", flaky_fetch)
    worker = app_module._ModelsDetectWorker("http://x/v1", "sk", timeout=15.0)
    results: list[tuple] = []
    worker.done.connect(lambda url, err, ids: results.append((url, err, ids)))
    worker.start()
    qtbot.waitUntil(lambda: bool(results), timeout=30000)
    worker.wait(5000)
    assert len(calls) == 2
    assert calls == [15.0, 15.0]  # full 15s budget per attempt
    assert results[0][1] == ""
    assert results[0][2] == ["m1", "m2"]


def test_models_detect_worker_does_not_retry_auth_error(qtbot, monkeypatch):
    """Auth errors are not retried — a retry won't fix a bad key."""
    import src.app as app_module

    calls: list[int] = []

    def bad_fetch(base_url, api_key="", timeout=8.0):
        calls.append(1)
        raise RuntimeError("Cloud error 401: invalid key")

    monkeypatch.setattr(app_module, "fetch_models", bad_fetch)
    worker = app_module._ModelsDetectWorker("http://x/v1", "sk")
    results: list[tuple] = []
    worker.done.connect(lambda url, err, ids: results.append((url, err, ids)))
    worker.start()
    qtbot.waitUntil(lambda: bool(results), timeout=30000)
    worker.wait(5000)
    assert len(calls) == 1
    assert "401" in results[0][1]


def test_is_timeout_error_classifier():
    import httpx

    from src.app import _is_timeout_error

    assert _is_timeout_error(httpx.ReadTimeout("x"))
    assert _is_timeout_error(httpx.ConnectTimeout("x"))
    assert _is_timeout_error(RuntimeError("ReadTimeout"))
    assert not _is_timeout_error(RuntimeError("Cloud error 401: nope"))
    assert not _is_timeout_error(httpx.ConnectError("refused"))


def test_cloud_models_fetch_starts_only_when_visible(qtbot, state_file, monkeypatch):
    window = make_window(qtbot)
    calls = []
    monkeypatch.setattr(
        window, "_start_cloud_models_fetch", lambda provider_data: calls.append(provider_data)
    )
    # Hidden window (e.g. startup or tests): no background fetch is started.
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    assert calls == []
    # Once visible, the current cloud provider is fetched on show, and
    # selecting a cloud provider starts a fetch for it.
    window.show()
    assert len(calls) == 1
    assert calls[0].get("provider") == "OpenAI"
    window.provider_box.setCurrentIndex(window.provider_box.findText("Groq"))
    assert len(calls) == 2
    assert calls[1].get("provider") == "Groq"
    # The local provider never triggers a fetch.
    window.provider_box.setCurrentIndex(0)
    assert len(calls) == 2
    window.close()


def test_cloud_models_fetch_keeps_running_workers(qtbot, state_file, monkeypatch):
    """Starting a new fetch must never drop the reference to a running worker.

    Dropping the last Python reference to a QThread whose ``run()`` is still
    executing aborts the whole process ("QThread: Destroyed while thread is
    still running"). This happens when the provider changes or the Providers
    list is edited while a fetch is in flight, so every in-flight worker has
    to stay referenced until its thread ends.
    """
    import time

    window = make_window(qtbot)

    def slow_fetch(base_url, api_key="", timeout=8.0):
        time.sleep(0.5)
        return ["slow-model"]

    monkeypatch.setattr("src.app.fetch_models", slow_fetch)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    window.show()  # showEvent starts the fetch for the current provider
    assert len(window._models_workers) == 1
    first = window._models_workers[0]
    assert first.isRunning()
    # Switching providers starts a second fetch while the first is still
    # running; the old worker must remain referenced (crash before the fix).
    window.provider_box.setCurrentIndex(window.provider_box.findText("Groq"))
    assert len(window._models_workers) == 2
    assert window._models_workers[0] is first
    assert first.isRunning()
    # A same-provider refetch is deduped while one is in flight.
    window._start_cloud_models_fetch({
        "type": "cloud", "provider": "Groq",
        "base_url": "https://api.groq.com/openai/v1", "model": "",
    })
    assert len(window._models_workers) == 2
    # Once the threads end, the workers are released and the window closes
    # cleanly (closeEvent waits for them).
    qtbot.waitUntil(lambda: len(window._models_workers) == 0, timeout=5000)
    window.close()


def test_cloud_providers_round_trip(qtbot, state_file, tmp_path):
    window = make_window(qtbot)
    window.settings_dialog.add_cloud_provider("Internal", "https://internal/v1", "hw")
    # Select the new provider on the main page so state records it.
    window.provider_box.setCurrentIndex(window.provider_box.findText("Internal"))
    state = window._state_dict()
    assert state["model_type"] == "cloud"
    assert state["cloud_provider"] == "Internal"
    assert any(p["name"] == "Internal" for p in state["cloud_providers"])
    window._save_state()
    window.close()
    del window
    window2 = make_window(qtbot)
    combo = window2.settings_dialog.cloud_provider_combo
    assert combo.currentText() == "Internal"
    assert window2.base_url_edit.text() == "https://internal/v1"
    # The saved provider is restored on the main page provider box.
    assert window2.provider_box.currentText() == "Internal"
    assert window2.model_box.currentData().get("model") == "hw"
    window2.close()


def test_import_config_replaces_conversation(qtbot, state_file, tmp_path, monkeypatch):
    import json

    window = make_window(qtbot)
    window._append_message("You", "old user message")
    window._append_message("Agent", "old agent reply")

    imported = {
        "history": [
            {"role": "user", "content": "new question"},
            {"role": "assistant", "content": "new answer"},
        ],
        "model_path": "",
        "workspace": str(tmp_path),
        "context_size": "4096",
        "gpu_layers": 0,
        "max_steps": 8,
        "temperature": 0.2,
        "theme": "dark",
        "model_type": "cloud",
        "cloud_provider": "OpenAI",
        "cloud_model": "gpt-4o-mini",
        "base_url": "https://api.openai.com/v1",
        "cloud_providers": [],
    }
    cfg = tmp_path / "imported.json"
    cfg.write_text(json.dumps(imported), encoding="utf-8")
    monkeypatch.setattr(
        "src.app.QFileDialog.getOpenFileName",
        lambda *a, **k: (str(cfg), "JSON Files (*.json)"),
    )

    window._import_config()

    # The old conversation is gone; only the imported history is rendered.
    plain = window.transcript.toPlainText()
    assert "old user message" not in plain
    assert "old agent reply" not in plain
    assert "new question" in plain
    assert "new answer" in plain
    assert [(m["role"], m["content"]) for m in window.history] == [
        ("user", "new question"),
        ("assistant", "new answer"),
    ]
    window.close()


def test_provider_edit_dialog_validation(qtbot):
    dialog = ProviderEditDialog(existing=["OpenAI"])
    qtbot.addWidget(dialog)
    dialog._accept()  # empty name
    assert dialog._error.text() != ""
    dialog.name_edit.setText("OpenAI")
    dialog.base_url_edit.setText("https://x")
    dialog._accept()
    assert "already exists" in dialog._error.text()
    dialog.name_edit.setText("Mine")
    dialog._accept()
    assert dialog.result_data() == {
        "name": "Mine",
        "api_key": "",
        "base_url": "https://x",
        "model": "",
        "models": [],
    }
    dialog.close()


def test_provider_edit_dialog_prefills_models_from_cache(qtbot, state_file):
    """The edit dialog lists the provider's cached fetched models up front."""
    window = make_window(qtbot)
    sd = window.settings_dialog
    window._store_models_cache("https://internal.example.com/v1", ["n1", "n2"])
    dialog = ProviderEditDialog(
        sd,
        existing=["OpenAI"],
        name="Internal",
        base_url="https://internal.example.com/v1",
        model="n1",
        models_cache=window._models_cache,
    )
    qtbot.addWidget(dialog)
    assert dialog.model_box.count() == 2
    assert dialog.model_box.itemText(0) == "n1"
    assert dialog.model_box.itemText(1) == "n2"
    assert dialog.model_box.currentText() == "n1"
    dialog.close()
    window.close()


def test_provider_add_dialog_fills_models_when_url_typed(qtbot, state_file):
    """Typing a known base URL fills the model combo from the cache."""
    window = make_window(qtbot)
    sd = window.settings_dialog
    window._store_models_cache("https://internal.example.com/v1", ["n1", "n2"])
    dialog = ProviderEditDialog(sd, existing=["OpenAI"], models_cache=window._models_cache)
    qtbot.addWidget(dialog)
    assert dialog.model_box.count() == 0
    # Trailing slashes are normalized against the cache key.
    dialog.base_url_edit.setText("https://internal.example.com/v1/")
    assert dialog.model_box.count() == 2
    assert dialog.model_box.itemText(0) == "n1"
    # An unknown URL leaves the combo alone.
    dialog.base_url_edit.setText("https://unknown.example.com/v1")
    assert dialog.model_box.count() == 2
    dialog.close()
    window.close()


def test_provider_edit_dialog_keeps_model_not_in_fetched_list(qtbot, state_file):
    """A saved model missing from the fetched list is preserved in the combo."""
    window = make_window(qtbot)
    sd = window.settings_dialog
    window._store_models_cache("https://internal.example.com/v1", ["n1"])
    dialog = ProviderEditDialog(
        sd,
        existing=["OpenAI"],
        name="Internal",
        base_url="https://internal.example.com/v1",
        model="legacy-model",
        models_cache=window._models_cache,
    )
    qtbot.addWidget(dialog)
    assert dialog.model_box.count() == 1
    assert dialog.model_box.currentText() == "legacy-model"
    assert dialog.result_data()["model"] == "legacy-model"
    dialog.close()
    window.close()


def test_provider_edit_dialog_has_detect_button(qtbot):
    """The edit dialog can detect and save the endpoint's model list."""
    dialog = ProviderEditDialog(existing=["OpenAI"])
    qtbot.addWidget(dialog)
    assert dialog.detect_button.isEnabled()
    # The editable model field remains for typing a default model by hand.
    assert dialog.model_box.isEditable()
    # The status label starts empty and a status can be shown.
    assert dialog.model_status.text() == ""
    dialog._set_status("ok", error=False)
    assert dialog.model_status.text() == "ok"
    dialog.close()


def test_provider_edit_dialog_has_api_key_field(qtbot):
    dialog = ProviderEditDialog(existing=["OpenAI"], api_key="sk-prefilled")
    qtbot.addWidget(dialog)
    assert dialog.api_key_edit.text() == "sk-prefilled"
    dialog.api_key_edit.setText("sk-entered")
    data = dialog.result_data()
    assert data["api_key"] == "sk-entered"
    assert data["base_url"] == ""
    dialog.close()


def _local_model_index(window, suffix: str) -> int:
    """Index of the local model item whose path ends with ``suffix``."""
    for i in range(window.model_box.count()):
        data = window.model_box.itemData(i)
        if data and data.get("type") == "local" and data.get("path", "").endswith(suffix):
            return i
    return -1


def test_local_slow_model_shows_warning(qtbot, state_file, monkeypatch, tmp_path):
    """A very-low-bit / too-large model triggers an inline speed warning."""
    import src.app as app_module
    from src.model_advisor import HardwareInfo

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "qwen-30b-TQ1_0.gguf").write_bytes(b"x")
    (models_dir / "llama-7b-Q4_K_M.gguf").write_bytes(b"x")
    monkeypatch.setattr(app_module, "MODELS_DIR", models_dir)
    monkeypatch.setattr(
        app_module,
        "detect_hardware",
        lambda: HardwareInfo(ram_gb=16, gpu_name="GTX 1050 Ti", vram_gb=4),
    )
    window = make_window(qtbot)

    slow_idx = _local_model_index(window, "qwen-30b-TQ1_0.gguf")
    assert slow_idx >= 0
    window.model_box.setCurrentIndex(slow_idx)
    assert not window.model_warning.isHidden()
    assert "TQ1_0" in window.model_warning.text()
    # A faster alternative is installed, so the switch button shows.
    assert not window.faster_model_button.isHidden()

    fast_idx = _local_model_index(window, "llama-7b-Q4_K_M.gguf")
    window.model_box.setCurrentIndex(fast_idx)
    assert window.model_warning.isHidden()
    assert window.faster_model_button.isHidden()
    window.close()


def test_cloud_selection_hides_speed_warning(qtbot, state_file, monkeypatch, tmp_path):
    """The warning only applies to local GGUF models."""
    import src.app as app_module
    from src.model_advisor import HardwareInfo

    monkeypatch.setattr(
        app_module,
        "detect_hardware",
        lambda: HardwareInfo(ram_gb=16, gpu_name="GTX 1050 Ti", vram_gb=4),
    )
    window = make_window(qtbot)
    window.model_warning.setText("stale")
    window.model_warning.setVisible(True)
    window.faster_model_button.setVisible(True)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    assert window.model_warning.isHidden()
    assert window.faster_model_button.isHidden()
    window.close()


def test_local_model_alternatives_exclude_slow(qtbot, state_file, monkeypatch, tmp_path):
    """Alternatives list skips the current model and other high-risk ones."""
    import src.app as app_module
    from src.model_advisor import HardwareInfo

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "qwen-30b-TQ1_0.gguf").write_bytes(b"x")
    (models_dir / "llama-7b-Q4_K_M.gguf").write_bytes(b"x")
    (models_dir / "mistral-70b-Q4_K_M.gguf").write_bytes(b"x")
    monkeypatch.setattr(app_module, "MODELS_DIR", models_dir)
    window = make_window(qtbot)
    window._hardware_info = HardwareInfo(ram_gb=16, gpu_name="GTX 1050 Ti", vram_gb=4)

    alternatives = window._local_model_alternatives(
        str(models_dir / "qwen-30b-TQ1_0.gguf")
    )
    names = [m["name"] for m in alternatives]
    assert names == ["llama-7b-Q4_K_M.gguf"]  # the 70B and the current one are excluded
    window.close()


def test_faster_model_dialog_selects_path(qtbot):
    """The picker dialog hands back the chosen model path."""
    from src.app import _FasterModelDialog

    dialog = _FasterModelDialog(
        [
            {"name": "llama-7b-Q4_K_M.gguf", "path": "/m/llama.gguf", "size_mb": 4096, "params_b": 7, "quant": "Q4_K_M"},
            {"name": "qwen-3b.gguf", "path": "/m/qwen.gguf", "size_mb": 2048, "params_b": 3, "quant": "Q4_K_M"},
        ]
    )
    qtbot.addWidget(dialog)
    assert dialog.list.count() == 2
    dialog.list.setCurrentRow(1)
    dialog._use()
    assert dialog.selected_path == "/m/qwen.gguf"
    assert dialog.result() == 1  # accepted
    dialog.close()


def test_suggest_gpu_layers_applies_recommendation(qtbot, state_file, monkeypatch, tmp_path):
    """The Suggest button computes and applies the best GPU layers."""
    import src.app as app_module
    from src.model_advisor import HardwareInfo

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "llama-7b.gguf").write_bytes(b"x")
    monkeypatch.setattr(app_module, "MODELS_DIR", models_dir)
    monkeypatch.setattr(
        app_module,
        "detect_hardware",
        lambda: HardwareInfo(ram_gb=16, gpu_name="GTX 1050 Ti", vram_gb=4),
    )
    monkeypatch.setattr(
        app_module,
        "recommend_gpu_layers_for_path",
        lambda path, vram: {
            "ok": True,
            "layers": 16,
            "total_layers": 32,
            "model_size_gb": 8.0,
            "vram_gb": 4.0,
            "reason": "~16 of 32 layers fit in your 4 GB VRAM",
        },
    )
    window = make_window(qtbot)
    sd = window.settings_dialog
    # Auto-detected suggestion appears when a local model is selected.
    assert not sd.gpu_advice.isHidden()
    assert "Suggested GPU layers: 16" in sd.gpu_advice.text()
    assert "✓" not in sd.gpu_advice.text()  # not applied yet
    # Clicking Suggest applies the recommendation.
    sd.suggest_gpu_layers()
    assert sd.gpu_layers.value() == 16
    assert "Applied" in sd.gpu_advice.text()
    # Everything-fits shows "All (-1)" and marks the value as applied.
    monkeypatch.setattr(
        app_module,
        "recommend_gpu_layers_for_path",
        lambda path, vram: {
            "ok": True,
            "layers": -1,
            "total_layers": 32,
            "model_size_gb": 0.1,
            "vram_gb": 4.0,
            "reason": "all 32 layers fit in your 4 GB VRAM",
        },
    )
    sd.gpu_layers.setValue(-1)
    sd.refresh_gpu_layers_advice()
    assert "All (-1)" in sd.gpu_advice.text()
    assert "✓ applied" in sd.gpu_advice.text()
    window.close()


def test_suggest_gpu_layers_requires_local_model(qtbot, state_file, monkeypatch):
    """Cloud selection can't suggest GPU layers — asks for a local model."""
    import src.app as app_module
    from src.model_advisor import HardwareInfo

    monkeypatch.setattr(
        app_module,
        "detect_hardware",
        lambda: HardwareInfo(ram_gb=16, gpu_name="GTX 1050 Ti", vram_gb=4),
    )
    window = make_window(qtbot)
    window.provider_box.setCurrentIndex(window.provider_box.findText("OpenAI"))
    sd = window.settings_dialog
    sd.suggest_gpu_layers()
    assert "local GGUF model" in sd.gpu_advice.text()
    window.close()


