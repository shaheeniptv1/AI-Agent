"""Tests for the OS-standard per-user config/data directories and migration."""

import json
from pathlib import Path

import pytest

import src.app as app_module

APP_NAME = "AI-Agent"


def test_windows_config_dir_uses_appdata(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module.sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", r"C:\Users\someone\AppData\Roaming")
    assert app_module._default_config_dir() == Path(
        r"C:\Users\someone\AppData\Roaming"
    ) / APP_NAME


def test_windows_config_dir_falls_back_without_appdata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_module.sys, "platform", "win32")
    monkeypatch.delenv("APPDATA", raising=False)
    assert app_module._default_config_dir() == app_module.APP_DIR / APP_NAME


def test_macos_config_dir_uses_application_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_module.sys, "platform", "darwin")
    monkeypatch.setenv("HOME", "/Users/someone")
    assert app_module._default_config_dir() == Path(
        "/Users/someone/Library/Application Support"
    ) / APP_NAME


def test_linux_config_dir_uses_xdg(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CONFIG_HOME", "/home/someone/.config")
    assert app_module._default_config_dir() == Path("/home/someone/.config") / APP_NAME


def test_linux_config_dir_defaults_to_home(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module.sys, "platform", "linux")
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setenv("HOME", "/home/someone")
    assert app_module._default_config_dir() == Path("/home/someone/.config") / APP_NAME


def test_settings_files_live_under_config_dir() -> None:
    assert app_module.CONFIG_DIR == app_module._default_config_dir()
    assert app_module.STATE_FILE.parent == app_module.CONFIG_DIR
    assert app_module.MCP_CONFIG_FILE.parent == app_module.CONFIG_DIR
    assert app_module.BENCHMARK_FILE.parent == app_module.CONFIG_DIR


def test_windows_data_dir_uses_appdata(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module.sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", r"C:\Users\someone\AppData\Roaming")
    assert app_module._default_data_dir() == Path(
        r"C:\Users\someone\AppData\Roaming"
    ) / APP_NAME


def test_windows_data_dir_falls_back_without_appdata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_module.sys, "platform", "win32")
    monkeypatch.delenv("APPDATA", raising=False)
    assert app_module._default_data_dir() == app_module.APP_DIR / APP_NAME


def test_linux_data_dir_uses_xdg_data_home(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module.sys, "platform", "linux")
    monkeypatch.setenv("XDG_DATA_HOME", "/home/someone/.local/share")
    assert app_module._default_data_dir() == Path(
        "/home/someone/.local/share"
    ) / APP_NAME


def test_linux_data_dir_defaults_to_home(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module.sys, "platform", "linux")
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setenv("HOME", "/home/someone")
    assert app_module._default_data_dir() == Path(
        "/home/someone/.local/share"
    ) / APP_NAME


def test_models_and_workspace_live_under_data_dir() -> None:
    assert app_module.DATA_DIR == app_module._default_data_dir()
    assert isinstance(app_module.MODELS_DIR, Path)
    assert app_module.DEFAULT_WORKSPACE.parent == app_module.DATA_DIR


def test_migrate_copies_legacy_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    old_dir.mkdir()
    (old_dir / "app_state.json").write_text('{"history": []}', encoding="utf-8")
    (old_dir / "cloud_credentials.json").write_text(
        '{"api_key": "x"}', encoding="utf-8"
    )
    (old_dir / "benchmarks.json").write_text("[]", encoding="utf-8")

    monkeypatch.setattr(app_module, "APP_DIR", old_dir)
    monkeypatch.setattr(app_module, "CONFIG_DIR", new_dir)
    app_module._migrate_legacy_config()

    assert (new_dir / "app_state.json").read_text(encoding="utf-8") == '{"history": []}'
    assert (new_dir / "cloud_credentials.json").read_text(
        encoding="utf-8"
    ) == '{"api_key": "x"}'
    assert (new_dir / "benchmarks.json").read_text(encoding="utf-8") == "[]"
    # Legacy files are left in place; only a copy is taken.
    assert (old_dir / "app_state.json").exists()


def test_migrate_does_not_overwrite_existing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    old_dir.mkdir()
    new_dir.mkdir()
    (old_dir / "app_state.json").write_text("old-version", encoding="utf-8")
    (new_dir / "app_state.json").write_text("new-version", encoding="utf-8")

    monkeypatch.setattr(app_module, "APP_DIR", old_dir)
    monkeypatch.setattr(app_module, "CONFIG_DIR", new_dir)
    app_module._migrate_legacy_config()

    assert (new_dir / "app_state.json").read_text(encoding="utf-8") == "new-version"


def test_migrate_noop_when_same_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(app_module, "APP_DIR", tmp_path)
    monkeypatch.setattr(app_module, "CONFIG_DIR", tmp_path)
    app_module._migrate_legacy_config()
    assert list(tmp_path.iterdir()) == []


def test_migrate_legacy_data_moves_workspace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    (old_dir / "workspace").mkdir(parents=True)
    (old_dir / "workspace" / "notes.txt").write_text("hi", encoding="utf-8")

    monkeypatch.setattr(app_module, "APP_DIR", old_dir)
    monkeypatch.setattr(app_module, "DATA_DIR", new_dir)
    app_module._migrate_legacy_data()

    assert (new_dir / "workspace" / "notes.txt").read_text(encoding="utf-8") == "hi"
    assert not (old_dir / "workspace").exists()


def test_migrate_legacy_data_skips_placeholder_workspace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    (old_dir / "workspace").mkdir(parents=True)
    (old_dir / "workspace" / ".gitkeep").write_text("", encoding="utf-8")

    monkeypatch.setattr(app_module, "APP_DIR", old_dir)
    monkeypatch.setattr(app_module, "DATA_DIR", new_dir)
    app_module._migrate_legacy_data()

    # Nothing to migrate: the placeholder stays put, nothing is created.
    assert not new_dir.exists()
    assert (old_dir / "workspace" / ".gitkeep").exists()


def test_migrate_legacy_data_moves_gguf_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    (old_dir / "models" / "GGUF").mkdir(parents=True)
    (old_dir / "models" / "GGUF" / "coder.gguf").write_bytes(b"gguf")
    # Unrelated content next to the models folder must not move.
    sd_dir = old_dir / "models" / "stable-diffusion"
    sd_dir.mkdir(parents=True)
    (sd_dir / "v1.safetensors").write_bytes(b"sd")

    monkeypatch.setattr(app_module, "APP_DIR", old_dir)
    monkeypatch.setattr(app_module, "DATA_DIR", new_dir)
    app_module._migrate_legacy_data()

    assert (new_dir / "models" / "GGUF" / "coder.gguf").read_bytes() == b"gguf"
    assert not (old_dir / "models" / "GGUF" / "coder.gguf").exists()
    # Non-model content stays in the app directory.
    assert (old_dir / "models" / "stable-diffusion" / "v1.safetensors").exists()
    assert not (new_dir / "models" / "stable-diffusion").exists()


def test_migrate_legacy_data_is_idempotent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    (old_dir / "models").mkdir(parents=True)
    (old_dir / "models" / "a.gguf").write_bytes(b"a")
    (new_dir / "models").mkdir(parents=True)
    (new_dir / "models" / "a.gguf").write_bytes(b"newer")

    monkeypatch.setattr(app_module, "APP_DIR", old_dir)
    monkeypatch.setattr(app_module, "DATA_DIR", new_dir)
    app_module._migrate_legacy_data()

    # An existing target is never overwritten.
    assert (new_dir / "models" / "a.gguf").read_bytes() == b"newer"


def test_migrate_legacy_data_rewrites_state_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    (old_dir / "models").mkdir(parents=True)
    (old_dir / "models" / "m.gguf").write_bytes(b"m")
    state_file = tmp_path / "app_state.json"
    state_file.write_text(
        json.dumps(
            {
                "model_path": str(old_dir / "models" / "m.gguf"),
                "routing_small_model": str(old_dir / "models" / "m.gguf"),
                "workspace": str(old_dir / "workspace"),
                "history": [{"role": "user", "content": str(old_dir / "models")}],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(app_module, "APP_DIR", old_dir)
    monkeypatch.setattr(app_module, "DATA_DIR", new_dir)
    monkeypatch.setattr(app_module, "STATE_FILE", state_file)
    app_module._migrate_legacy_data()

    data = json.loads(state_file.read_text(encoding="utf-8"))
    assert data["model_path"] == str(new_dir / "models" / "m.gguf")
    assert data["routing_small_model"] == str(new_dir / "models" / "m.gguf")
    assert data["workspace"] == str(new_dir / "workspace")
    assert data["history"][0]["content"] == str(new_dir / "models")


def test_migrate_legacy_data_noop_when_same_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(app_module, "APP_DIR", tmp_path)
    monkeypatch.setattr(app_module, "DATA_DIR", tmp_path)
    app_module._migrate_legacy_data()
    assert list(tmp_path.iterdir()) == []


def test_migrate_legacy_appname_copies_old_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Old config lives under %APPDATA%/ShaheenCodeingAgent; new target is AI-Agent.
    old_dir = tmp_path / "Roaming" / "ShaheenCodeingAgent"
    old_dir.mkdir(parents=True)
    (old_dir / "app_state.json").write_text(
        '{"history": [], "model_path": "x"}', encoding="utf-8"
    )
    (old_dir / "models").mkdir()
    (old_dir / "models" / "coder.gguf").write_bytes(b"gguf")

    new_dir = tmp_path / "Roaming" / "AI-Agent"
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    monkeypatch.setattr(app_module, "CONFIG_DIR", new_dir)
    monkeypatch.setattr(app_module, "APP_DIR", tmp_path / "app")

    app_module._migrate_legacy_appname()

    assert (new_dir / "app_state.json").read_text(encoding="utf-8") == (
        '{"history": [], "model_path": "x"}'
    )
    assert (new_dir / "models" / "coder.gguf").read_bytes() == b"gguf"
    # Old folder is emptied (moved on same volume), never duplicated.
    assert not (old_dir / "app_state.json").exists()


def test_migrate_legacy_appname_never_overwrites(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    old_dir = tmp_path / "Roaming" / "ShaheenCodeingAgent"
    old_dir.mkdir(parents=True)
    (old_dir / "app_state.json").write_text("old", encoding="utf-8")

    new_dir = tmp_path / "Roaming" / "AI-Agent"
    new_dir.mkdir(parents=True)
    (new_dir / "app_state.json").write_text("new", encoding="utf-8")

    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    monkeypatch.setattr(app_module, "CONFIG_DIR", new_dir)
    monkeypatch.setattr(app_module, "APP_DIR", tmp_path / "app")

    app_module._migrate_legacy_appname()

    # Existing new file wins; re-run is a harmless no-op.
    assert (new_dir / "app_state.json").read_text(encoding="utf-8") == "new"
    assert (old_dir / "app_state.json").exists()


def test_install_to_config_creates_missing_dir(tmp_path: Path) -> None:
    from src.mcp_marketplace import install_to_config

    target = tmp_path / "deep" / "nested" / "mcp_servers.json"
    assert install_to_config(target, "demo", {"command": "python"})
    assert (tmp_path / "deep" / "nested" / "mcp_servers.json").exists()
