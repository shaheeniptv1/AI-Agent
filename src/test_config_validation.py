"""Tests for the Pydantic config schemas in config_validation.py."""

import json
from pathlib import Path

import pytest

from pydantic import ValidationError

from src.config_validation import (
    AppState,
    CloudCredentials,
    MCPConfig,
    MCPServerConfig,
    validate_app_state,
    validate_cloud_credentials,
    validate_mcp_config,
)


# --- AppState field validators ------------------------------------------------


def _write_state(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "app_state.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_valid_app_state_round_trips(tmp_path: Path) -> None:
    data = {
        "history": [{"role": "user", "content": "hi"}],
        "model_path": "m.gguf",
        "model_type": "local",
        "theme": "dark",
        "context_size": "8192",
        "gpu_layers": 20,
        "max_steps": 12,
        "temperature": 0.5,
        "models_dir": "/models",
        "cloud_providers": [{"name": "OpenAI", "base_url": "x"}],
    }
    state = validate_app_state(_write_state(tmp_path, data))
    assert state.model_type == "local"
    assert state.theme == "dark"
    assert state.context_size == "8192"
    assert state.cloud_providers[0]["name"] == "OpenAI"


def test_app_state_rejects_bad_role(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        AppState(history=[{"role": "system", "content": "x"}])


def test_app_state_rejects_bad_model_type(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        AppState(model_type="remote")


def test_app_state_rejects_bad_theme(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        AppState(theme="neon")


def test_app_state_rejects_bad_context_size(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        AppState(context_size="9999")


def test_app_state_defaults_when_empty() -> None:
    state = AppState()
    assert state.history == []
    assert state.model_type == "local"
    assert state.theme == "dark"
    assert state.context_size == "8192"


def test_app_state_allows_extra_keys() -> None:
    # extra="allow" keeps forward compatibility with new fields.
    state = AppState(**{"models_dir": "/m", "future_field": 123})
    assert state.models_dir == "/m"
    assert state.model_dump()["future_field"] == 123


# --- CloudCredentials ----------------------------------------------------------


def test_cloud_credentials_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "cloud_credentials.json"
    path.write_text(
        json.dumps({"api_key": "sk-x", "providers": {"OpenAI": "sk-y"}}),
        encoding="utf-8",
    )
    creds = validate_cloud_credentials(path)
    assert creds.api_key == "sk-x"
    assert creds.providers["OpenAI"] == "sk-y"


def test_cloud_credentials_defaults() -> None:
    creds = CloudCredentials()
    assert creds.api_key == ""
    assert creds.providers == {}


# --- MCPConfig ----------------------------------------------------------------


def test_mcp_config_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "mcp_servers.json"
    path.write_text(
        json.dumps(
            {
                "servers": {
                    "local-fs": {
                        "command": "python",
                        "args": ["-m", "fs_server"],
                        "env": {"AGENT_WORKSPACE": "/ws"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    config = validate_mcp_config(path)
    server = config.servers["local-fs"]
    assert isinstance(server, MCPServerConfig)
    assert server.command == "python"
    assert server.args == ["-m", "fs_server"]
    assert server.env["AGENT_WORKSPACE"] == "/ws"


def test_mcp_config_empty() -> None:
    config = MCPConfig()
    assert config.servers == {}


def test_mcp_config_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(Exception):
        validate_mcp_config(tmp_path / "does_not_exist.json")
