"""Pydantic schema validation for configuration files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HistoryEntry(BaseModel):
    role: str
    content: str

    @field_validator("role")
    @classmethod
    def validate_role(cls, v: str) -> str:
        if v not in ("user", "assistant"):
            raise ValueError("role must be 'user' or 'assistant'")
        return v


class AppState(BaseModel):
    """Schema for app_state.json."""

    history: list[HistoryEntry] = Field(default_factory=list)
    model_path: str = ""
    model_type: str = "local"
    cloud_provider: str = ""
    cloud_model: str = ""
    workspace: str = ""
    context_size: str = "8192"
    gpu_layers: int = 0
    max_steps: int = 8
    temperature: float = 0.2
    theme: str = "dark"
    routing_enabled: bool = False
    routing_small_model: str = ""
    routing_threshold: int = 500
    base_url: str = ""
    models_dir: str = ""
    cloud_providers: list[dict[str, Any]] = Field(default_factory=list)
    # Legacy field for migration
    api_key: str = ""

    model_config = ConfigDict(extra="allow")

    @field_validator("model_type")
    @classmethod
    def validate_model_type(cls, v: str) -> str:
        if v not in ("local", "cloud"):
            raise ValueError("model_type must be 'local' or 'cloud'")
        return v

    @field_validator("theme")
    @classmethod
    def validate_theme(cls, v: str) -> str:
        if v not in ("dark", "light"):
            raise ValueError("theme must be 'dark' or 'light'")
        return v

    @field_validator("context_size")
    @classmethod
    def validate_context_size(cls, v: str) -> str:
        allowed = {"2048", "4096", "8192", "16384", "32768"}
        if v not in allowed:
            raise ValueError(f"context_size must be one of {allowed}")
        return v


class CloudCredentials(BaseModel):
    """Schema for cloud_credentials.json."""

    api_key: str = ""
    providers: dict[str, str] = Field(default_factory=dict)


class MCPServerConfig(BaseModel):
    """Schema for a single MCP server configuration."""

    command: str = ""
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)


class MCPConfig(BaseModel):
    """Schema for mcp_servers.json."""

    servers: dict[str, MCPServerConfig] = Field(default_factory=dict)


def validate_app_state(path: Path) -> AppState:
    """Validate and parse app_state.json, returning an AppState model.

    Raises ValidationError if the file is malformed or missing required fields.
    """
    import json

    data = json.loads(path.read_text(encoding="utf-8"))
    return AppState.model_validate(data)


def validate_cloud_credentials(path: Path) -> CloudCredentials:
    """Validate and parse cloud_credentials.json."""
    import json

    data = json.loads(path.read_text(encoding="utf-8"))
    return CloudCredentials.model_validate(data)


def validate_mcp_config(path: Path) -> MCPConfig:
    """Validate and parse mcp_servers.json."""
    import json

    data = json.loads(path.read_text(encoding="utf-8"))
    return MCPConfig.model_validate(data)


def validate_all_configs(config_dir: Path) -> tuple[AppState, CloudCredentials, MCPConfig]:
    """Validate all three config files in a config directory.

    Returns a tuple of validated models. Raises ValidationError on failure.
    """
    return (
        validate_app_state(config_dir / "app_state.json"),
        validate_cloud_credentials(config_dir / "cloud_credentials.json"),
        validate_mcp_config(config_dir / "mcp_servers.json"),
    )