"""Python plugin system for custom agent tools.

A plugin is a single ``.py`` file placed in the plugins directory (by default
``<config-dir>/plugins``). It declares metadata and a list of tools:

.. code-block:: python

    PLUGIN_NAME = "echo"
    PLUGIN_VERSION = "1.0.0"
    PLUGIN_DESCRIPTION = "Echo text back."

    def echo(text):
        return "You said: " + text

    TOOLS = [
        {
            "name": "echo",
            "description": "Echo the given text back verbatim.",
            "parameters": {
                "text": {"type": "string", "description": "Text to echo."},
            },
            "function": echo,
        },
    ]

Each tool's ``function`` receives the arguments as keyword arguments (from the
model's JSON tool call) and returns a string (or any object whose ``str()`` or
JSON representation renders the result). Arguments are validated and coerced
against the ``parameters`` spec before the function runs; failures raise
``PluginToolError`` which the agent turns into a ``ToolResult``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

APP_NAME = "ShaheenCodeingAgent"


class PluginLoadError(Exception):
    """A plugin file could not be loaded (import or declaration error)."""

    def __init__(self, source: Path | str, message: str) -> None:
        self.source = str(source)
        super().__init__(f"{self.source}: {message}")


class PluginToolError(Exception):
    """A plugin tool call failed (bad arguments or the tool raised)."""


@dataclass(frozen=True)
class PluginTool:
    """A single tool exposed by a plugin."""

    name: str
    description: str
    parameters: dict[str, dict[str, Any]]
    function: Callable[..., Any]


@dataclass
class Plugin:
    """A loaded plugin and the tools it contributes."""

    name: str
    version: str
    description: str
    source: Path
    tools: list[PluginTool] = field(default_factory=list)


def default_plugins_dir() -> Path:
    """Return the OS-standard per-user plugins directory for this app.

    Mirrors the config-dir lookup used by the app (Windows ``%APPDATA%``,
    macOS ``~/Library/Application Support``, Linux ``$XDG_CONFIG_HOME`` or
    ``~/.config``) with ``plugins`` appended, falling back to the app
    directory. Implemented here (not in ``app.py``) so the agent core can
    construct a ``PluginManager`` without importing the Qt UI.
    """
    if sys.platform == "win32":
        base = os.environ.get("APPDATA")
        if base:
            return Path(base) / APP_NAME / "plugins"
    elif sys.platform == "darwin":
        base = os.environ.get("HOME")
        if base:
            return Path(base) / "Library" / "Application Support" / APP_NAME / "plugins"
    else:
        base = os.environ.get("XDG_CONFIG_HOME")
        if base:
            return Path(base) / APP_NAME / "plugins"
        base = os.environ.get("HOME")
        if base:
            return Path(base) / ".config" / APP_NAME / "plugins"
    return Path(__file__).resolve().parent.parent / APP_NAME / "plugins"


def _coerce(value: Any, spec: dict[str, Any], param_name: str) -> Any:
    """Coerce ``value`` to the declared type of ``spec`` (raise on failure)."""
    declared = spec.get("type")
    if declared is None:
        return value
    type_name = str(declared).lower()
    try:
        if type_name in ("string", "str"):
            return str(value)
        if type_name in ("integer", "int"):
            if isinstance(value, bool):
                return int(value)
            if isinstance(value, str) and not value.strip().lstrip("-").isdigit():
                raise ValueError(f"not an integer: {value!r}")
            return int(value)
        if type_name in ("number", "float"):
            return float(value)
        if type_name in ("boolean", "bool"):
            if isinstance(value, bool):
                return value
            if value in (0, 1):
                return bool(value)
            if isinstance(value, str):
                lowered = value.strip().lower()
                if lowered in ("true", "1", "yes", "on"):
                    return True
                if lowered in ("false", "0", "no", "off"):
                    return False
            raise ValueError(f"not a boolean: {value!r}")
        if type_name in ("array", "list"):
            if not isinstance(value, list):
                raise ValueError(f"not a list: {value!r}")
            return value
        if type_name in ("object", "dict"):
            if not isinstance(value, dict):
                raise ValueError(f"not an object: {value!r}")
            return value
        return value
    except ValueError as exc:
        raise PluginToolError(
            f"Argument '{param_name}' must be {declared}, got {value!r}: {exc}"
        ) from exc


def _format_result(result: Any) -> str:
    """Render a plugin tool's return value as text for the agent."""
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    if isinstance(result, bytes):
        return result.decode("utf-8", errors="replace")
    if isinstance(result, (dict, list)):
        return json.dumps(result, ensure_ascii=False, default=str)
    return str(result)


class PluginManager:
    """Discover, load, and invoke plugin tools from a plugins directory."""

    def __init__(self, plugins_dir: str | Path | None = None) -> None:
        self.plugins_dir = Path(plugins_dir) if plugins_dir else default_plugins_dir()
        self.plugins: list[Plugin] = []
        self.errors: list[PluginLoadError] = []
        self.load()

    def load(self) -> None:
        """Scan the plugins directory, loading every ``*.py`` plugin.

        Invalid files are recorded in ``errors`` without aborting the scan,
        so one broken plugin never takes down the others.
        """
        self.plugins = []
        self.errors = []
        if not self.plugins_dir.is_dir():
            return
        for path in sorted(self.plugins_dir.glob("*.py")):
            if path.name == "__init__.py":
                continue
            try:
                plugin = self._load_file(path)
            except Exception as exc:  # noqa: BLE001 - a bad plugin must not stop the rest
                if isinstance(exc, PluginLoadError):
                    self.errors.append(exc)
                else:
                    self.errors.append(PluginLoadError(path, str(exc)))
                continue
            if plugin is not None:
                self.plugins.append(plugin)

    def _load_file(self, path: Path) -> Plugin:
        module_name = f"_agent_plugin_{uuid.uuid4().hex}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise PluginLoadError(path, "could not create an import spec")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        name = str(getattr(module, "PLUGIN_NAME", "")).strip() or path.stem
        version = str(getattr(module, "PLUGIN_VERSION", "")).strip() or "1.0.0"
        description = str(getattr(module, "PLUGIN_DESCRIPTION", "")).strip()
        raw_tools = getattr(module, "TOOLS", None)
        if not isinstance(raw_tools, list) or not raw_tools:
            raise PluginLoadError(path, "plugin defines no TOOLS list")
        tools = [self._parse_tool(entry, path, i) for i, entry in enumerate(raw_tools)]
        return Plugin(
            name=name,
            version=version,
            description=description,
            source=path,
            tools=tools,
        )

    @staticmethod
    def _parse_tool(entry: Any, path: Path, index: int) -> PluginTool:
        if not isinstance(entry, dict):
            raise PluginLoadError(path, f"TOOLS[{index}] must be a dict")
        tool_name = entry.get("name")
        function = entry.get("function")
        if not tool_name or not callable(function):
            raise PluginLoadError(path, f"TOOLS[{index}] needs 'name' and a callable 'function'")
        parameters = entry.get("parameters") or {}
        if not isinstance(parameters, dict):
            raise PluginLoadError(path, f"tool '{tool_name}' parameters must be a dict")
        return PluginTool(
            name=str(tool_name),
            description=str(entry.get("description") or ""),
            parameters=dict(parameters),
            function=function,
        )

    @property
    def tools(self) -> list[PluginTool]:
        """Every tool contributed by every loaded plugin, in load order."""
        return [tool for plugin in self.plugins for tool in plugin.tools]

    def find_tool(self, name: str) -> PluginTool | None:
        for tool in self.tools:
            if tool.name == name:
                return tool
        return None

    def has_tool(self, name: str) -> bool:
        return self.find_tool(name) is not None

    def call_tool(self, name: str, args: dict[str, Any] | None = None) -> str:
        """Validate ``args`` against the tool's spec and invoke it.

        Returns the rendered result text. Raises ``PluginToolError`` for an
        unknown tool, invalid/missing arguments, or an exception raised by
        the tool's function.
        """
        tool = self.find_tool(name)
        if tool is None:
            raise PluginToolError(f"Unknown plugin tool: {name}")
        kwargs = dict(args or {})
        for param_name, spec in tool.parameters.items():
            if param_name not in kwargs:
                if spec.get("required", True):
                    raise PluginToolError(
                        f"Missing required argument '{param_name}' for tool '{name}'"
                    )
                continue
            kwargs[param_name] = _coerce(kwargs[param_name], spec, param_name)
        try:
            result = tool.function(**kwargs)
        except PluginToolError:
            raise
        except Exception as exc:  # noqa: BLE001 - surface any tool failure to the agent
            raise PluginToolError(f"Plugin tool '{name}' raised: {exc}") from exc
        return _format_result(result)

    def to_prompt(self) -> str:
        """Format plugin tools for inclusion in the agent's system prompt."""
        if not self.tools:
            return ""
        lines = ["\n\nPlugin-provided tools:"]
        for tool in self.tools:
            params = ", ".join(
                f'"{name}": "{spec.get("type", "any")}"'
                for name, spec in tool.parameters.items()
            )
            lines.append(f"- {tool.name}: {{{params}}} - {tool.description}")
        return "\n".join(lines)
