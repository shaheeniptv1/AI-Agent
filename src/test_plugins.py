"""Tests for the Python plugin system (src/plugins.py) and agent integration."""

from pathlib import Path

import pytest

from src.plugins import (
    PluginLoadError,
    PluginManager,
    PluginToolError,
    default_plugins_dir,
)

VALID_PLUGIN = '''\
PLUGIN_NAME = "echo"
PLUGIN_VERSION = "2.1.0"
PLUGIN_DESCRIPTION = "Echo and greet tools."

def echo(text):
    return "You said: " + text

def add(a, b):
    return a + b

TOOLS = [
    {
        "name": "echo",
        "description": "Echo the given text back verbatim.",
        "parameters": {"text": {"type": "string", "description": "Text to echo."}},
        "function": echo,
    },
    {
        "name": "add",
        "description": "Add two numbers.",
        "parameters": {
            "a": {"type": "integer", "description": "First operand."},
            "b": {"type": "integer", "description": "Second operand."},
        },
        "function": add,
    },
]
'''


def write_plugin(tmp_path: Path, filename: str, content: str) -> Path:
    path = tmp_path / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_discovers_plugins_and_tools(tmp_path):
    write_plugin(tmp_path, "echo_plugin.py", VALID_PLUGIN)
    mgr = PluginManager(tmp_path)
    assert mgr.errors == []
    assert len(mgr.plugins) == 1
    plugin = mgr.plugins[0]
    assert plugin.name == "echo"
    assert plugin.version == "2.1.0"
    assert plugin.description == "Echo and greet tools."
    assert plugin.source == tmp_path / "echo_plugin.py"
    assert [t.name for t in plugin.tools] == ["echo", "add"]
    assert mgr.has_tool("echo")
    assert mgr.has_tool("add")
    assert not mgr.has_tool("nope")


def test_ignores_init_py_and_non_python_files(tmp_path):
    write_plugin(tmp_path, "__init__.py", "")
    write_plugin(tmp_path, "not_plugin.txt", "PLUGIN_NAME = 'x'")
    mgr = PluginManager(tmp_path)
    assert mgr.plugins == []


def test_empty_or_missing_dir_yields_no_plugins(tmp_path):
    assert PluginManager(tmp_path / "does_not_exist").plugins == []
    empty = tmp_path / "empty"
    empty.mkdir()
    assert PluginManager(empty).plugins == []


def test_broken_plugin_recorded_and_others_still_load(tmp_path):
    write_plugin(tmp_path, "broken.py", "raise RuntimeError('boom')")
    write_plugin(tmp_path, "ok.py", VALID_PLUGIN)
    mgr = PluginManager(tmp_path)
    assert len(mgr.plugins) == 1
    assert len(mgr.errors) == 1
    error = mgr.errors[0]
    assert error.source.endswith("broken.py")
    assert "boom" in str(error)
    assert mgr.has_tool("echo")


def test_plugin_without_tools_is_an_error(tmp_path):
    write_plugin(tmp_path, "no_tools.py", 'PLUGIN_NAME = "empty"\n')
    mgr = PluginManager(tmp_path)
    assert mgr.plugins == []
    assert len(mgr.errors) == 1


def test_tool_missing_function_is_an_error(tmp_path):
    write_plugin(
        tmp_path,
        "bad_tool.py",
        'PLUGIN_NAME = "bad"\nTOOLS = [{"name": "x", "description": "d"}]\n',
    )
    mgr = PluginManager(tmp_path)
    assert mgr.plugins == []
    assert len(mgr.errors) == 1


def test_non_dict_tool_entry_is_an_error(tmp_path):
    write_plugin(
        tmp_path,
        "bad_entry.py",
        'PLUGIN_NAME = "bad"\nTOOLS = ["not-a-dict"]\n',
    )
    mgr = PluginManager(tmp_path)
    assert mgr.plugins == []
    assert len(mgr.errors) == 1


def test_call_tool_returns_string_result(tmp_path):
    write_plugin(tmp_path, "echo_plugin.py", VALID_PLUGIN)
    mgr = PluginManager(tmp_path)
    assert mgr.call_tool("echo", {"text": "hi"}) == "You said: hi"


def test_call_tool_dict_result_becomes_json(tmp_path):
    write_plugin(
        tmp_path,
        "info.py",
        '''\
PLUGIN_NAME = "info"
def info():
    return {"name": "alice", "score": 1}
TOOLS = [{"name": "info", "description": "d", "function": info}]
''',
    )
    mgr = PluginManager(tmp_path)
    assert mgr.call_tool("info", {}) == '{"name": "alice", "score": 1}'


def test_call_tool_none_result_becomes_empty_string(tmp_path):
    write_plugin(
        tmp_path,
        "nothing.py",
        '''\
PLUGIN_NAME = "nothing"
def nothing():
    return None
TOOLS = [{"name": "nothing", "description": "d", "function": nothing}]
''',
    )
    mgr = PluginManager(tmp_path)
    assert mgr.call_tool("nothing", {}) == ""


def test_call_unknown_tool_raises(tmp_path):
    write_plugin(tmp_path, "echo_plugin.py", VALID_PLUGIN)
    mgr = PluginManager(tmp_path)
    with pytest.raises(PluginToolError):
        mgr.call_tool("nope", {})


def test_missing_required_argument_raises(tmp_path):
    write_plugin(tmp_path, "echo_plugin.py", VALID_PLUGIN)
    mgr = PluginManager(tmp_path)
    with pytest.raises(PluginToolError, match="Missing required argument 'text'"):
        mgr.call_tool("echo", {})


def test_optional_argument_may_be_omitted(tmp_path):
    write_plugin(
        tmp_path,
        "opt.py",
        '''\
PLUGIN_NAME = "opt"
def greet(name, suffix=""):
    return f"Hi {name}{suffix}"
TOOLS = [{
    "name": "greet",
    "description": "d",
    "parameters": {
        "name": {"type": "string"},
        "suffix": {"type": "string", "required": False},
    },
    "function": greet,
}]
''',
    )
    mgr = PluginManager(tmp_path)
    assert mgr.call_tool("greet", {"name": "bob"}) == "Hi bob"
    assert mgr.call_tool("greet", {"name": "bob", "suffix": "!"}) == "Hi bob!"


def test_arguments_are_type_coerced(tmp_path):
    write_plugin(tmp_path, "echo_plugin.py", VALID_PLUGIN)
    mgr = PluginManager(tmp_path)
    assert mgr.call_tool("add", {"a": "42", "b": 8}) == "50"


def test_invalid_type_raises(tmp_path):
    write_plugin(tmp_path, "echo_plugin.py", VALID_PLUGIN)
    mgr = PluginManager(tmp_path)
    with pytest.raises(PluginToolError, match="must be integer"):
        mgr.call_tool("add", {"a": "not-a-number", "b": 1})


def test_tool_exception_wrapped(tmp_path):
    write_plugin(
        tmp_path,
        "boom.py",
        '''\
PLUGIN_NAME = "boom"
def explode():
    raise ValueError("kapow")
TOOLS = [{"name": "explode", "description": "d", "function": explode}]
''',
    )
    mgr = PluginManager(tmp_path)
    with pytest.raises(PluginToolError, match="kapow"):
        mgr.call_tool("explode", {})


def test_extra_arguments_are_passed_through(tmp_path):
    write_plugin(
        tmp_path,
        "extra.py",
        '''\
PLUGIN_NAME = "extra"
def collect(**kwargs):
    return ",".join(sorted(kwargs))
TOOLS = [{"name": "collect", "description": "d", "function": collect}]
''',
    )
    mgr = PluginManager(tmp_path)
    assert mgr.call_tool("collect", {"z": 1, "a": 2}) == "a,z"


def test_to_prompt_lists_plugin_tools(tmp_path):
    write_plugin(tmp_path, "echo_plugin.py", VALID_PLUGIN)
    mgr = PluginManager(tmp_path)
    prompt = mgr.to_prompt()
    assert "Plugin-provided tools:" in prompt
    assert '- echo: {"text": "string"} - Echo the given text back verbatim.' in prompt
    assert '- add: {"a": "integer", "b": "integer"} - Add two numbers.' in prompt


def test_to_prompt_empty_without_tools(tmp_path):
    assert PluginManager(tmp_path).to_prompt() == ""


def test_reload_rescans_directory(tmp_path):
    write_plugin(tmp_path, "echo_plugin.py", VALID_PLUGIN)
    mgr = PluginManager(tmp_path)
    assert mgr.has_tool("echo")
    (tmp_path / "echo_plugin.py").unlink()
    write_plugin(
        tmp_path,
        "other.py",
        '''\
PLUGIN_NAME = "other"
def hi():
    return "hi"
TOOLS = [{"name": "hi", "description": "d", "function": hi}]
''',
    )
    mgr.load()
    assert not mgr.has_tool("echo")
    assert mgr.has_tool("hi")


def test_duplicate_tool_names_first_wins(tmp_path):
    write_plugin(tmp_path, "a.py", VALID_PLUGIN)
    write_plugin(
        tmp_path,
        "b.py",
        '''\
PLUGIN_NAME = "b"
def echo():
    return "from b"
TOOLS = [{"name": "echo", "description": "d", "function": echo}]
''',
    )
    mgr = PluginManager(tmp_path)
    assert mgr.call_tool("echo", {"text": "hi"}) == "You said: hi"


@pytest.mark.parametrize(
    "platform, env, expected",
    [
        ("win32", {"APPDATA": "C:\\\\Users\\\\me\\\\Roaming"}, Path("C:/Users/me/Roaming/ShaheenCodeingAgent/plugins")),
        ("darwin", {"HOME": "/Users/me"}, Path("/Users/me/Library/Application Support/ShaheenCodeingAgent/plugins")),
        ("linux", {"XDG_CONFIG_HOME": "/etc/xdg"}, Path("/etc/xdg/ShaheenCodeingAgent/plugins")),
        ("linux", {"HOME": "/home/me"}, Path("/home/me/.config/ShaheenCodeingAgent/plugins")),
    ],
)
def test_default_plugins_dir_follows_config_dir(
    monkeypatch, platform, env, expected
):
    monkeypatch.setattr("src.plugins.sys.platform", platform)
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert default_plugins_dir() == expected


# --- agent integration -----------------------------------------------------


class _FakeModel:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def create_chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        return self._responses.pop(0)


def _agent_with_plugins(tmp_path):
    from src.coding_agent import LocalCodingAgent

    workspace = tmp_path / "ws"
    workspace.mkdir()
    mgr = PluginManager(tmp_path / "plugins")
    return LocalCodingAgent(
        _FakeModel([]), str(workspace), plugin_manager=mgr, max_steps=2
    ), mgr


def test_agent_dispatch_runs_plugin_tool(tmp_path):
    write_plugin(tmp_path / "plugins", "echo_plugin.py", VALID_PLUGIN)
    agent, mgr = _agent_with_plugins(tmp_path)
    result = agent._execute_tool("echo", {"text": "hello"})
    assert result.ok
    assert result.output == "You said: hello"


def test_agent_dispatch_reports_plugin_failure(tmp_path):
    write_plugin(
        tmp_path / "plugins",
        "boom.py",
        '''\
PLUGIN_NAME = "boom"
def explode():
    raise ValueError("kapow")
TOOLS = [{"name": "explode", "description": "d", "function": explode}]
''',
    )
    agent, _ = _agent_with_plugins(tmp_path)
    result = agent._execute_tool("explode", {})
    assert not result.ok
    assert "kapow" in result.output


def test_agent_system_prompt_includes_plugin_tools(tmp_path):
    write_plugin(tmp_path / "plugins", "echo_plugin.py", VALID_PLUGIN)
    agent, _ = _agent_with_plugins(tmp_path)
    assert "- echo: {\"text\": \"string\"} - Echo the given text back verbatim." in agent._system_prompt


def test_agent_without_plugin_manager_ignores_plugin_names(tmp_path):
    from src.coding_agent import LocalCodingAgent

    workspace = tmp_path / "ws"
    workspace.mkdir()
    agent = LocalCodingAgent(_FakeModel([]), str(workspace), max_steps=2)
    assert agent.plugin_manager is None
    assert "Plugin-provided tools" not in agent._system_prompt
    result = agent._execute_tool("echo", {"text": "hi"})
    assert not result.ok


def test_agent_runs_plugin_tool_end_to_end(tmp_path):
    write_plugin(tmp_path / "plugins", "echo_plugin.py", VALID_PLUGIN)
    agent, _ = _agent_with_plugins(tmp_path)
    responses = [
        {"choices": [{"message": {"content": '{"tool": "echo", "arguments": {"text": "hi"}}'}}]},
        {"choices": [{"message": {"content": "Echoed back: You said: hi"}}]},
    ]
    agent.model = _FakeModel(responses)
    answer = agent.run("echo hello", on_step=lambda s: None)
    assert "You said: hi" in answer
