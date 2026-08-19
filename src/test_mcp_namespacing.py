"""Tests for MCP tool namespacing (server.tool dispatch)."""

import tempfile
from pathlib import Path

from src.coding_agent import LocalCodingAgent
from src.mcp_client import MCPClient


def _client(tool_map: dict) -> MCPClient:
    client = MCPClient(config_path=str(Path(tempfile.mkdtemp()) / "cfg.json"))
    client._tools_cache = tool_map
    return client


def test_split_bare_name():
    client = _client({"fs": [{"name": "fs_list"}]})
    assert client.split_tool_name("fs_list") == (None, "fs_list")


def test_split_namespaced_name():
    client = _client({"fs": [{"name": "fs_list"}]})
    assert client.split_tool_name("fs.fs_list") == ("fs", "fs_list")


def test_split_unknown_prefix_is_bare():
    client = _client({"fs": [{"name": "fs_list"}]})
    assert client.split_tool_name("other.fs_list") == (None, "other.fs_list")


def test_split_longest_server_prefix_wins():
    client = _client({"a": [], "a.b": []})
    assert client.split_tool_name("a.b.c") == ("a.b", "c")
    assert client.split_tool_name("a.x") == ("a", "x")


def test_split_dotted_edges():
    client = _client({"fs": []})
    assert client.split_tool_name(".fs_list") == (None, ".fs_list")
    assert client.split_tool_name("fs_list.") == (None, "fs_list.")


def test_find_server_namespaced_beats_collision():
    client = _client(
        {
            "srv1": [{"name": "shared"}],
            "srv2": [{"name": "shared"}, {"name": "unique"}],
        }
    )
    assert client.find_server_for_tool("srv2.shared") == "srv2"
    assert client.find_server_for_tool("srv1.shared") == "srv1"


def test_find_server_bare_first_match():
    client = _client(
        {
            "srv1": [{"name": "shared"}],
            "srv2": [{"name": "shared"}],
        }
    )
    # Bare names keep the legacy first-match behaviour.
    assert client.find_server_for_tool("shared") == "srv1"
    assert client.find_server_for_tool("unique") is None


def test_get_tools_for_prompt_is_namespaced():
    client = _client({"srv1": [{"name": "read_file", "description": "d"}]})
    prompt = client.get_tools_for_prompt()
    assert "srv1.read_file" in prompt
    assert "server.tool_name" in prompt


class RecordingMCPClient(MCPClient):
    def __init__(self, tool_map: dict):
        super().__init__(config_path=str(Path(tempfile.mkdtemp()) / "cfg.json"))
        self._tools_cache = tool_map
        self.calls: list[tuple[str, str, dict]] = []

    def call_tool_sync(self, server_name, tool_name, arguments):
        self.calls.append((server_name, tool_name, arguments))
        return {"ok": True, "text": f"{server_name}.{tool_name}"}


def test_agent_dispatches_namespaced_mcp_tool(tmp_path):
    client = RecordingMCPClient(
        {
            "srv1": [{"name": "read_file", "description": "d"}],
            "srv2": [
                {"name": "read_file", "description": "d"},
                {"name": "write_file", "description": "d"},
            ],
        }
    )
    agent = LocalCodingAgent(None, tmp_path, mcp_client=client)
    result = agent._execute_mcp_tool("srv2.read_file", {"path": "a.txt"})
    assert result.ok
    assert client.calls == [("srv2", "read_file", {"path": "a.txt"})]


def test_agent_dispatches_bare_mcp_tool(tmp_path):
    client = RecordingMCPClient(
        {
            "srv1": [{"name": "read_file", "description": "d"}],
            "srv2": [{"name": "write_file", "description": "d"}],
        }
    )
    agent = LocalCodingAgent(None, tmp_path, mcp_client=client)
    result = agent._execute_mcp_tool("write_file", {"path": "b.txt", "content": "x"})
    assert result.ok
    assert client.calls == [("srv2", "write_file", {"path": "b.txt", "content": "x"})]


def test_agent_unknown_mcp_tool(tmp_path):
    client = RecordingMCPClient({"srv1": [{"name": "read_file", "description": "d"}]})
    agent = LocalCodingAgent(None, tmp_path, mcp_client=client)
    result = agent._execute_mcp_tool("no_such_tool", {})
    assert not result.ok
    assert "Unknown MCP tool" in result.output
    assert client.calls == []
