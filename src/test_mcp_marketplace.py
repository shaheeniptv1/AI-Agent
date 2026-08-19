"""Tests for the MCP marketplace registry and config helpers."""

import json

import pytest

from src.mcp_marketplace import (
    CURATED,
    fetch_remote_registry,
    install_to_config,
    installed_names,
    load_registry,
)


def test_curated_registry_entries_are_wellformed():
    entries = load_registry()
    assert len(entries) == len(CURATED)
    names = set()
    for entry in entries:
        assert entry["name"] and entry["title"] and entry["command"]
        assert isinstance(entry["args"], list) and entry["args"]
        assert entry["home"].startswith("http")
        names.add(entry["name"])
    assert "memory" in names
    assert "time" in names
    assert len(names) == len(entries)


def test_install_to_config_adds_server(tmp_path):
    cfg = tmp_path / "mcp_servers.json"
    cfg.write_text(json.dumps({"servers": {}}), encoding="utf-8")
    ok = install_to_config(cfg, "time", {"command": "uvx", "args": ["mcp-server-time"], "env": {}})
    assert ok is True
    data = json.loads(cfg.read_text(encoding="utf-8"))
    assert data["servers"]["time"]["command"] == "uvx"
    assert installed_names(cfg) == ["time"]


def test_install_to_config_creates_file_when_missing(tmp_path):
    cfg = tmp_path / "missing.json"
    ok = install_to_config(cfg, "memory", {"command": "npx", "args": [], "env": {}})
    assert ok is True
    data = json.loads(cfg.read_text(encoding="utf-8"))
    assert "memory" in data["servers"]


def test_install_refuses_overwrite_by_default(tmp_path):
    cfg = tmp_path / "mcp_servers.json"
    cfg.write_text(
        json.dumps({"servers": {"time": {"command": "custom"}}}), encoding="utf-8"
    )
    ok = install_to_config(cfg, "time", {"command": "uvx", "args": [], "env": {}})
    assert ok is False
    data = json.loads(cfg.read_text(encoding="utf-8"))
    assert data["servers"]["time"]["command"] == "custom"


def test_install_overwrite_flag_replaces(tmp_path):
    cfg = tmp_path / "mcp_servers.json"
    cfg.write_text(
        json.dumps({"servers": {"time": {"command": "custom"}}}), encoding="utf-8"
    )
    ok = install_to_config(
        cfg, "time", {"command": "uvx", "args": [], "env": {}}, overwrite=True
    )
    assert ok is True
    data = json.loads(cfg.read_text(encoding="utf-8"))
    assert data["servers"]["time"]["command"] == "uvx"


def test_installed_names_tolerates_missing_file(tmp_path):
    assert installed_names(tmp_path / "nope.json") == []


def test_installed_names_tolerates_bad_json(tmp_path):
    cfg = tmp_path / "bad.json"
    cfg.write_text("{ not json", encoding="utf-8")
    assert installed_names(cfg) == []


def test_fetch_remote_registry_against_local_server():
    import threading

    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    payload = {
        "demo": {
            "command": "uvx",
            "args": ["mcp-server-demo"],
            "title": "Demo",
            "description": "A demo server",
            "env": {"DEMO_KEY": ""},
            "homepage": "https://example.com/demo",
        }
    }

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/"
        entries = fetch_remote_registry(timeout=5.0, url=url)
    finally:
        server.shutdown()
        server.server_close()

    assert any(e["name"] == "demo" for e in entries)
    demo = next(e for e in entries if e["name"] == "demo")
    assert demo["command"] == "uvx"
    assert demo["env_hint"] == ["DEMO_KEY"]
    assert demo["home"] == "https://example.com/demo"


def test_fetch_remote_registry_fails_without_httpx(monkeypatch):
    monkeypatch.setattr("src.mcp_marketplace.httpx", None)
    with pytest.raises(RuntimeError, match="httpx"):
        fetch_remote_registry()
