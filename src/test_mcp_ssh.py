"""Unit tests for the built-in SSH MCP server handlers.

The handlers run through ``_run_ssh_async``, which offloads the blocking
``ssh`` subprocess to the loop's default executor so it can never wedge the
MCP stdio transport on a Windows ``SelectorEventLoop``. ``_run_ssh`` itself
is patched here so the tests run without a live SSH host.
"""

import asyncio
import subprocess
import threading
from types import SimpleNamespace

import pytest

import src.mcp_servers.ssh_server as ssh


def _fake(result: subprocess.CompletedProcess[str]):
    def fake(*args, **kwargs):
        return result

    return fake


def _ok(stdout: str, stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(["ssh"], 0, stdout, stderr)


def _text(res) -> str:
    return " ".join(b.text for b in res.content if getattr(b, "type", "") == "text")


def _run(coro):
    loop = asyncio.SelectorEventLoop()
    try:
        return loop.run_until_complete(asyncio.wait_for(coro, timeout=30))
    finally:
        loop.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def test_shq_quotes_embedded_quotes():
    assert ssh._shq("simple") == "'simple'"
    assert ssh._shq("it's") == "'it'\\''s'"


def test_run_ssh_async_offloads_to_executor(monkeypatch):
    """The sync ``_run_ssh`` must execute on the executor thread, not the loop."""
    seen_thread = threading.get_ident()

    def fake(*args, **kwargs):
        nonlocal seen_thread
        seen_thread = threading.get_ident()
        return _ok("ran off-loop")

    monkeypatch.setattr(ssh, "_run_ssh", fake)
    result = _run(ssh._run_ssh_async("echo", "hi", timeout=7, input_data="x"))
    assert result.stdout == "ran off-loop"
    assert seen_thread != threading.get_ident()


def test_run_ssh_async_passes_args_and_keywords(monkeypatch):
    captured = {}

    def fake(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return _ok("out")

    monkeypatch.setattr(ssh, "_run_ssh", fake)
    _run(ssh._run_ssh_async("ls", "-1", "'/tmp'", timeout=15, input_data="content"))
    assert captured["args"] == ("ls", "-1", "'/tmp'")
    assert captured["kwargs"] == {"timeout": 15, "input_data": "content"}


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

def test_ssh_list_files(monkeypatch):
    calls = []
    monkeypatch.setattr(
        ssh,
        "_run_ssh",
        _fake(_ok("a.txt\nb.txt\n")),
    )
    # Capture the calls by wrapping after patch.
    real = ssh._run_ssh
    def wrapper(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)
    monkeypatch.setattr(ssh, "_run_ssh", wrapper)

    res = _run(ssh._ssh_list_files({"path": "sub"}))
    assert not res.is_error
    assert "a.txt" in _text(res)
    assert ("ls", "-1", "'/sub'") in [c[0] for c in calls]


def test_ssh_list_files_empty(monkeypatch):
    monkeypatch.setattr(ssh, "_run_ssh", _fake(_ok("")))
    res = _run(ssh._ssh_list_files({}))
    assert not res.is_error
    assert "(empty)" in _text(res)


def test_ssh_list_files_error(monkeypatch):
    monkeypatch.setattr(
        ssh, "_run_ssh", _fake(subprocess.CompletedProcess(["ssh"], 1, "", "boom"))
    )
    res = _run(ssh._ssh_list_files({}))
    assert res.is_error
    assert "boom" in _text(res)


def test_ssh_read_file(monkeypatch):
    monkeypatch.setattr(ssh, "_run_ssh", _fake(_ok("hello\n")))
    res = _run(ssh._ssh_read_file({"path": "f.txt"}))
    assert not res.is_error
    assert "hello" in _text(res)


def test_ssh_read_file_requires_path(monkeypatch):
    res = _run(ssh._ssh_read_file({}))
    assert res.is_error
    assert "path is required" in _text(res)


def test_ssh_write_file_sends_content_over_stdin(monkeypatch):
    calls = []
    monkeypatch.setattr(ssh, "_run_ssh", _fake(_ok("")))
    real = ssh._run_ssh
    def wrapper(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)
    monkeypatch.setattr(ssh, "_run_ssh", wrapper)

    res = _run(ssh._ssh_write_file({"path": "dir/f.txt", "content": "hi\n"}))
    assert not res.is_error
    assert "Wrote 3 characters" in _text(res)
    # Two calls: mkdir -p then cat > file with the content on stdin.
    assert ("mkdir", "-p", "'/dir'") in [c[0] for c in calls]
    assert ("cat", ">", "'/dir/f.txt'") in [c[0] for c in calls]
    assert calls[-1][1] == {"timeout": 15, "input_data": "hi\n"}


def test_ssh_mkdir(monkeypatch):
    monkeypatch.setattr(ssh, "_run_ssh", _fake(_ok("")))
    res = _run(ssh._ssh_mkdir({"path": "newdir"}))
    assert not res.is_error
    assert "Created directory newdir" in _text(res)


def test_ssh_rm(monkeypatch):
    monkeypatch.setattr(ssh, "_run_ssh", _fake(_ok("")))
    res = _run(ssh._ssh_rm({"path": "gone.txt"}))
    assert not res.is_error
    assert "Removed gone.txt" in _text(res)


def test_ssh_execute(monkeypatch):
    monkeypatch.setattr(ssh, "_run_ssh", _fake(_ok("out", "err")))
    res = _run(ssh._ssh_execute({"command": "make test"}))
    assert not res.is_error
    assert "out" in _text(res)
    assert "err" in _text(res)


def test_ssh_execute_requires_command():
    res = _run(ssh._ssh_execute({}))
    assert res.is_error
    assert "command is required" in _text(res)


def test_ssh_execute_nonzero_marks_error(monkeypatch):
    monkeypatch.setattr(
        ssh, "_run_ssh", _fake(subprocess.CompletedProcess(["ssh"], 2, "bad", ""))
    )
    res = _run(ssh._ssh_execute({"command": "false"}))
    assert res.is_error
    assert "bad" in _text(res)


# ---------------------------------------------------------------------------
# Path confinement
# ---------------------------------------------------------------------------

def test_confinement_rejects_escape(monkeypatch, tmp_path):
    ssh.SSH_ROOT = tmp_path.as_posix()
    try:
        with pytest.raises(ValueError, match="escapes remote root"):
            ssh._confine("../evil")
    finally:
        ssh.SSH_ROOT = "/"


def test_confinement_allows_nested(monkeypatch, tmp_path):
    ssh.SSH_ROOT = tmp_path.as_posix()
    try:
        assert ssh._confine("sub/f.txt") == (tmp_path / "sub" / "f.txt").as_posix()
    finally:
        ssh.SSH_ROOT = "/"


def test_confinement_escape_via_handler(monkeypatch):
    ssh.SSH_ROOT = "/srv/workspace"
    try:
        monkeypatch.setattr(ssh, "_run_ssh", _fake(_ok("")))
        params = SimpleNamespace(name="ssh_list", arguments={"path": "../outside"})
        res = _run(ssh._call_tool(None, params))
        assert res.is_error
        assert "escapes remote root" in _text(res)
    finally:
        ssh.SSH_ROOT = "/"
