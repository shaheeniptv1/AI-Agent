"""Unit tests for pull request creation helpers (no git/network required)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from src.pr_creation import (
    create_pull_request,
    current_branch,
    default_branch,
    draft_body,
    parse_remote_url,
    remote_url,
)


class _FakeGitHub(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, payload: dict, status: int = 201):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path.endswith("/pulls"):
            if self.headers.get("Authorization") != "Bearer test-token":
                self._send({"message": "Bad credentials"}, status=401)
                return
            self._send(
                {
                    "html_url": "https://github.com/octo/demo/pull/12",
                    "number": 12,
                    "title": body.get("title", ""),
                }
            )
        else:
            self._send({"message": "not found"}, status=404)


@pytest.fixture
def fake_github():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeGitHub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_parse_remote_url_https():
    assert parse_remote_url("https://github.com/octo/demo.git") == ("octo", "demo")
    assert parse_remote_url("https://github.com/octo/demo") == ("octo", "demo")


def test_parse_remote_url_ssh():
    assert parse_remote_url("git@github.com:octo/demo.git") == ("octo", "demo")
    assert parse_remote_url("ssh://git@github.com/octo/demo.git") == ("octo", "demo")


def test_parse_remote_url_rejects_non_github():
    assert parse_remote_url("https://gitlab.com/octo/demo.git") is None
    assert parse_remote_url("") is None


def test_remote_and_branch_helpers(monkeypatch, tmp_path):
    def _fake_git(*args, **kwargs):
        class _Result:
            returncode = 0
            stdout = ""

        result = _Result()
        command = list(args[0])[1:]
        if command == ["remote", "get-url", "origin"]:
            result.stdout = "https://github.com/octo/demo.git"
        elif command == ["rev-parse", "--abbrev-ref", "HEAD"]:
            result.stdout = "feature-x"
        elif command == ["remote", "show", "origin"]:
            result.stdout = "* remote origin\n  Fetch URL: x\n  HEAD branch: develop\n"
        return result

    monkeypatch.setattr("src.pr_creation.subprocess.run", _fake_git)
    assert remote_url(tmp_path) == "https://github.com/octo/demo.git"
    assert current_branch(tmp_path) == "feature-x"
    assert default_branch(tmp_path) == "develop"


def test_current_branch_detached(monkeypatch, tmp_path):
    def _fake_git(*args, **kwargs):
        class _Result:
            returncode = 0
            stdout = "HEAD"

        return _Result()

    monkeypatch.setattr("src.pr_creation.subprocess.run", _fake_git)
    assert current_branch(tmp_path) is None


def test_default_branch_falls_back_to_main(monkeypatch, tmp_path):
    def _fail(*args, **kwargs):
        class _Result:
            returncode = 128
            stdout = "fatal: not a git repository"

        return _Result()

    monkeypatch.setattr("src.pr_creation.subprocess.run", _fail)
    assert default_branch(tmp_path) == "main"


def test_draft_body_from_messages_and_commits(monkeypatch, tmp_path):
    calls = []

    def _fake_git(*args, **kwargs):
        class _Result:
            returncode = 0
            stdout = ""

        result = _Result()
        command = list(args[0])[1:]
        calls.append(command)
        if command[:2] == ["log", "--oneline"]:
            result.stdout = "abc1234 add feature\nbcd2345 fix typo\n"
        elif command[:2] == ["diff", "--stat"]:
            result.stdout = " src/foo.py | 5 +++++\n 1 file changed\n"
        return result

    monkeypatch.setattr("src.pr_creation.subprocess.run", _fake_git)
    body = draft_body(tmp_path, messages=["Add a parser", "Fix the crash"])
    assert "## What was requested" in body
    assert "Add a parser" in body
    assert "abc1234 add feature" in body
    assert "## Diff" in body
    assert any(c[:2] == ["diff", "--stat"] for c in calls)


def test_create_pull_request_success(fake_github):
    result = create_pull_request(
        "octo",
        "demo",
        "Add parser",
        "Body here",
        "feature-x",
        "main",
        api_base=fake_github,
        token="test-token",
    )
    assert result["number"] == 12
    assert result["url"] == "https://github.com/octo/demo/pull/12"
    assert result["title"] == "Add parser"


def test_create_pull_request_requires_token(fake_github):
    with pytest.raises(ValueError, match="GITHUB_TOKEN"):
        create_pull_request(
            "octo", "demo", "T", "B", "f", "main", api_base=fake_github, token=""
        )


def test_create_pull_request_requires_title(fake_github):
    with pytest.raises(ValueError, match="title"):
        create_pull_request(
            "octo", "demo", "", "B", "f", "main", api_base=fake_github, token="t"
        )


def test_create_pull_request_api_error(fake_github):
    with pytest.raises(RuntimeError, match="GitHub API 401"):
        create_pull_request(
            "octo",
            "demo",
            "T",
            "B",
            "f",
            "main",
            api_base=fake_github,
            token="wrong",
        )
