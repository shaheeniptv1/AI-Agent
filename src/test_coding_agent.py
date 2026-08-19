import json
import subprocess
import sys

from pathlib import Path

import pytest

from src.coding_agent import (
    LocalCodingAgent,
    WorkspaceTools,
    make_diff,
    parse_tool_call,
)
from src.memory import WorkspaceMemory
from src.policy import PolicyEngine
from src.project_profile import ProjectProfile


def test_parse_tool_call():
    assert parse_tool_call('{"tool":"read_file","arguments":{"path":"a.py"}}') == (
        "read_file",
        {"path": "a.py"},
    )
    assert parse_tool_call("ordinary response") is None


def test_workspace_tools_confine_paths(tmp_path: Path):
    tools = WorkspaceTools(tmp_path)
    assert tools.write_file("src/a.py", "print('ok')").ok
    assert tools.read_file("src/a.py").output == "print('ok')"
    assert not tools.read_file("../outside.txt").ok


def test_replace_in_file(tmp_path: Path):
    tools = WorkspaceTools(tmp_path)
    tools.write_file("a.txt", "old old")
    result = tools.replace_in_file("a.txt", "old", "new")
    assert result.ok
    assert tools.read_file("a.txt").output == "new new"


def test_replace_in_file_rejects_empty_old(tmp_path: Path):
    """An empty 'old' would make str.replace insert text between every char."""
    tools = WorkspaceTools(tmp_path)
    tools.write_file("a.txt", "keep this intact")
    result = tools.replace_in_file("a.txt", "", "INJECTED")
    assert not result.ok
    # The original content must be untouched.
    assert tools.read_file("a.txt").output == "keep this intact"


class FakeModel:
    def __init__(self):
        self.calls = 0

    def create_chat_completion(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            content = '{"tool":"write_file","arguments":{"path":"hello.py","content":"print(42)"}}'
        else:
            content = "Created hello.py."
        return {"choices": [{"message": {"content": content}}]}


class EmptyModel:
    """Model that returns blank content, as a degenerate quant can."""

    def create_chat_completion(self, **kwargs):
        return {"choices": [{"message": {"content": "   "}}]}


def test_agent_reports_empty_model_response(tmp_path: Path):
    agent = LocalCodingAgent(EmptyModel(), tmp_path)
    answer = agent.run("hi")
    assert "empty response" in answer
    assert "Task completed." not in answer


class FailingCloudModel:
    """Cloud-style model that records the real failure on last_error."""

    def __init__(self):
        self.last_error = RuntimeError("Cloud request failed: Connection timed out")
        self.calls = 0

    def create_chat_completion(self, **kwargs):
        self.calls += 1
        raise self.last_error


def test_agent_surfaces_recorded_cloud_error(tmp_path: Path):
    """A cloud failure must surface the real error, not the generic
    empty-response message."""
    model = FailingCloudModel()
    agent = LocalCodingAgent(model, tmp_path)
    with pytest.raises(RuntimeError, match="Connection timed out"):
        agent.run("hi")
    # Both the streaming attempt and its non-streaming fallback fail.
    assert model.calls >= 1


def test_agent_executes_tool(tmp_path: Path):
    agent = LocalCodingAgent(FakeModel(), tmp_path)
    answer = agent.run("Create hello.py")
    assert answer == "Created hello.py."
    assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "print(42)"


def test_make_diff_shows_changes():
    diff = make_diff("a.py", "print(1)", "print(2)")
    assert "-print(1)" in diff
    assert "+print(2)" in diff
    assert "a.py" in diff


def test_preview_write_does_not_modify(tmp_path: Path):
    tools = WorkspaceTools(tmp_path)
    tools.write_file("a.txt", "hello")
    preview = tools.preview_write("a.txt", "goodbye")
    assert "+goodbye" in preview
    assert "-hello" in preview
    assert tools.read_file("a.txt").output == "hello"


class RejectingModel:
    def __init__(self):
        self.calls = 0

    def create_chat_completion(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            content = '{"tool":"write_file","arguments":{"path":"hello.py","content":"print(42)"}}'
        else:
            content = "Understood, will not write."
        return {"choices": [{"message": {"content": content}}]}


def test_change_approver_rejects(tmp_path: Path):
    seen: list[str] = []
    agent = LocalCodingAgent(
        RejectingModel(),
        tmp_path,
        change_approver=lambda diff: seen.append(diff) or False,  # type: ignore[func-returns-value]
    )
    answer = agent.run("Create hello.py")
    assert not (tmp_path / "hello.py").exists()
    assert answer == "Understood, will not write."
    assert seen and "hello.py" in seen[0]


class ApprovingModel:
    def __init__(self):
        self.calls = 0

    def create_chat_completion(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            content = '{"tool":"replace_in_file","arguments":{"path":"a.txt","old":"x","new":"y"}}'
        else:
            content = "Updated a.txt."
        return {"choices": [{"message": {"content": content}}]}


def test_change_approver_approves(tmp_path: Path):
    tools = WorkspaceTools(tmp_path)
    tools.write_file("a.txt", "x")
    agent = LocalCodingAgent(
        ApprovingModel(), tmp_path, change_approver=lambda diff: True
    )
    answer = agent.run("Edit a.txt")
    assert answer == "Updated a.txt."
    assert tools.read_file("a.txt").output == "y"


def test_run_command_executes_argument_list(tmp_path: Path):
    tools = WorkspaceTools(tmp_path)
    tools.write_file("hello.py", "print('hi')")
    result = tools.run_command(f'"{sys.executable}" hello.py')
    assert result.ok
    assert "hi" in result.output


def test_run_command_reports_failure(tmp_path: Path):
    tools = WorkspaceTools(tmp_path)
    result = tools.run_command(f'"{sys.executable}" does_not_exist.py')
    assert not result.ok
    assert "Exit code" in result.output


def test_run_command_empty():
    tools = WorkspaceTools(".")
    result = tools.run_command("")
    assert not result.ok


def test_search_files_tool(tmp_path: Path):
    tools = WorkspaceTools(tmp_path)
    tools.write_file("src/app/main.py", "def main(): pass")
    tools.write_file("src/app/utils.py", "def util(): pass")
    tools.write_file("README.md", "docs")

    result = tools.search_files("utils")
    assert result.ok
    assert "src/app/utils.py" in result.output

    globbed = tools.search_files("src/**/*.py")
    assert globbed.ok
    assert "src/app/main.py" in globbed.output
    assert "src/app/utils.py" in globbed.output

    empty = tools.search_files("")
    assert not empty.ok
    assert "query" in empty.output


def test_grep_files_tool(tmp_path: Path):
    tools = WorkspaceTools(tmp_path)
    tools.write_file("app.py", "def main():\n    return 42\n")
    tools.write_file("notes.txt", "def main is not code here\n")

    result = tools.grep_files("def main")
    assert result.ok
    assert "app.py:1" in result.output
    assert "notes.txt:1" in result.output

    invalid = tools.grep_files("[")
    assert not invalid.ok
    assert "Invalid regular expression" in invalid.output


def test_shared_file_index_reused(tmp_path: Path):
    from src.file_index import FileIndex

    tools = WorkspaceTools(tmp_path)
    tools.write_file("src/a.py", "alpha = 1")
    tools.write_file("src/b.py", "beta = 2")

    shared = FileIndex(tmp_path)
    assert shared.build() == 2

    cached = WorkspaceTools(tmp_path, file_index=shared)
    assert cached._file_index is shared
    listing = cached.list_files("src")
    assert "src/a.py" in listing.output

    foreign = WorkspaceTools(tmp_path, file_index=FileIndex(tmp_path.parent))
    assert foreign._file_index is not shared


def test_run_command_splits_quoted_args(tmp_path: Path):
    tools = WorkspaceTools(tmp_path)
    script = "import sys; print(sys.argv[1])"
    result = tools.run_command(f'"{sys.executable}" -c "{script}" "hello world"')
    assert result.ok
    assert "hello world" in result.output


def test_run_command_preserves_windows_backslash_paths(tmp_path: Path):
    """On Windows, backslashes in paths must survive tokenization.

    A naive posix split turns C:\\foo into C:foo (backslash as escape), breaking
    native commands. This test is only meaningful on Windows but harmless
    elsewhere (it just checks the argument round-trips through argv).
    """
    tools = WorkspaceTools(tmp_path)
    script = "import sys; print(sys.argv[1])"
    winpath = "C:\\temp\\my folder\\input.txt"
    result = tools.run_command(f'"{sys.executable}" -c "{script}" "{winpath}"')
    assert result.ok
    assert winpath in result.output


class RetryModel:
    def __init__(self):
        self.calls = 0

    def create_chat_completion(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            content = '{"tool":"read_file","arguments":{"path":"missing.py"}}'
        elif self.calls == 2:
            content = (
                '{"tool":"write_file","arguments":{"path":"fixed.py","content":"ok"}}'
            )
        else:
            content = "Fixed it."
        return {"choices": [{"message": {"content": content}}]}


def test_self_correct_retries_failed_tool(tmp_path: Path):
    model = RetryModel()
    agent = LocalCodingAgent(model, tmp_path)
    answer = agent.run("Create fixed.py")
    assert (tmp_path / "fixed.py").read_text(encoding="utf-8") == "ok"
    assert answer == "Fixed it."
    assert model.calls == 3


class AlwaysFailModel:
    def __init__(self):
        self.calls = 0

    def create_chat_completion(self, **kwargs):
        self.calls += 1
        return {
            "choices": [
                {
                    "message": {
                        "content": '{"tool":"read_file","arguments":{"path":"nope.py"}}'
                    }
                }
            ]
        }


def test_self_correct_disabled_no_retry(tmp_path: Path):
    model = AlwaysFailModel()
    agent = LocalCodingAgent(model, tmp_path, max_steps=1, self_correct=False)
    answer = agent.run("read nope.py")
    assert model.calls == 1
    assert answer == "Max steps reached without completion."


def test_self_correct_honors_max_retries(tmp_path: Path):
    model = AlwaysFailModel()
    agent = LocalCodingAgent(model, tmp_path, max_steps=1, max_retries=2)
    answer = agent.run("read nope.py")
    assert model.calls == 3
    assert answer == "Max steps reached without completion."


def test_on_tool_attempt_reports_retries(tmp_path: Path):
    model = AlwaysFailModel()
    agent = LocalCodingAgent(model, tmp_path, max_steps=1, max_retries=2)
    attempts: list[tuple[str, dict, bool, int]] = []
    agent.run(
        "read nope.py",
        on_tool_attempt=lambda name, args, result, index: attempts.append(
            (name, dict(args), result.ok, index)
        ),
    )
    assert attempts == [
        ("read_file", {"path": "nope.py"}, False, 0),
        ("read_file", {"path": "nope.py"}, False, 1),
        ("read_file", {"path": "nope.py"}, False, 2),
    ]


def test_self_correct_exponential_backoff(tmp_path: Path, monkeypatch):
    delays: list[float] = []
    monkeypatch.setattr(
        "src.coding_agent.time.sleep", lambda seconds: delays.append(seconds)
    )
    model = AlwaysFailModel()
    agent = LocalCodingAgent(
        model, tmp_path, max_steps=1, max_retries=2, retry_delay=1.0
    )
    agent.run("read nope.py")
    assert delays == [1.0, 2.0]


class ContextAwareModel:
    def __init__(self):
        self.calls = 0
        self.task_calls = 0
        self.seen_messages: list[list[dict[str, str]]] = []

    def create_chat_completion(self, **kwargs):
        self.calls += 1
        self.seen_messages.append(kwargs["messages"])
        for m in reversed(kwargs["messages"]):
            if m.get("role") == "user" and m.get("content", "").startswith(
                "Summarize the following"
            ):
                return {"choices": [{"message": {"content": "SUMMARIZED HISTORY"}}]}
        self.task_calls += 1
        if self.task_calls == 1:
            content = '{"tool":"write_file","arguments":{"path":"hello.py","content":"print(42)"}}'
        else:
            content = "Created hello.py."
        return {"choices": [{"message": {"content": content}}]}


def _has_summary(messages: list[dict[str, str]]) -> bool:
    return any(
        m.get("role") == "user"
        and m.get("content", "").startswith("(Summary of earlier conversation)")
        for m in messages
    )


def test_context_window_summarizes_when_near_limit(tmp_path: Path):
    history = [
        {"role": "user", "content": f"Q{i} " + "x" * 400}
        if i % 2 == 0
        else {"role": "assistant", "content": "A " + "y" * 400}
        for i in range(20)
    ]
    model = ContextAwareModel()
    agent = LocalCodingAgent(model, tmp_path, context_window=2000)
    answer = agent.run("Create hello.py", history=history)
    assert answer == "Created hello.py."
    assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "print(42)"
    assert any(_has_summary(msgs) for msgs in model.seen_messages)
    for msgs in model.seen_messages:
        estimated = sum(max(1, len(m.get("content", "")) // 4) for m in msgs)
        assert estimated <= 2000


def test_context_window_no_summary_when_within_budget(tmp_path: Path):
    model = ContextAwareModel()
    agent = LocalCodingAgent(model, tmp_path, context_window=2000)
    answer = agent.run("Create hello.py")
    assert answer == "Created hello.py."
    assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "print(42)"
    assert not any(_has_summary(msgs) for msgs in model.seen_messages)
    assert model.task_calls == 2


def test_read_file_large_file_chunked(tmp_path: Path):
    tools = WorkspaceTools(tmp_path)
    big = tmp_path / "big.txt"
    big.write_text("\n".join(f"line {i:07d}" for i in range(110_000)), encoding="utf-8")
    assert big.stat().st_size > 1_000_000

    first = tools.read_file("big.txt")
    assert first.ok
    assert "(Large file:" in first.output
    assert "Showing lines 1-" in first.output
    assert first.output.count("\n") <= 500

    chunk = tools.read_file("big.txt", start_line=100_000, line_count=3)
    assert chunk.ok
    assert "(Showing lines 100000-100002" in chunk.output
    assert "line 0099999" in chunk.output and "line 0100001" in chunk.output

    beyond = tools.read_file("big.txt", start_line=500_000)
    assert beyond.ok
    assert "only" in beyond.output


def test_read_file_line_range_small_file(tmp_path: Path):
    tools = WorkspaceTools(tmp_path)
    tools.write_file("s.txt", "a\nb\nc\nd\ne")
    chunk = tools.read_file("s.txt", start_line=2, line_count=2)
    assert chunk.ok
    assert chunk.output.startswith("(Showing lines 2-3 of 5)")
    assert "b" in chunk.output and "c" in chunk.output
    assert tools.read_file("s.txt").output == "a\nb\nc\nd\ne"


def test_binary_file_detection(tmp_path: Path):
    tools = WorkspaceTools(tmp_path)
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01\x02\xffdata")

    result = tools.read_file("blob.bin")
    assert not result.ok
    assert "Binary file" in result.output

    assert tools.read_raw_text("blob.bin") == ""

    replaced = tools.replace_in_file("blob.bin", "data", "other")
    assert not replaced.ok
    assert "Binary file" in replaced.output


def test_binary_file_marked_in_listing(tmp_path: Path):
    tools = WorkspaceTools(tmp_path)
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01\x02")
    tools.write_file("note.txt", "plain text")

    listing = tools.list_files(".")
    assert "blob.bin [binary]" in listing.output
    assert "note.txt" in listing.output
    assert "note.txt [binary]" not in listing.output


def test_find_tests_name_based(tmp_path: Path):
    tools = WorkspaceTools(tmp_path)
    tools.write_file("src/widget.py", "def widget(): pass")
    tools.write_file("src/test_widget.py", "def test_widget(): pass")
    result = tools.find_tests("src/widget.py")
    assert result.ok
    assert "src/test_widget.py" in result.output


def test_find_tests_tests_dir(tmp_path: Path):
    tools = WorkspaceTools(tmp_path)
    tools.write_file("lib/mod.py", "def f(): pass")
    tools.write_file("tests/test_mod.py", "def test_f(): pass")
    result = tools.find_tests("lib/mod.py")
    assert result.ok
    assert "tests/test_mod.py" in result.output


def test_find_tests_import_based(tmp_path: Path):
    tools = WorkspaceTools(tmp_path)
    tools.write_file("src/coding_agent.py", "class LocalCodingAgent: pass")
    tools.write_file(
        "tests/test_api.py", "from src.coding_agent import LocalCodingAgent"
    )
    result = tools.find_tests("src/coding_agent.py")
    assert result.ok
    assert "tests/test_api.py" in result.output


def test_find_tests_no_results(tmp_path: Path):
    tools = WorkspaceTools(tmp_path)
    tools.write_file("src/widget.py", "def widget(): pass")
    result = tools.find_tests("src/widget.py")
    assert result.ok
    assert "No related test files found" in result.output


def test_find_tests_missing_file(tmp_path: Path):
    tools = WorkspaceTools(tmp_path)
    result = tools.find_tests("nope.py")
    assert not result.ok
    assert "Not found" in result.output


class BigWriteModel:
    def __init__(self):
        self.calls = 0

    def create_chat_completion(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            content = (
                '{"tool":"write_file","arguments":{"path":"big.txt","content":"'
                + ("Z" * 5000)
                + '"}}'
            )
        else:
            content = "Done."
        return {"choices": [{"message": {"content": content}}]}


def test_audit_log_records_tool_calls(tmp_path: Path):
    audit_file = tmp_path / "audit.jsonl"
    agent = LocalCodingAgent(FakeModel(), tmp_path, audit_log=audit_file)
    agent.run("Create hello.py")
    lines = [
        json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines()
    ]
    assert len(lines) == 1
    assert lines[0]["tool"] == "write_file"
    assert lines[0]["ok"] is True
    assert lines[0]["args"]["path"] == "hello.py"
    assert "ts" in lines[0]
    assert "elapsed_ms" in lines[0]


def test_audit_log_redacts_large_args(tmp_path: Path):
    audit_file = tmp_path / "audit.jsonl"
    agent = LocalCodingAgent(BigWriteModel(), tmp_path, audit_log=audit_file)
    agent.run("Create big.txt")
    lines = [
        json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines()
    ]
    args = lines[0]["args"]
    assert len(args["content"]) < 5000
    assert args["content"].startswith("Z" * 200)
    assert args["content"].endswith("…(+4800 chars)")


def test_audit_log_records_failed_tool(tmp_path: Path):
    audit_file = tmp_path / "audit.jsonl"
    agent = LocalCodingAgent(
        AlwaysFailModel(),
        tmp_path,
        max_steps=1,
        self_correct=False,
        audit_log=audit_file,
    )
    agent.run("read nope.py")
    lines = [
        json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines()
    ]
    assert len(lines) == 1
    assert lines[0]["tool"] == "read_file"
    assert lines[0]["ok"] is False


def test_audit_log_disabled_by_default(tmp_path: Path):
    agent = LocalCodingAgent(FakeModel(), tmp_path)
    agent.run("Create hello.py")
    assert (tmp_path / "hello.py").exists()
    assert not list(tmp_path.glob("*.jsonl"))


def _init_git_repo(path: Path) -> None:
    subprocess.run(["git", "init"], cwd=path, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=path,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=path,
        check=True,
        capture_output=True,
    )
    (path / "base.txt").write_text("base", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=path, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=path, check=True, capture_output=True
    )


def test_git_status_shows_changes(tmp_path: Path):
    _init_git_repo(tmp_path)
    tools = WorkspaceTools(tmp_path)
    tools.write_file("base.txt", "changed")
    result = tools.git_status()
    assert result.ok
    assert "base.txt" in result.output


def test_git_diff_shows_changes(tmp_path: Path):
    _init_git_repo(tmp_path)
    tools = WorkspaceTools(tmp_path)
    tools.write_file("base.txt", "changed")
    result = tools.git_diff("base.txt")
    assert result.ok
    assert "-base" in result.output
    assert "+changed" in result.output


def test_git_commit_records_message(tmp_path: Path):
    _init_git_repo(tmp_path)
    tools = WorkspaceTools(tmp_path)
    tools.write_file("base.txt", "changed")
    result = tools.git_commit("update base")
    assert result.ok, result.output
    log = tools.git_log()
    assert log.ok
    assert "update base" in log.output
    assert "base.txt" not in tools.git_status().output


def test_git_not_repo(tmp_path: Path):
    tools = WorkspaceTools(tmp_path)
    result = tools.git_status()
    assert not result.ok
    assert "not a git repository" in result.output.lower()


def test_git_branch_lists_branches(tmp_path: Path):
    _init_git_repo(tmp_path)
    tools = WorkspaceTools(tmp_path)
    result = tools.git_branch()
    assert result.ok
    assert "*" in result.output
    tools.git_checkout_branch("feature", create=True)
    listed = tools.git_branch()
    assert "feature" in listed.output


def test_git_checkout_branch_create_and_switch(tmp_path: Path):
    _init_git_repo(tmp_path)
    tools = WorkspaceTools(tmp_path)
    assert tools.git_checkout_branch("feature", create=True).ok
    assert "feature" in tools.git_status().output
    assert tools.git_checkout_branch("feature2", create=True).ok
    assert "feature2" in tools.git_status().output
    assert tools.git_checkout_branch("feature").ok
    assert "feature" in tools.git_status().output


def test_git_checkout_branch_missing_without_create(tmp_path: Path):
    _init_git_repo(tmp_path)
    tools = WorkspaceTools(tmp_path)
    result = tools.git_checkout_branch("nope")
    assert not result.ok


def test_git_checkout_branch_rejects_invalid_name(tmp_path: Path):
    _init_git_repo(tmp_path)
    tools = WorkspaceTools(tmp_path)
    assert not tools.git_checkout_branch("bad name", create=True).ok
    assert not tools.git_checkout_branch("-evil", create=True).ok
    assert not tools.git_checkout_branch("../x", create=True).ok


def test_create_pr_requires_remote(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("src.coding_agent.remote_url", lambda root: None)
    tools = WorkspaceTools(tmp_path)
    result = tools.create_pr(title="Add stuff")
    assert not result.ok
    assert "origin remote" in result.output


def test_create_pr_resolves_and_calls_api(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "src.coding_agent.remote_url", lambda root: "https://github.com/octo/demo.git"
    )
    monkeypatch.setattr("src.coding_agent.current_branch", lambda root: "feature-x")
    monkeypatch.setattr("src.coding_agent.default_branch", lambda root: "main")
    tools = WorkspaceTools(tmp_path)
    calls = {}

    def _fake_create(owner, repo, title, body, head, base, **kwargs):
        calls.update(
            {
                "owner": owner,
                "repo": repo,
                "title": title,
                "body": body,
                "head": head,
                "base": base,
            }
        )
        return {"url": "https://github.com/octo/demo/pull/12", "number": 12, "title": title}

    monkeypatch.setattr("src.coding_agent.create_pull_request", _fake_create)
    result = tools.create_pr(title="Add parser", summary="Added a parser module.")
    assert result.ok, result.output
    assert "PR #12" in result.output
    assert calls["owner"] == "octo"
    assert calls["repo"] == "demo"
    assert calls["head"] == "feature-x"
    assert calls["base"] == "main"
    assert "## Summary" in calls["body"]
    assert "Added a parser module." in calls["body"]


def test_create_pr_drafts_body_from_git_when_no_summary(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(
        "src.coding_agent.remote_url", lambda root: "git@github.com:octo/demo.git"
    )
    monkeypatch.setattr("src.coding_agent.current_branch", lambda root: "feature-x")
    monkeypatch.setattr("src.coding_agent.default_branch", lambda root: "main")
    monkeypatch.setattr("src.coding_agent.draft_body", lambda root: "## Commits\n- abc init")
    tools = WorkspaceTools(tmp_path)
    captured = {}

    def _fake_create(owner, repo, title, body, head, base, **kwargs):
        captured.update({"owner": owner, "body": body, "base": base})
        return {"url": "u", "number": 1, "title": title}

    monkeypatch.setattr("src.coding_agent.create_pull_request", _fake_create)
    result = tools.create_pr(title="Add parser")
    assert result.ok, result.output
    assert captured["owner"] == "octo"
    assert captured["base"] == "main"
    assert "abc init" in captured["body"]


class PolicyWriteModel:
    def __init__(self):
        self.calls = 0

    def create_chat_completion(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            content = (
                '{"tool":"write_file","arguments":{"path":"secret.txt","content":"hi"}}'
            )
        else:
            content = "Blocked, will not write."
        return {"choices": [{"message": {"content": content}}]}


class PolicyCommandModel:
    def __init__(self):
        self.calls = 0

    def create_chat_completion(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            content = '{"tool":"run_command","arguments":{"command":"rm -rf data"}}'
        else:
            content = "Not running that."
        return {"choices": [{"message": {"content": content}}]}


def test_policy_denies_tool(tmp_path: Path):
    agent = LocalCodingAgent(
        PolicyWriteModel(),
        tmp_path,
        policy=PolicyEngine({"deny_tools": ["write_file"]}),
    )
    answer = agent.run("Write secret.txt")
    assert answer == "Blocked, will not write."
    assert not (tmp_path / "secret.txt").exists()


def test_policy_denies_command(tmp_path: Path):
    tools = WorkspaceTools(tmp_path)
    tools.write_file("data/x.txt", "keep me")
    agent = LocalCodingAgent(
        PolicyCommandModel(),
        tmp_path,
        policy=PolicyEngine({"deny_commands": ["rm -rf"]}),
    )
    answer = agent.run("Delete data")
    assert answer == "Not running that."
    assert (tmp_path / "data" / "x.txt").exists()


def test_policy_require_approval_rejected(tmp_path: Path):
    agent = LocalCodingAgent(
        PolicyWriteModel(),
        tmp_path,
        policy=PolicyEngine({"require_approval": ["write_file"]}),
        change_approver=lambda _: False,
    )
    agent.run("Write secret.txt")
    assert not (tmp_path / "secret.txt").exists()


def test_policy_require_approval_approved(tmp_path: Path):
    agent = LocalCodingAgent(
        PolicyWriteModel(),
        tmp_path,
        policy=PolicyEngine({"require_approval": ["write_file"]}),
        change_approver=lambda _: True,
    )
    answer = agent.run("Write secret.txt")
    assert answer == "Blocked, will not write."
    assert (tmp_path / "secret.txt").read_text(encoding="utf-8") == "hi"


def test_policy_allows_normal_flow(tmp_path: Path):
    agent = LocalCodingAgent(
        FakeModel(),
        tmp_path,
        policy=PolicyEngine({"deny_tools": ["git_commit"]}),
    )
    answer = agent.run("Create hello.py")
    assert answer == "Created hello.py."
    assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "print(42)"


def test_policy_deny_paths(tmp_path: Path):
    tools = WorkspaceTools(tmp_path)
    tools.write_file("ok.txt", "x")
    decision = PolicyEngine(
        {"deny_paths": [{"tool": "write_file", "pattern": "*.key"}]}
    ).check("write_file", {"path": "secret.key", "content": "x"})
    assert decision.action == "deny"
    assert (
        PolicyEngine({"deny_paths": []})
        .check("write_file", {"path": "ok.txt", "content": "x"})
        .action
        == "allow"
    )


def test_policy_loads_from_config_file(tmp_path: Path):
    config = tmp_path / ".agent-policy.json"
    config.write_text(
        '{"deny_tools": ["git_commit"], "deny_commands": ["format .* --yes"]}',
        encoding="utf-8",
    )
    engine = PolicyEngine(config_path=config)
    assert engine.check("git_commit", {"message": "x"}).action == "deny"
    assert (
        engine.check("run_command", {"command": "python -m ruff format . --yes"}).action
        == "deny"
    )
    assert engine.check("read_file", {"path": "a.py"}).action == "allow"


class StreamingModel:
    def __init__(self, tool_json: str, answer_tokens: list[str]):
        self.calls = 0
        self.tool_json = tool_json
        self.answer_tokens = answer_tokens

    def create_chat_completion(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            if kwargs.get("stream"):
                return self._gen([self.tool_json])
            return {"choices": [{"message": {"content": self.tool_json}}]}
        if kwargs.get("stream"):
            return self._gen(self.answer_tokens)
        return {"choices": [{"message": {"content": "".join(self.answer_tokens)}}]}

    @staticmethod
    def _gen(tokens: list[str]):
        def generator():
            for token in tokens:
                yield {"choices": [{"delta": {"content": token}}]}

        return generator()


def test_streaming_streams_tokens_and_assembles(tmp_path: Path):
    collected: list[str] = []
    tool_json = '{"tool":"write_file","arguments":{"path":"s.txt","content":"hi"}}'
    model = StreamingModel(tool_json, ["Wrote ", "the ", "file."])
    agent = LocalCodingAgent(model, tmp_path)
    answer = agent.run("Write s.txt", on_token=collected.append)
    assert answer == "Wrote the file."
    assert "".join(collected) == tool_json + "Wrote the file."
    assert (tmp_path / "s.txt").read_text(encoding="utf-8") == "hi"


def test_streaming_without_callback_is_non_streaming(tmp_path: Path):
    model = StreamingModel(
        '{"tool":"write_file","arguments":{"path":"s.txt","content":"hi"}}',
        ["Wrote the file."],
    )
    agent = LocalCodingAgent(model, tmp_path)
    answer = agent.run("Write s.txt")
    assert answer == "Wrote the file."
    assert (tmp_path / "s.txt").read_text(encoding="utf-8") == "hi"


class NoStreamModel:
    def __init__(self):
        self.calls = 0

    def create_chat_completion(self, **kwargs):
        self.calls += 1
        if kwargs.get("stream"):
            raise TypeError("stream not supported")
        return {"choices": [{"message": {"content": "Done without streaming."}}]}


def test_streaming_falls_back_when_unsupported(tmp_path: Path):
    collected: list[str] = []
    model = NoStreamModel()
    agent = LocalCodingAgent(model, tmp_path)
    answer = agent.run("hi", on_token=collected.append)
    assert answer == "Done without streaming."
    assert collected == []


def test_project_profile_loads(tmp_path: Path):
    (tmp_path / ".agent-project.json").write_text(
        json.dumps(
            {
                "name": "Demo",
                "test_command": "poetry run pytest",
                "lint_command": "python -m ruff check src",
                "build_command": "python -m build",
                "ignore_patterns": ["build/", "dist/"],
                "notes": "Python 3.12 project",
            }
        ),
        encoding="utf-8",
    )
    profile = ProjectProfile.load(tmp_path / ".agent-project.json")
    assert profile is not None
    assert profile.name == "Demo"
    assert profile.test_command == "poetry run pytest"
    assert profile.ignore_patterns == ["build/", "dist/"]
    assert "Test command: poetry run pytest" in profile.to_prompt()
    assert "Notes: Python 3.12 project" in profile.to_prompt()


def test_project_profile_missing_and_invalid(tmp_path: Path):
    assert ProjectProfile.load(tmp_path / "nope.json") is None
    (tmp_path / ".agent-project.json").write_text("{not json", encoding="utf-8")
    assert ProjectProfile.load(tmp_path / ".agent-project.json") is None
    (tmp_path / ".agent-project.json").write_text("[1,2]", encoding="utf-8")
    assert ProjectProfile.load(tmp_path / ".agent-project.json") is None


def test_project_profile_injected_into_system_prompt(tmp_path: Path):
    (tmp_path / ".agent-project.json").write_text(
        json.dumps({"test_command": "poetry run pytest", "notes": "Uses poetry"}),
        encoding="utf-8",
    )
    agent = LocalCodingAgent(FakeModel(), tmp_path)
    assert "Project profile" in agent._system_prompt
    assert "Test command: poetry run pytest" in agent._system_prompt
    assert "project's test command (poetry run pytest)" in agent._system_prompt
    result = agent._execute_tool("project_profile", {})
    assert result.ok
    assert "poetry run pytest" in result.output


def test_project_profile_default_absent(tmp_path: Path):
    agent = LocalCodingAgent(FakeModel(), tmp_path)
    assert "Project profile" not in agent._system_prompt
    result = agent._execute_tool("project_profile", {})
    assert result.ok
    assert "No project profile is configured" in result.output


def test_memory_remember_and_recall(tmp_path: Path):
    agent = LocalCodingAgent(FakeModel(), tmp_path)
    assert agent._execute_tool("recall", {}).ok
    assert "No workspace memory yet" in agent._execute_tool("recall", {}).output
    result = agent._execute_tool(
        "remember",
        {"content": "This project uses pytest", "kind": "fact"},
    )
    assert result.ok
    assert (tmp_path / ".agent-memory.jsonl").exists()
    recall = agent._execute_tool("recall", {}).output
    assert "This project uses pytest" in recall
    assert "[fact]" in recall


def test_memory_remember_rejects_empty(tmp_path: Path):
    agent = LocalCodingAgent(FakeModel(), tmp_path)
    assert not agent._execute_tool("remember", {"content": "  "}).ok
    assert not (tmp_path / ".agent-memory.jsonl").exists()


def test_memory_injected_into_system_prompt(tmp_path: Path):
    memory_file = tmp_path / ".agent-memory.jsonl"
    memory_file.write_text(
        '{"ts":"t","kind":"decision","content":"Use mypy for type checking"}\n',
        encoding="utf-8",
    )
    agent = LocalCodingAgent(FakeModel(), tmp_path)
    assert "Workspace memory" in agent._system_prompt
    assert "Use mypy for type checking" in agent._system_prompt


def test_memory_invalid_lines_skipped(tmp_path: Path):
    memory_file = tmp_path / ".agent-memory.jsonl"
    memory_file.write_text(
        'garbage line\n{"ts":"t","kind":"fact","content":"valid entry"}\n',
        encoding="utf-8",
    )
    memory = WorkspaceMemory(memory_file)
    entries = memory.entries()
    assert len(entries) == 1
    assert entries[0]["content"] == "valid entry"


def test_memory_prompt_cap(tmp_path: Path):
    memory = WorkspaceMemory(
        tmp_path / ".agent-memory.jsonl",
        max_inject_entries=3,
        max_inject_chars=10000,
    )
    for i in range(5):
        memory.add(f"entry {i}")
    prompt = memory.to_prompt()
    assert prompt.count("entry ") == 3
    assert "entry 4" in prompt
    assert "entry 0" not in prompt
