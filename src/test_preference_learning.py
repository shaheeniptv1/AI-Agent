"""Tests for automatic preference learning (naming, style, frameworks)."""

from pathlib import Path

from src.coding_agent import LocalCodingAgent
from src.memory import WorkspaceMemory
from src.preference_learning import extract_preferences


def test_extracts_use_preference():
    result = extract_preferences(["please use snake_case for variable names"])
    assert result == [
        {"category": "naming", "content": "Use snake_case for variable names"}
    ]


def test_extracts_always_use_style_preference():
    result = extract_preferences(["always use type hints on public functions"])
    assert result[0]["content"] == "Use type hints on public functions"
    assert result[0]["category"] == "style"


def test_extracts_framework_we_use():
    result = extract_preferences(["we use FastAPI for the backend"])
    assert result == [
        {"category": "framework", "content": "Use FastAPI for the backend"}
    ]


def test_extracts_negative_preferences():
    assert extract_preferences(["don't use global mutable state"]) == [
        {"category": "preference", "content": "Do not use global mutable state"}
    ]
    assert extract_preferences(["never use `typing.Any`"]) == [
        {"category": "preference", "content": "Do not use typing.Any"}
    ]
    assert extract_preferences(["avoid logging secrets"]) == [
        {"category": "preference", "content": "Avoid logging secrets"}
    ]


def test_extracts_prefer_form():
    result = extract_preferences(["prefer pytest over unittest"])
    assert result[0]["content"] == "Prefer pytest over unittest"
    assert result[0]["category"] == "framework"


def test_sentence_boundary_limits_subject():
    result = extract_preferences(
        ["Use ruff for linting. Run it after every edit to keep the code clean."]
    )
    assert result == [{"category": "style", "content": "Use ruff for linting"}]


def test_generic_subjects_ignored():
    assert extract_preferences(["please use the tools I give you"]) == []
    assert extract_preferences(["use your best judgment"]) == []
    assert extract_preferences(["use it sparingly"]) == []


def test_dedup_within_call():
    result = extract_preferences(
        ["use type hints", "always use type hints", "we use type hints"]
    )
    assert result == [{"category": "style", "content": "Use type hints"}]


def test_cap_on_number_of_preferences():
    texts = [f"always use rule_{i} for validation" for i in range(20)]
    assert len(extract_preferences(texts)) == 10


def test_add_preferences_dedups_and_persists(tmp_path: Path):
    memory = WorkspaceMemory(tmp_path / ".agent-memory.jsonl")
    first = memory.add_preferences(
        [{"category": "style", "content": "Use type hints"}]
    )
    second = memory.add_preferences(
        [
            {"category": "style", "content": "Use type hints"},
            {"category": "framework", "content": "Use FastAPI"},
        ]
    )
    assert first == 1
    assert second == 1
    entries = memory.entries()
    assert [e["kind"] for e in entries] == ["preference", "preference"]
    assert entries[0]["category"] == "style"
    # A fresh instance reloads the persisted entries (dedup survives restarts).
    reloaded = WorkspaceMemory(tmp_path / ".agent-memory.jsonl")
    assert reloaded.add_preferences(
        [{"category": "style", "content": "Use type hints"}]
    ) == 0
    assert len(reloaded.entries()) == 2


def test_agent_auto_learns_preference_from_prompt(tmp_path: Path):
    class FakeModel:
        def __init__(self):
            self.calls = 0

        def create_chat_completion(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                content = '{"tool":"write_file","arguments":{"path":"hello.py","content":"x = 1"}}'
            else:
                content = "Created hello.py."
            return {"choices": [{"message": {"content": content}}]}

    agent = LocalCodingAgent(FakeModel(), tmp_path)
    agent.run("Create hello.py and always use snake_case for variables")
    memory = WorkspaceMemory(tmp_path / ".agent-memory.jsonl")
    prefs = [e for e in memory.entries() if e["kind"] == "preference"]
    assert [e["content"] for e in prefs] == ["Use snake_case for variables"]


def test_agent_does_not_duplicate_preferences_across_runs(tmp_path: Path):
    class FakeModel:
        def __init__(self):
            self.calls = 0

        def create_chat_completion(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                content = '{"tool":"write_file","arguments":{"path":"hello.py","content":"x = 1"}}'
            else:
                content = "Created hello.py."
            return {"choices": [{"message": {"content": content}}]}

    agent = LocalCodingAgent(FakeModel(), tmp_path)
    prompt = "Create hello.py using ruff for linting"
    agent.run(prompt)
    agent.run(prompt)
    memory = WorkspaceMemory(tmp_path / ".agent-memory.jsonl")
    prefs = [e for e in memory.entries() if e["kind"] == "preference"]
    assert [e["content"] for e in prefs] == ["Use ruff for linting"]


def test_agent_learns_from_history_user_turns(tmp_path: Path):
    class FakeModel:
        def create_chat_completion(self, **kwargs):
            content = '{"tool":"write_file","arguments":{"path":"hello.py","content":"x = 1"}}'
            return {"choices": [{"message": {"content": content}}]}

    agent = LocalCodingAgent(FakeModel(), tmp_path)
    history = [
        {"role": "user", "content": "Keep functions to 20 lines"},
        {"role": "assistant", "content": "Sure."},
    ]
    agent.run("Create hello.py", history=history)
    memory = WorkspaceMemory(tmp_path / ".agent-memory.jsonl")
    prefs = [e for e in memory.entries() if e["kind"] == "preference"]
    assert [e["content"] for e in prefs] == ["Keep functions to 20 lines"]
