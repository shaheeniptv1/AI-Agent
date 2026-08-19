"""Tests for structured (Pydantic-validated) tool-call parsing."""

from src.coding_agent import LocalCodingAgent, parse_tool_call
from src.tool_call import (
    ToolCall,
    ToolCallParseError,
    parse_tool_call_model,
    parse_tool_call_result,
)


def test_parse_strict_call():
    result = parse_tool_call_result('{"tool": "read_file", "arguments": {"path": "a.py"}}')
    assert result.found
    assert result.call.tool == "read_file"
    assert result.call.arguments == {"path": "a.py"}
    assert result.error is None


def test_parse_fenced_call():
    text = '```json\n{"tool": "write_file", "arguments": {"path": "a.py", "content": "x"}}\n```'
    result = parse_tool_call_result(text)
    assert result.found
    assert result.call.tool == "write_file"
    assert result.call.arguments["path"] == "a.py"


def test_parse_with_prose_around_call():
    text = 'Here you go:\n{"tool": "list_files", "arguments": {}}\nLet me know if you need more.'
    result = parse_tool_call_result(text)
    assert result.found
    assert result.call.tool == "list_files"


def test_parse_trailing_braces_in_prose():
    text = '{"tool": "read_file", "arguments": {"path": "a.py"}} then review {the} {code}'
    result = parse_tool_call_result(text)
    assert result.found
    assert result.call.arguments["path"] == "a.py"


def test_parse_no_json_is_none():
    assert parse_tool_call_result("ordinary response").call is None
    assert parse_tool_call_result("ordinary response").error is None
    assert parse_tool_call_model("ordinary response") is None


def test_parse_skips_prose_object_then_finds_call():
    text = '{"note": "just a note"} then {"tool": "read_file", "arguments": {"path": "b.py"}}'
    result = parse_tool_call_result(text)
    assert result.found
    assert result.call.tool == "read_file"


def test_parse_empty_string_is_none():
    assert parse_tool_call_model("") is None
    assert parse_tool_call_model("   ") is None


def test_invalid_tool_type_raises():
    text = '{"tool": 123, "arguments": {}}'
    try:
        parse_tool_call_model(text)
    except ToolCallParseError as exc:
        assert "tool" in str(exc)
    else:
        raise AssertionError("expected ToolCallParseError")


def test_empty_tool_name_raises():
    text = '{"tool": "", "arguments": {}}'
    try:
        parse_tool_call_model(text)
    except ToolCallParseError:
        pass
    else:
        raise AssertionError("expected ToolCallParseError")


def test_missing_tool_key_is_treated_as_prose():
    # An object without a "tool" key is indistinguishable from prose (e.g. a
    # note in the response); it is skipped rather than reported as an error.
    assert parse_tool_call_model('{"arguments": {"path": "a.py"}}') is None


def test_non_dict_arguments_raises():
    text = '{"tool": "read_file", "arguments": "nope"}'
    try:
        parse_tool_call_model(text)
    except ToolCallParseError as exc:
        assert "arguments" in str(exc)
    else:
        raise AssertionError("expected ToolCallParseError")


def test_parse_result_captures_error_without_raising():
    result = parse_tool_call_result('{"tool": 123, "arguments": {}}')
    assert not result.found
    assert result.call is None
    assert "tool" in (result.error or "")


def test_backward_compat_parse_tool_call():
    assert parse_tool_call('{"tool": "read_file", "arguments": {"path": "a.py"}}') == (
        "read_file",
        {"path": "a.py"},
    )
    assert parse_tool_call("ordinary response") is None
    # Validation errors are swallowed to keep the UI contract.
    assert parse_tool_call('{"tool": 123}') is None


def test_tool_call_extra_fields_ignored_and_defaults():
    call = ToolCall.model_validate({"tool": "run_command", "arguments": {}, "extra": 1})
    assert call.arguments == {}
    call = ToolCall.model_validate({"tool": "run_command"})
    assert call.arguments == {}


def test_multiple_objects_first_valid_wins():
    text = '{"tool": "read_file", "arguments": {"path": "a.py"}} {"tool": "write_file", "arguments": {}}'
    result = parse_tool_call_result(text)
    assert result.found
    assert result.call.tool == "read_file"


class SelfCorrectingModel:
    def __init__(self):
        self.calls = 0

    def create_chat_completion(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            # Invalid tool call: arguments must be an object.
            content = '{"tool": "write_file", "arguments": "not-an-object"}'
        elif self.calls == 2:
            content = '{"tool": "write_file", "arguments": {"path": "hello.py", "content": "print(42)"}}'
        else:
            content = "Created hello.py."
        return {"choices": [{"message": {"content": content}}]}


def test_agent_recovers_from_invalid_tool_call(tmp_path):
    agent = LocalCodingAgent(SelfCorrectingModel(), tmp_path)
    answer = agent.run("Create hello.py")
    assert "hello.py" in answer or "Created" in answer or "completed" in answer.lower()
    assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "print(42)"


class MalformedOnlyModel:
    def create_chat_completion(self, **kwargs):
        return {"choices": [{"message": {"content": '{"tool": 7}'}}]}


def test_agent_bounded_when_model_never_fixes_json(tmp_path):
    agent = LocalCodingAgent(MalformedOnlyModel(), tmp_path, max_steps=3)
    answer = agent.run("Do something")
    assert answer  # never raises, bounded by max_steps
