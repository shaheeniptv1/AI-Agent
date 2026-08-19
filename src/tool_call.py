"""Structured parsing of agent tool calls with Pydantic validation.

The agent instructs the local model to emit tool calls as JSON objects
(``{"tool": "...", "arguments": {...}}``). Parsing model output is the most
frequent operation in the agent loop, so candidates are validated through a
Pydantic model instead of ad-hoc dict checks: structurally wrong calls
(missing/empty tool name, non-object arguments) raise a structured error that
the self-correction loop can feed back to the model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, ValidationError


class ToolCall(BaseModel):
    """A validated tool invocation emitted by the model."""

    tool: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolCallParseError(ValueError):
    """A JSON tool call was found but failed Pydantic validation."""


@dataclass
class ToolCallParseResult:
    """Outcome of parsing model output for a tool call.

    ``call`` is set when a valid call was found; ``error`` is set when a JSON
    object that looks like an attempted tool call failed validation; both are
    None when the text contains no tool call (a normal response).
    """

    call: ToolCall | None = None
    error: str | None = None

    @property
    def found(self) -> bool:
        return self.call is not None


def _first_json_object(text: str) -> str | None:
    """Return the first balanced JSON object in ``text``, or None.

    Robust to explanatory prose around the JSON, markdown fences, and braces
    inside JSON strings (string/escape state is tracked).
    """
    candidate = text.strip()
    if not candidate:
        return None
    # Strip markdown fences so a stray brace in trailing prose cannot
    # corrupt extraction.
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        for i, line in enumerate(lines):
            if line.strip().startswith("```"):
                lines[i] = ""
        candidate = "\n".join(lines).strip()
    start = 0
    while True:
        start = candidate.find("{", start)
        if start < 0:
            return None
        depth = 0
        in_string = False
        escape = False
        for i in range(start, len(candidate)):
            ch = candidate[i]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return candidate[start : i + 1]
        start += 1


def parse_tool_call_model(text: str) -> ToolCall | None:
    """Parse ``text`` into a validated ToolCall.

    Returns None when no JSON tool call is present. Raises
    ``ToolCallParseError`` when a JSON object that looks like an attempted
    tool call (it has a ``tool`` key) fails the ToolCall schema, so callers can
    feed the validation error back to the model for self-correction.
    """
    remaining = text
    while True:
        json_str = _first_json_object(remaining)
        if json_str is None:
            return None
        end = remaining.index(json_str) + len(json_str)
        remaining = remaining[end:]
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError:
            # Not valid JSON: likely prose, keep scanning for a real call.
            continue
        if not isinstance(data, dict) or "tool" not in data:
            # Prose or an unrelated object (e.g. a note); keep scanning.
            continue
        try:
            return ToolCall.model_validate(data)
        except ValidationError as exc:
            raise ToolCallParseError(str(exc)) from None


def parse_tool_call_result(text: str) -> ToolCallParseResult:
    """Parse ``text`` without raising: errors are captured in the result."""
    try:
        call = parse_tool_call_model(text)
    except ToolCallParseError as exc:
        return ToolCallParseResult(error=str(exc))
    return ToolCallParseResult(call=call)


def parse_tool_call(text: str) -> tuple[str, dict[str, Any]] | None:
    """Backward-compatible helper returning ``(tool, arguments)`` or None.

    Unlike ``parse_tool_call_model`` this swallows validation errors and
    returns None, matching the historical contract used by the UI.
    """
    result = parse_tool_call_result(text)
    if result.call is None:
        return None
    return result.call.tool, dict(result.call.arguments)
