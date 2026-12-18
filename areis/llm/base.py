"""Shared shapes for every brain (local llama-server, Gemini).

Both brains take OpenAI-style `messages` + `tools` and return a ChatResult, so
the agent doesn't care which one answered.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field


class LLMUnavailable(RuntimeError):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class ChatResult:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: dict = field(default_factory=dict)
    # Brain-specific data that must be echoed back on the next call of the same
    # turn (Gemini's thought signatures). The agent passes it through untouched.
    passthrough: dict = field(default_factory=dict)


def parse_args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        val = json.loads(raw)
        return val if isinstance(val, dict) else {}
    except json.JSONDecodeError:
        return {}


def new_id() -> str:
    return "call_" + uuid.uuid4().hex[:12]
