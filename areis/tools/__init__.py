"""Tool registry.

Every tool call in the system goes through `Registry.dispatch()`. That single
chokepoint is deliberate: in Phase 3 the action_log / correction / skill checks
hook in here once, and every tool (old and new) gets them automatically.
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

LOW_RISK, HIGH_RISK = "low", "high"

# Added to every tool's schema so the model reports how sure it is. Not passed to the tool.
CONFIDENCE_PARAM = {
    "type": "number",
    "description": "How sure you are (0.0-1.0) that this call is exactly what the user meant.",
}

# Built-in pseudo-tool: the model calls it instead of guessing. Handled by the agent, never dispatched.
ASK_USER = "ask_user"
ASK_USER_SCHEMA = {
    "type": "function",
    "function": {
        "name": ASK_USER,
        "description": "Ask the user a short clarifying question instead of guessing, when the request "
        "is ambiguous (e.g. you can't tell which song, video, file or person they mean).",
        "parameters": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "One short question for the user."},
                "confidence": CONFIDENCE_PARAM,
            },
            "required": ["question"],
        },
    },
}


@dataclass
class ToolResult:
    ok: bool
    # Short sentence for the user. If every tool in a turn returns `say`, the agent
    # speaks it directly and skips a second LLM round trip.
    say: str = ""
    data: dict = field(default_factory=dict)
    error: str = ""
    duration_ms: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict  # JSON schema for the arguments
    fn: Callable[..., ToolResult]
    # "high" = hard to undo (send, delete, buy): the agent always asks before running it.
    risk: str = LOW_RISK
    # Deterministic ambiguity check: returns a clarifying question if the args are
    # too vague to act on, else None. Runs before the tool, whatever the model's confidence.
    ambiguity: Callable[[dict], str | None] | None = None
    # One-line description of what a call will do, used in confirmation questions.
    describe: Callable[[dict], str] | None = None
    # Words for what this tool can do. If the model claims it "can't" do something that
    # mentions one of these, it's wrong (the tool exists) and gets reminded.
    keywords: tuple[str, ...] = ()

    def schema(self) -> dict:
        params = copy.deepcopy(self.parameters)
        params.setdefault("properties", {})["confidence"] = CONFIDENCE_PARAM
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": params},
        }

    def primary_param(self) -> str | None:
        """The main free-text argument (e.g. play_youtube's query), if the tool has one."""
        props = self.parameters.get("properties", {})
        for name in self.parameters.get("required", []) + list(props):
            if props.get(name, {}).get("type") == "string":
                return name
        return None

    def summary(self, args: dict) -> str:
        if self.describe:
            return self.describe(args)
        shown = ", ".join(f"{k}={v!r}" for k, v in args.items() if k != "confidence")
        return f"run {self.name}({shown})"


class Registry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self._tools.values()] + [ASK_USER_SCHEMA]

    def validate(self, name: str, arguments: dict) -> str | None:
        """Returns an error message if the call can't be run as given."""
        if name == ASK_USER:
            return None if arguments.get("question") else "ask_user without a question"
        tool = self._tools.get(name)
        if tool is None:
            return f"unknown tool '{name}'"
        missing = [p for p in tool.parameters.get("required", []) if not arguments.get(p)]
        if missing:
            return f"missing argument(s): {', '.join(missing)}"
        return None

    def dispatch(self, name: str, arguments: dict) -> ToolResult:
        if err := self.validate(name, arguments):
            return ToolResult(ok=False, error=err)
        tool = self._tools[name]
        props = tool.parameters.get("properties", {})
        args = {k: v for k, v in arguments.items() if k in props}  # drops confidence + hallucinated args

        start = time.perf_counter()
        try:
            result = tool.fn(**args)
        except Exception as e:  # a tool crash must never kill the agent loop
            result = ToolResult(ok=False, error=f"{e.__class__.__name__}: {e}")
        result.duration_ms = int((time.perf_counter() - start) * 1000)
        return result


def default_registry() -> Registry:
    from .youtube import TOOL as youtube_tool

    reg = Registry()
    reg.register(youtube_tool)
    return reg
