"""Client for llama-server's OpenAI-compatible /v1/chat/completions endpoint.

We talk to llama-server over HTTP instead of loading the model in-process with
llama-cpp-python: no CUDA wheel builds on Windows, the model stays loaded while
the agent restarts, and other brains sit behind the same `chat()` shape.
"""
from __future__ import annotations

import re

import requests

from .base import ChatResult, LLMUnavailable, ToolCall, new_id, parse_args

__all__ = ["LocalLLM", "LLMUnavailable"]

# Qwen2.5 emits tool calls as <tool_call>{"name":..,"arguments":..}</tool_call>.
# With --jinja llama-server converts those to `tool_calls`; this catches the
# cases where it doesn't (e.g. server started without --jinja).
_TOOL_CALL_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


class LocalLLM:
    name = "local"

    def __init__(self, cfg: dict):
        self.base_url = cfg["base_url"].rstrip("/")
        self.temperature = cfg.get("temperature", 0.2)
        self.max_tokens = cfg.get("max_tokens", 256)
        self.timeout = cfg.get("timeout_s", 120)

    @property
    def server_root(self) -> str:
        return self.base_url.removesuffix("/v1")

    def available(self) -> bool:
        return True  # config-wise always; health() says whether it's running

    def health(self) -> tuple[bool, str]:
        try:
            r = requests.get(self.server_root + "/health", timeout=3)
        except requests.RequestException as e:
            return False, f"not reachable at {self.server_root} ({e.__class__.__name__})"
        if r.status_code == 200:
            return True, "ok"
        return False, f"HTTP {r.status_code}: {r.text[:200]}"  # 503 = still loading model

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResult:
        payload = {
            "messages": [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        try:
            r = requests.post(f"{self.base_url}/chat/completions", json=payload, timeout=self.timeout)
        except requests.ConnectionError as e:
            raise LLMUnavailable(
                f"Can't reach llama-server at {self.server_root}. Start it with: python -m areis.server"
            ) from e
        except requests.Timeout as e:
            raise LLMUnavailable(f"llama-server timed out after {self.timeout}s") from e
        if r.status_code != 200:
            raise LLMUnavailable(f"llama-server returned HTTP {r.status_code}: {r.text[:300]}")

        data = r.json()
        msg = data["choices"][0]["message"]
        content = msg.get("content") or ""
        calls = [
            ToolCall(
                id=tc.get("id") or new_id(),
                name=tc["function"]["name"],
                arguments=parse_args(tc["function"].get("arguments")),
            )
            for tc in (msg.get("tool_calls") or [])
        ]
        if not calls:
            for m in _TOOL_CALL_TAG.finditer(content):
                obj = parse_args(m.group(1))
                if obj.get("name"):
                    calls.append(ToolCall(new_id(), obj["name"], parse_args(obj.get("arguments"))))
            if calls:
                content = _TOOL_CALL_TAG.sub("", content).strip()
        return ChatResult(content=content, tool_calls=calls, raw=data)
