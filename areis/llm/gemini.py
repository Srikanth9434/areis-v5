"""Gemini API client (REST, no SDK), behind the same chat() shape as LocalLLM.

Converts OpenAI-style messages/tools to Gemini's `contents`/`functionDeclarations`
and back. Model parts from a function-calling reply are echoed back verbatim on
the next call of the same turn, because newer Gemini models attach "thought
signatures" to them and reject a follow-up that drops them.
"""
from __future__ import annotations

import json

import requests

from .base import ChatResult, LLMUnavailable, ToolCall, new_id


def _gemini_schema(schema):
    """JSON schema -> Gemini OpenAPI subset (upper-case type names)."""
    if isinstance(schema, dict):
        out = {}
        for k, v in schema.items():
            if k == "type" and isinstance(v, str):
                out[k] = v.upper()
            elif k in ("properties",):
                out[k] = {name: _gemini_schema(s) for name, s in v.items()}
            else:
                out[k] = _gemini_schema(v)
        return out
    if isinstance(schema, list):
        return [_gemini_schema(s) for s in schema]
    return schema


def to_gemini(messages: list[dict], tools: list[dict] | None) -> dict:
    system = [m["content"] for m in messages if m["role"] == "system"]
    contents: list[dict] = []
    call_names: dict[str, str] = {}
    # Tool calls Gemini didn't make itself (local-model turns in history) carry no thought
    # signature, and Gemini 3+ rejects those with HTTP 400. Send them as text notes instead.
    as_text: set[str] = set()

    def add(role: str, parts: list[dict]):
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].extend(parts)  # Gemini wants alternating roles
        else:
            contents.append({"role": role, "parts": parts})

    for m in messages:
        role = m["role"]
        if role == "system":
            continue
        if role == "user":
            add("user", [{"text": m["content"]}])
        elif role == "assistant":
            for tc in m.get("tool_calls") or []:
                call_names[tc["id"]] = tc["function"]["name"]
            if m.get("_gemini_parts"):
                add("model", m["_gemini_parts"])
            elif m.get("tool_calls"):
                notes = []
                for tc in m["tool_calls"]:
                    as_text.add(tc["id"])
                    args = {k: v for k, v in json.loads(tc["function"]["arguments"] or "{}").items() if k != "confidence"}
                    notes.append({"text": f"[I called {tc['function']['name']}({json.dumps(args)})]"})
                add("model", notes)
            elif m.get("content"):
                add("model", [{"text": m["content"]}])
        elif role == "tool":
            try:
                response = json.loads(m["content"])
            except (json.JSONDecodeError, TypeError):
                response = {"result": m["content"]}
            if not isinstance(response, dict):
                response = {"result": response}
            if m["tool_call_id"] in as_text:
                summary = response.get("say") or response.get("error") or json.dumps(response)
                add("model", [{"text": f"[result: {'ok' if response.get('ok') else 'failed'} - {summary}]"}])
                continue
            add("user", [{"functionResponse": {"name": call_names.get(m["tool_call_id"], "unknown"),
                                               "response": response}}])

    body: dict = {"contents": contents}
    if system:
        body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system)}]}
    if tools:
        body["tools"] = [{"functionDeclarations": [
            {"name": t["function"]["name"], "description": t["function"]["description"],
             "parameters": _gemini_schema(t["function"]["parameters"])}
            for t in tools
        ]}]
    return body


class GeminiLLM:
    name = "gemini"

    def __init__(self, cfg: dict):
        self.api_key = (cfg.get("api_key") or "").strip()
        self.model = cfg.get("model") or "gemini-3.5-flash-lite"
        self.base_url = cfg.get("base_url", "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        self.timeout = cfg.get("timeout_s", 30)
        self.temperature = cfg.get("temperature", 0.3)
        self.max_tokens = cfg.get("max_tokens", 2048)
        # "low" | "medium" | "high" | "" (= model default). Only sent to models that think.
        self.thinking = cfg.get("thinking", "")

    def available(self) -> bool:
        return bool(self.api_key)

    def _headers(self) -> dict:
        return {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}

    def health(self) -> tuple[bool, str]:
        if not self.api_key:
            return False, "no api_key in [gemini] config"
        try:
            r = requests.get(f"{self.base_url}/models/{self.model}", headers=self._headers(), timeout=10)
        except requests.RequestException as e:
            return False, f"not reachable ({e.__class__.__name__})"
        if r.status_code == 200:
            return True, f"model {r.json().get('name', self.model)}"
        return False, f"HTTP {r.status_code}: {r.text[:200]}"

    def ping(self, timeout: float = 12) -> bool:
        """A real (tiny) generation request. The models/<name> lookup in health() can succeed
        while generation hangs, so only this proves Gemini can actually answer."""
        if not self.api_key:
            return False
        body = {"contents": [{"role": "user", "parts": [{"text": "Reply with: ok"}]}],
                "generationConfig": {"maxOutputTokens": 16, **self._thinking()}}
        try:
            r = requests.post(f"{self.base_url}/models/{self.model}:generateContent",
                              headers=self._headers(), json=body, timeout=timeout)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def _thinking(self) -> dict:
        """Keep 'thinking' short: AREIS needs quick replies, not long deliberation."""
        if not self.thinking:
            return {}
        if "gemini-2" in self.model:
            return {"thinkingConfig": {"thinkingBudget": 512}}
        return {"thinkingConfig": {"thinkingLevel": self.thinking}}

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResult:
        if not self.api_key:
            raise LLMUnavailable("Gemini has no api_key configured")
        body = to_gemini(messages, tools)
        body["generationConfig"] = {"temperature": self.temperature, "maxOutputTokens": self.max_tokens,
                                    **self._thinking()}
        url = f"{self.base_url}/models/{self.model}:generateContent"
        try:
            r = requests.post(url, headers=self._headers(), json=body, timeout=self.timeout)
        except requests.RequestException as e:
            raise LLMUnavailable(f"Gemini request failed: {e.__class__.__name__}") from e
        if r.status_code != 200:
            raise LLMUnavailable(f"Gemini returned HTTP {r.status_code}: {r.text[:300]}")

        data = r.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMUnavailable(f"Gemini returned no answer: {json.dumps(data.get('promptFeedback', data))[:300]}")
        parts = (candidates[0].get("content") or {}).get("parts") or []

        text, calls = [], []
        for p in parts:
            if "functionCall" in p:
                fc = p["functionCall"]
                calls.append(ToolCall(id=fc.get("id") or new_id(), name=fc["name"], arguments=fc.get("args") or {}))
            elif "text" in p and not p.get("thought"):
                text.append(p["text"])
        return ChatResult(content="".join(text).strip(), tool_calls=calls, raw=data,
                          passthrough={"_gemini_parts": parts} if calls else {})
