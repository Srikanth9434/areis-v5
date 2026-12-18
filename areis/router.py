"""Decides which brain handles a request: local Qwen or cloud Gemini.

There are three modes (top bar in the app, `mode` in config.toml, or say
"use gemini" / "go offline" / "switch to auto"):

  local  - everything stays on your PC (works offline, free, private).
  cloud  - everything goes to Gemini (best answers; needs internet + key).
  auto   - pick per request, by these rules in order:
    1. "/cloud ..." or "ask gemini ..." forces Gemini; "/local ..." forces local.
    2. Gemini not usable right now (no key, no internet, quota, timeouts) -> local.
    3. Needs judgement -> Gemini: why/explain/how/compare questions, or requests to
       recommend/pick/choose/plan/write/summarize, "something good"-style choices.
    4. Multi-step requests ("... and then ...") -> Gemini.
    5. Long requests (more than `long_request_words` words) -> Gemini.
    6. Everything else - short, direct commands like "play X on YouTube" -> local.

Whatever the mode, availability wins: if the chosen brain is down, the agent
answers with the other one and says so on the reply (see agent.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

LOCAL, CLOUD = "local", "cloud"
AUTO = "auto"
MODES = (AUTO, LOCAL, CLOUD)

OPEN_ENDED = [
    r"^(why|explain|how (do|does|did|can|could|should|would|is|are)|what('s| is| are) the (difference|best))\b",
    r"\b(explain|compare|recommend|suggest|pick|choose|decide|plan|write|draft|summari[sz]e|brainstorm)\b",
    r"\b(something|anything) (good|nice|fun|relaxing|chill|to)\b",
    r"\bwhat should i\b",
    r"\bhelp me\b",
]
MULTI_STEP = [r"\band then\b", r"\bthen\b.*\b(play|open|send|search)\b", r"\bafter that\b", r"\bfirst\b.*\bthen\b"]
FORCE_CLOUD = re.compile(r"^\s*(/cloud|ask gemini|think hard)[\s,:]*", re.I)
FORCE_LOCAL = re.compile(r"^\s*/local[\s,:]*", re.I)

# "use gemini", "switch to offline mode", "go online", "auto mode", "/mode local" ...
MODE_COMMAND = re.compile(
    r"^\s*(?:/mode\s+|(?:please\s+)?(?:switch|change|go|set|use|turn)\s*(?:to|back to|into)?\s*(?:the\s+)?)"
    r"(auto(?:matic)?|local|offline|gemini|cloud|online|api)(?:\s+mode)?(?:\s+only)?\s*[.!]?\s*$", re.I)
_MODE_WORDS = {"auto": AUTO, "automatic": AUTO, "local": LOCAL, "offline": LOCAL,
               "gemini": CLOUD, "cloud": CLOUD, "online": CLOUD, "api": CLOUD}
MODE_LABEL = {AUTO: "Auto", LOCAL: "Local only", CLOUD: "Gemini"}


def parse_mode_command(text: str) -> str | None:
    m = MODE_COMMAND.match(text)
    return _MODE_WORDS[m.group(1).lower()] if m else None


@dataclass
class Route:
    brain: str      # LOCAL or CLOUD
    reason: str     # plain-language explanation, shown under "Details"
    text: str       # the request with any /cloud or /local prefix removed


class Router:
    def __init__(self, cfg: dict, cloud_available: bool | Callable[[], bool], mode: str | None = None):
        self._cloud_available = cloud_available
        self.long_words = cfg.get("long_request_words", 15)
        self.mode = mode or cfg.get("mode", AUTO)
        if self.mode not in MODES:
            self.mode = AUTO

    @property
    def cloud_available(self) -> bool:
        c = self._cloud_available
        return c() if callable(c) else bool(c)

    def decide(self, text: str) -> Route:
        if m := FORCE_LOCAL.match(text):
            return Route(LOCAL, "forced with /local", text[m.end():])
        if m := FORCE_CLOUD.match(text):
            stripped = text[m.end():]
            if not self.cloud_available:
                return Route(LOCAL, "asked for Gemini, but it isn't available right now", stripped)
            return Route(CLOUD, "forced with /cloud", stripped)

        if self.mode == LOCAL:
            return Route(LOCAL, "Local-only mode", text)
        if self.mode == CLOUD:
            if not self.cloud_available:
                return Route(LOCAL, "Gemini mode, but Gemini isn't available right now", text)
            return Route(CLOUD, "Gemini mode", text)

        if not self.cloud_available:
            return Route(LOCAL, "auto: Gemini isn't available right now", text)
        low = text.lower().strip()
        for pat in OPEN_ENDED:
            if m := re.search(pat, low):
                return Route(CLOUD, f"auto: open-ended request ('{m.group(0).strip()}')", text)
        for pat in MULTI_STEP:
            if re.search(pat, low):
                return Route(CLOUD, "auto: multi-step request", text)
        words = len(low.split())
        if words > self.long_words:
            return Route(CLOUD, f"auto: long request ({words} words > {self.long_words})", text)
        return Route(LOCAL, "auto: short, direct command", text)
