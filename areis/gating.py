"""Confidence gating: decide, before a tool runs, whether to act or ask first.

Confidence = the model's own number (the `confidence` arg every tool schema
carries), capped by deterministic checks, because a 7B model reports ~0.95 for
nearly everything:
  - the tool's ambiguity check flags the args as too vague -> capped at 0.3
  - the model called ask_user                             -> it chose to ask
Then:
  - ambiguous or confidence < threshold -> ask a clarifying question ("clarify")
  - tool is high-risk (hard to undo)     -> always ask "should I go ahead?" ("confirm")
  - otherwise                            -> act
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .llm.base import ToolCall
from .tools import ASK_USER, HIGH_RISK, Registry

AMBIGUOUS_CAP = 0.3
DEFAULT_CONFIDENCE = 0.8  # when the model omits the field

_YES = re.compile(r"^\s*((y|yes|yeah|yep|yup|sure|ok|okay|do it|go ahead|go for it|confirm|please( do)?)\b[\s,.!]*)+$",
                  re.I)
# Only a *bare* refusal counts as "no". "no, I'm telling you to open the website" starts with
# "no" but is a correction carrying a new instruction, so it goes back to the model instead.
_NO = re.compile(
    r"^\s*((n|no|nope|nah|no thanks|not now|never ?mind|(cancel|stop|forget|don'?t( do)?)( it| that| this)?)"
    r"\b[\s,.!]*)+$", re.I)


def parse_confidence(value) -> float | None:
    try:
        c = float(value)
    except (TypeError, ValueError):
        return None
    if c > 1:  # model answered in percent
        c /= 100
    return max(0.0, min(1.0, c))


@dataclass
class Gate:
    act: bool
    confidence: float
    kind: str = ""       # "clarify" | "confirm" | ""
    question: str = ""
    reason: str = ""
    # True when the held-back call is concrete enough that a plain "yes" can run it as-is.
    resumable: bool = False

    def spoken(self) -> str:
        return f"I'm about {round(self.confidence * 100)}% sure. {self.question}"


@dataclass
class Pending:
    """An action held back by the gate, waiting for the user's answer."""
    original_text: str
    kind: str                  # "clarify" | "confirm"
    brain: str
    call: ToolCall | None = None
    # Set while the user is correcting a wrong action (Phase 3): {"action": <action_log row>, "reason": str}
    correction: dict | None = None


def check(registry: Registry, call: ToolCall, threshold: float) -> Gate:
    model_conf = parse_confidence(call.arguments.get("confidence"))
    conf = DEFAULT_CONFIDENCE if model_conf is None else model_conf

    if call.name == ASK_USER:
        return Gate(False, min(conf, 0.5), "clarify", str(call.arguments.get("question", "")).strip(),
                    "model chose to ask")

    tool = registry.get(call.name)
    if tool is None:  # validation reports this; nothing to gate
        return Gate(True, conf)

    if tool.ambiguity and (question := tool.ambiguity(call.arguments)):
        return Gate(False, min(conf, AMBIGUOUS_CAP), "clarify", question, "ambiguity check flagged the arguments")
    if conf < threshold:
        return Gate(False, conf, "clarify",
                    f"Did you want me to {tool.summary(call.arguments)}, or something else?",
                    f"model confidence {conf:.2f} < {threshold}", resumable=True)
    if tool.risk == HIGH_RISK:
        return Gate(False, conf, "confirm", f"I'm going to {tool.summary(call.arguments)}. Should I go ahead?",
                    "high-risk action always needs a yes", resumable=True)
    return Gate(True, conf, reason=f"confidence {conf:.2f}")


# A reply that is a new, self-contained request rather than an answer to our question.
_NEW_REQUEST = re.compile(
    r"^\s*(/cloud|/local|ask gemini|play|open|search|find|explain|why|what|how|who|when|where|tell me|"
    r"send|write|read|close|stop playing)\b", re.I)


def classify_reply(text: str) -> str:
    if _YES.match(text):
        return "yes"
    if _NO.match(text):
        return "no"
    if _NEW_REQUEST.match(text):
        return "new"
    return "other"
