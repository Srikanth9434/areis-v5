"""One agent turn: route -> brain (with tools) -> gate -> tool execution -> reply."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from . import gating
from .llm.base import LLMUnavailable, ToolCall, new_id
from .memory import VERBS, Lookup, Memory, content, same_action, tokens
from .router import CLOUD, LOCAL, MODE_LABEL, Route, Router, parse_mode_command
from .tools import ASK_USER, Registry, ToolResult

# Right after an action, "actually the live one" / "I meant the cover" / "the jeff buckley version"
# also says the last action picked the wrong target.
REFINEMENT = re.compile(
    r"^\s*(?:(?:i meant|i said|i wanted|actually|rather)\b[\s,:-]*(?P<rest>.+?)"
    r"|(?P<frag>(?:the|by)\b.{1,60}?\b(?:one|version|cover|remix|live|original|remaster(?:ed)?)"
    r"|by (?!the way\b)[^?]{2,50}))[\s.!]*$", re.I)  # last line: "by lionel richie"
# A fix that only makes sense together with the original request: "the one by lionel richie", "the live version".
RELATIVE_FIX = re.compile(r"^\W*by\b|\b(one|version|cover|remix|live|acoustic|original|instrumental|remaster(?:ed)?|"
                          r"edit|lyrics|karaoke|slowed|sped up|extended|official|remake)\b", re.I)
RELATIVE_FILLER = {"the", "one", "that", "this", "by", "a", "an", "of", "it", "its", "it's", "which", "is", "i", "meant",
                   "wanted", "want", "no", "not"}
MEMORY = "memory"  # trace.brain when a skill or correction answered without any model

# "no, I meant X" / "that's wrong" / "wrong song" right after an action = a correction.
CORRECTION = re.compile(
    r"^\s*(?:no+|nope|nah|wrong|incorrect"
    r"|that'?s (?:wrong|incorrect|not (?:it|right|the (?:right|one)|what i (?:meant|wanted|asked for|said)))"
    r"|that was (?:wrong|not (?:it|right))|not (?:that|this)(?: one)?|wrong (?:one|song|video|thing|target))\b"
    r"[\s,.!-]*"
    r"(?:(?:i|i'?d)\s+(?:meant|said|wanted|asked for|want)\b|it'?s\b|it should(?: have)? be(?:en)?\b"
    r"|should(?: have)? be(?:en)?\b|instead\b|try\b)?[\s,:-]*(?P<rest>.*?)[\s.!]*$", re.I)

SYSTEM_PROMPT = """You are AREIS, an assistant that controls a Windows PC.
Actions only happen when you call a tool. Never say you are playing or opening something unless you call the tool in this reply.
For requests to play a song or video, call play_youtube with a specific search query (title and artist). For "another song by them" or "something by X", choose a real, specific song title yourself; never put placeholder words like "another song" in the query.
Every tool call takes a `confidence` number from 0.0 to 1.0: how sure you are that the call is what the user meant.
If the request is ambiguous and you would have to guess (which song? which video?), call ask_user with one short question instead of asking in plain text.
Use a tool only for exactly what it does: play_youtube only plays videos on YouTube. It cannot open websites, apps, files or anything else.
If the user asks for an action none of your tools can do (for example opening a website or an app), do not call any tool and do not ask a clarifying question: say plainly that you can't do that yet, and say what you can do instead.
If the user corrects you ("no, I meant ..."), follow the correction.
If the user asks for the same thing again, do it again with a tool call; never say it is "already playing".
When you mention what you can do instead, only mention things you really can do: play videos or music on YouTube, and answer questions.
If the user asks a question that needs no tool, answer it directly.
Replies are spoken aloud: keep them to one to three short sentences, no markdown, no lists."""

MAX_STEPS = 3  # model calls per turn
# After a brain fails (no internet, quota, timeout), skip it for this long instead of
# making every message wait for the same failure. The app's background check can
# bring it back sooner.
COOLDOWN_S = 60
BRAIN_NAME = {LOCAL: "Local", CLOUD: "Gemini"}

# A reply that claims an action happened. If no tool ran this turn, the model made it up.
ACTION_CLAIM = re.compile(
    r"^\W*(now )?(playing|opening|opened|played|starting|started|launching)\b"
    r"|\bi('ve| have| just)? (played|opened|started|launched)\b"
    r"|\b(i'?m|i am|is|are|now|has been|have been|was) (now |already |currently |still )?(playing|opening|opened|launching|launched|starting|started)\b"
    r"|\b(i'?m|i am) (now |just )?(trying to|about to|going to|ready to) (play|open|launch|start)\b"
    r"|[:.!]\s*(now )?(playing|opening|launching)\b"                       # "...try again: Playing X"
    r"|\b(let me|let's|lets|i'?ll|i will|i'?m going to) (now |go ahead and |just )?(play|open|launch|start|do that|do it|try)\b",
    re.I)
# "I can't open websites yet. Want me to ...?" is a capability answer, not uncertainty about the request.
CANT_DO = re.compile(r"\b(can'?t|cannot|can not|unable to|not able to|don'?t have (a|the) (tool|way))\b", re.I)
PERMISSION_Q = re.compile(r"\b(shall i|should i|do you want me to|would you like me to|want me to|is that what you (wanted|meant|want)|"
                          r"is that (right|ok|okay|correct|it)|"
                          r"may i|can i go ahead|ready to (play|open))\b", re.I)
ALREADY_ASKED_NUDGE = ("(Note from the system: the user already asked for this, so don't ask for permission. "
                       "Call the tool now. Only call ask_user if you genuinely don't know which item they mean.)")
# A request to *do* something on the PC. If no tool's keywords match it, no tool can do it.
PC_ACTION = re.compile(
    r"^\W*(?:(?:no|nope|yes|ok|okay|hey|areis|i|im|i'm|am|just|telling|asking|told|said|want|need|you|to|please|pls|"
    r"can|could|would|will|go|ahead|and|now|right|then|so|actually)\b[\s,.!]*)*"
    r"(?:open|launch|start up|run|close|quit|kill|send|email|e-mail|text|message|dm|call|ring|shut ?down|restart|reboot|"
    r"log ?off|lock|turn (?:on|off|up|down)|mute|unmute|set (?:an? |the |my )?(?:timer|alarm|reminder|volume|brightness)|"
    r"delete|remove|install|uninstall|download|upload|remind|schedule|book|order|buy|pay|go to|navigate to|visit|reply|"
    r"forward|post|tweet|copy|move|rename|print|take a screenshot|empty the)\b", re.I)
CANT_NUDGE = ("(Note from the system: none of your tools can do that. Do not ask for details and do not pretend. "
              "Say plainly in one sentence that you can't do that yet, and mention what you can do instead.)")
# "...Is there anything else?" / "Would you like to hear more?" after an answer: politeness, not a clarifying question.
GENERIC_OFFER = re.compile(r"\b(anything else|something else|anything more|more (info|information|details) on|"
                           r"want to know more|like to know more|hear more|help with anything|any other)\b", re.I)


def _last_sentence(text: str) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return parts[-1] if parts else text


NO_TOOL_NUDGE = ("(Note from the system: you did not call any tool, so nothing happened. "
                 "If the user wants an action, call the right tool now. Otherwise answer normally.)")


class Escalate(Exception):
    """Local model failed in a way the cloud brain might handle."""


@dataclass
class TurnTrace:
    """What happened in one turn; printed in --debug, logged to SQLite from Phase 3."""
    user_text: str
    reply: str = ""
    brain: str = ""
    route_reason: str = ""
    escalation: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    llm_ms: list[tuple[str, int]] = field(default_factory=list)
    gate: dict | None = None
    # Tool-call messages of this turn, kept in history so the model sees that
    # actions happen through tool calls (not by just saying "Playing X").
    exchange: list[dict] = field(default_factory=list)
    # True when the reply is just the tools' own `say` text (no model wrote it).
    reply_from_tools: bool = False
    mode: str = ""  # set when this turn changed the routing mode
    # Phase 3
    request: str = ""          # the request the action serves (the original one when answering a question)
    source: str = "reasoning"  # reasoning | skill | correction | user_correction | confirmed
    action_ids: list[int] = field(default_factory=list)  # action_log rows written this turn
    memory: dict | None = None  # what memory did: {kind, mode, name, trigger, id}
    hints: list = field(default_factory=list)  # corrections passed to the model as hints
    correction: dict | None = None  # set while this turn is fixing a wrong action
    learned: dict | None = None     # {"correction_id"} or {"skill": name} when something was saved
    from_pending: bool = False
    clarified: str = ""  # the vague request this turn's answer clarifies ("play hello" -> "the lionel richie one")


def _short_error(error) -> str:
    s = str(error)
    for key, nice in (("ReadTimeout", "timed out"), ("Timeout", "timed out"), ("ConnectionError", "no connection"), ("SSLError", "connection error"), ("ProxyError", "connection error"),
                      ("HTTP 429", "quota or rate limit reached"), ("HTTP 503", "service busy"),
                      ("HTTP 401", "API key rejected"), ("HTTP 403", "API key rejected"),
                      ("HTTP 404", "model not found"), ("HTTP 400", "request rejected"),
                      ("HTTP 5", "server error"), ("Can't reach llama-server", "local model not running"),
                      ("no answer", "no answer")):
        if key in s:
            return nice
    return s.splitlines()[0][:60] if s else "unknown error"


def _compact_result(res: ToolResult) -> str:
    out = {"ok": res.ok, "say": res.say}
    if res.error:
        out["error"] = res.error
    return json.dumps(out)


class Agent:
    def __init__(self, brains: dict, registry: Registry, router: Router,
                 history_turns: int = 4, confidence_threshold: float = 0.6, memory: Memory | None = None):
        self.brains = brains  # {"local": LocalLLM, "cloud": GeminiLLM}
        self.registry = registry
        self.router = router
        self.history_turns = history_turns
        self.threshold = confidence_threshold
        self.memory = memory
        self.last_actions: list[int] = []  # action_log ids from the previous turn ("that's wrong" targets these)
        self.pending: gating.Pending | None = None
        self.turns: list[list[dict]] = []  # past turns: user msg, tool-call msgs, final reply
        self.down_until = {LOCAL: 0.0, CLOUD: 0.0}
        self.down_reason = {LOCAL: "", CLOUD: ""}
        router._cloud_available = self.cloud_ok  # routing follows live availability

    @property
    def history(self) -> list[dict]:
        return [m for turn in self.turns[-self.history_turns:] for m in turn]

    # ------------------------------------------------------------------ availability
    def configured(self, brain: str) -> bool:
        return brain in self.brains and self.brains[brain].available()

    def usable(self, brain: str) -> bool:
        return self.configured(brain) and time.time() >= self.down_until[brain]

    def cloud_ok(self) -> bool:
        return self.usable(CLOUD)

    def mark_down(self, brain: str, error: Exception | str) -> None:
        self.down_reason[brain] = _short_error(error)
        print(f"[agent] {BRAIN_NAME[brain]} failed: {str(error)[:500]}")
        # HTTP 400 = this particular request was rejected (a bug on our side), not an outage:
        # fall back for this message, but keep trying the brain for the next one.
        if "HTTP 400" not in str(error):
            self.down_until[brain] = time.time() + COOLDOWN_S

    def mark_up(self, brain: str) -> None:
        self.down_until[brain], self.down_reason[brain] = 0.0, ""

    def availability(self) -> dict:
        """'on' | 'unavailable' | 'no key' per brain, for the app's top bar."""
        out = {}
        for b in (LOCAL, CLOUD):
            if not self.configured(b):
                out[b] = {"state": "no key", "reason": ""}
            elif not self.usable(b):
                out[b] = {"state": "unavailable", "reason": self.down_reason[b],
                          "retry_in": max(0, int(self.down_until[b] - time.time()))}
            else:
                out[b] = {"state": "on", "reason": ""}
        return out

    def set_mode(self, mode: str) -> str:
        self.router.mode = mode
        msg = {LOCAL: "Okay, I'll stay offline and use the local model for everything.",
               CLOUD: "Okay, I'll use Gemini for everything.",
               "auto": "Okay, back to auto: quick commands stay local, harder ones go to Gemini."}[mode]
        if mode != LOCAL and not self.configured(CLOUD):
            msg += " Gemini has no API key yet, so I'll answer locally until one is added to config.toml."
        elif mode != LOCAL and not self.usable(CLOUD):
            msg += f" Gemini isn't reachable right now ({self.down_reason[CLOUD]}), so I'll answer locally until it is."
        return msg

    # ------------------------------------------------------------------ turn
    def handle(self, user_text: str) -> TurnTrace:
        trace = TurnTrace(user_text=user_text, request=user_text)
        if (mode := parse_mode_command(user_text)) is not None:
            self.pending = None
            trace.reply, trace.route_reason = self.set_mode(mode), f"switched to {MODE_LABEL[mode]} mode"
            trace.mode = mode
            return trace  # not stored in history: it's about AREIS, not the conversation

        prev_actions, self.last_actions = self.last_actions, []
        try:
            # 1. "no, I meant X" right after an action: fix it and remember the fix.
            if self.memory and prev_actions and not self.pending and (fix := self._correction_text(user_text)) is not None:
                self._start_correction(prev_actions[-1], fix, trace)
                return trace
            route = self._resume_pending(user_text, trace)
            if route is None:  # the pending answer fully handled this turn
                return trace
            # 2. Skills, then corrections, before any model reasons about it.
            if self.memory and not trace.from_pending and not trace.correction and self._from_memory(user_text, trace):
                return trace
            if self.memory and re.match(r"^\s*/skills?\b", user_text, re.I):
                names = [s["name"] for s in self.memory.skills(enabled_only=True)]
                trace.brain, trace.route_reason = MEMORY, "skill command"
                trace.reply = ("I don't have a skill by that name. " if re.match(r"^\s*/skill\s+\S", user_text, re.I)
                               else "") + (f"My skills: {', '.join(names)}." if names else
                                           "I haven't learned any skills yet.")
                return trace
            # 3. Full reasoning.
            trace.brain, trace.route_reason = route.brain, route.reason
            self._reason(route.brain, route.text, trace)
            return trace
        finally:
            self.last_actions = list(trace.action_ids)
            self._remember(trace)

    def _reason(self, brain: str, text: str, trace: TurnTrace) -> None:
        try:
            trace.reply = self._run_with_fallback(brain, text, trace)
        except Escalate as e:  # local fumbled the request; give it to Gemini
            trace.escalation, trace.exchange = str(e), []
            try:
                trace.reply = self._attempt(CLOUD, text, trace, allow_escalate=False)
            except LLMUnavailable as e2:
                self.mark_down(CLOUD, e2)
                trace.escalation += f"; Gemini unavailable ({self.down_reason[CLOUD]}), kept Local's answer"
                trace.exchange = []
                trace.reply = self._attempt(LOCAL, text, trace, allow_escalate=False)
        self._after_learning(trace)

    # ------------------------------------------------------------------ Phase 3: memory
    def _log(self, trace: TurnTrace, call: ToolCall, res: ToolResult) -> int | None:
        if not self.memory:
            return None
        mem = trace.memory or {}
        conf = gating.parse_confidence(call.arguments.get("confidence"))
        aid = self.memory.log_action(
            user_text=trace.request or trace.user_text, brain=trace.brain, source=trace.source, tool=call.name,
            args=call.arguments, outcome="success" if res.ok else "failed", confidence=conf, error=res.error or "",
            correction_id=mem.get("id") if mem.get("kind") == "correction" else None,
            skill_id=mem.get("id") if mem.get("kind") == "skill" else None, duration_ms=res.duration_ms)
        trace.action_ids.append(aid)
        return aid

    def _from_memory(self, user_text: str, trace: TurnTrace) -> bool:
        """Answer from a skill or a correction without asking a model. Leaves hints for the model otherwise."""
        look: Lookup = self.memory.lookup(user_text)
        trace.hints = look.hints
        m = look.replay
        if not m or not self.registry.get(m.tool):
            return False
        call = ToolCall(new_id(), m.tool, {**m.args, "confidence": 1.0})
        if self.registry.validate(call.name, call.arguments):
            return False
        trace.brain, trace.source = MEMORY, m.kind
        trace.memory = {"kind": m.kind, "mode": "replay", "id": m.id, "name": m.name, "trigger": m.trigger,
                        "reason": m.failure_reason}
        trace.route_reason = (f"skill '{m.name}'" if m.kind == "skill"
                              else f"your earlier correction of \"{m.trigger}\"")
        if self.registry.get(m.tool).risk == "high":  # learned or not, hard-to-undo actions still get a yes
            g = gating.Gate(False, 1.0, "confirm", f"Should I {self.registry.get(m.tool).summary(call.arguments)}?",
                            "high-risk tool", True)
            trace.reply = self._hold(user_text, LOCAL, g, call, trace)
            return True
        res = self._execute(call, trace)
        if m.kind == "skill":
            self.memory.record_skill_use(m.id, user_text, res.ok)
        elif (name := self.memory.record_correction_use(m.id, user_text, res.ok)):
            trace.learned = {"skill": name}
        trace.reply = res.say or ("Done." if res.ok else f"That didn't work: {res.error}")
        trace.reply_from_tools = True
        if trace.learned:
            trace.reply += " That correction has worked twice now, so I saved it as a skill."
        return True

    def _after_learning(self, trace: TurnTrace) -> None:
        """After reasoning: remember answered clarifications, and count followed correction hints."""
        if not self.memory or trace.correction:
            return
        if trace.clarified:
            # It asked "which one?" and the answer led to an action: next time, don't ask again.
            ok = [c for c in trace.tool_calls if c["result"]["ok"]]
            if ok and content(trace.clarified) - VERBS:
                c = ok[-1]
                cid = self.memory.add_correction(
                    user_text=trace.clarified, right_tool=c["name"], right_args=c["arguments"],
                    failure_reason="ambiguous_instruction", note=f"answered a clarifying question: {trace.user_text}")
                self.memory.link_action(trace.action_ids[-1], correction_id=cid)
                trace.learned = {"correction_id": cid, "reason": "ambiguous_instruction", "clarified": True}
            return
        if not trace.hints:
            return
        for call in trace.tool_calls:
            if not call["result"]["ok"]:
                continue
            for h in trace.hints:
                if same_action(h.tool, h.args, call["name"], call["arguments"]):
                    self.memory.link_action(trace.action_ids[-1], correction_id=h.id)
                    trace.memory = {"kind": "correction", "mode": "hint", "id": h.id, "trigger": h.trigger,
                                    "reason": h.failure_reason, "name": ""}
                    if (name := self.memory.record_correction_use(h.id, trace.request, True)):
                        trace.learned = {"skill": name}
                        trace.reply += " That correction has worked twice now, so I saved it as a skill."
                    return

    @staticmethod
    def _correction_text(text: str) -> str | None:
        """What the user says the right action is, '' if they only said it was wrong, None if not a correction."""
        m = CORRECTION.match(text)
        if not m:
            f = REFINEMENT.match(text)
            return (f.group("rest") or f.group("frag")).strip() if f else None
        rest = m.group("rest").strip()
        if re.fullmatch(r"(?:(?:that'?s|it'?s|its)\s+)?(?:fine|ok|okay|good|great|perfect|problem|worries|thanks?|"
                        r"thank you|all good|cool)\b.*", rest, re.I):
            return None  # "no problem", "nah that's fine"
        return rest

    def _start_correction(self, action_id: int, fix: str, trace: TurnTrace, reason: str | None = None) -> None:
        act = self.memory.mark_wrong(action_id)
        if not act:
            trace.reply = "I couldn't find that action anymore."
            return
        trace.correction = {"action": act, "reason": reason}
        trace.request, trace.source = act["user_text"], "user_correction"
        trace.route_reason = f"correcting what I did for \"{act['user_text']}\""
        if not (content(fix) - VERBS - {"no", "wrong"}):
            # Only "that's wrong": ask what the right action is; the answer finishes the correction.
            trace.brain = MEMORY
            self.pending = gating.Pending(act["user_text"], "correction", LOCAL, correction=trace.correction)
            trace.gate = {"tool": "-", "act": False, "confidence": None, "kind": "correction",
                          "reason": "you said the last action was wrong"}
            trace.reply = "Sorry about that. What should I have done instead?"
            return
        self._run_correction(fix, trace)

    def correct(self, action_id: int, fix: str, reason: str | None = None) -> TurnTrace:
        """Correction from the app's Wrong button: mark the action wrong and do the right one."""
        self.pending = None
        trace = TurnTrace(user_text=fix or "that was wrong")
        try:
            self._start_correction(action_id, fix or "", trace, reason=reason)
            return trace
        finally:
            self.last_actions = list(trace.action_ids)
            self._remember(trace)

    def _run_correction(self, fix: str, trace: TurnTrace) -> None:
        act = trace.correction["action"]
        trace.correction["fix"] = fix
        brain = CLOUD if self.router.mode != LOCAL and self.cloud_ok() else LOCAL
        msg = (f'(Correction) Earlier I asked: "{act["user_text"]}". You called {act["tool"]} with '
               f'{json.dumps(act["args"])}, which was wrong. What I actually want: "{fix}". '
               "Call the right tool now. Use the details I just gave.")
        trace.brain = brain
        self._reason(brain, msg, trace)
        if trace.learned and trace.learned.get("same"):
            trace.reply += " That's the same thing I did before, so I didn't save it. Could you say it differently?"
        elif trace.learned:
            trace.reply += " Got it, I'll remember that."
        elif not self.pending and not trace.tool_calls:
            trace.reply += " (Nothing was saved, since I didn't do anything.)"

    def _save_correction(self, trace: TurnTrace, call: ToolCall, res: ToolResult) -> None:
        corr = trace.correction
        if not res.ok or trace.learned:
            return
        act = corr["action"]
        if same_action(act["tool"], act["args"], call.name, call.arguments):
            trace.learned = {"same": True}
            return
        reason = corr.get("reason") or self._guess_reason(act, call)
        cid = self.memory.add_correction(user_text=act["user_text"], right_tool=call.name, right_args=call.arguments,
                                         failure_reason=reason, action_id=act["id"], wrong_tool=act["tool"],
                                         wrong_args=act["args"])
        trace.learned = {"correction_id": cid, "reason": reason}
        if trace.action_ids:
            self.memory.link_action(trace.action_ids[-1], correction_id=cid)

    def _guess_reason(self, act: dict, call: ToolCall) -> str:
        """Best guess at why it went wrong; the app lets you change it."""
        if act["tool"] != call.name:
            return "ambiguous_instruction"
        tool = self.registry.get(act["tool"])
        vague = tool and tool.ambiguity and tool.ambiguity(act["args"])
        if vague or len(content(act["user_text"]) - VERBS) <= 1:
            return "ambiguous_instruction"
        return "wrong_target"

    def _attempt(self, brain: str, text: str, trace: TurnTrace, allow_escalate: bool) -> str:
        trace.brain = brain
        reply = self._run(brain, text, trace, allow_escalate=allow_escalate)
        self.mark_up(brain)
        return reply

    def _run_with_fallback(self, brain: str, text: str, trace: TurnTrace) -> str:
        """Run on `brain`; if it's down, mark it and answer with the other one instead."""
        try:
            return self._attempt(brain, text, trace, allow_escalate=True)
        except LLMUnavailable as e:
            self.mark_down(brain, e)
            other = CLOUD if brain == LOCAL else LOCAL
            if not self.usable(other):
                raise LLMUnavailable(
                    f"{BRAIN_NAME[brain]} is unavailable ({self.down_reason[brain]}) and "
                    f"{BRAIN_NAME[other]} {'has no API key' if not self.configured(other) else 'is unavailable too'}."
                ) from e
            trace.escalation = (f"{BRAIN_NAME[brain]} unavailable ({self.down_reason[brain]}), "
                                f"answered with {BRAIN_NAME[other]}")
            trace.exchange = []
            try:
                return self._attempt(other, text, trace, allow_escalate=False)
            except LLMUnavailable as e2:
                self.mark_down(other, e2)
                raise LLMUnavailable(
                    f"{BRAIN_NAME[brain]} is unavailable ({self.down_reason[brain]}) and "
                    f"{BRAIN_NAME[other]} is unavailable too ({self.down_reason[other]})."
                ) from e2

    def _resume_pending(self, user_text: str, trace: TurnTrace) -> Route | None:
        """If the last turn asked a question, interpret this message as the answer."""
        if not self.pending:
            return self.router.decide(user_text)
        p, self.pending = self.pending, None
        answer = gating.classify_reply(user_text)
        trace.brain, trace.route_reason = p.brain, f"answer to a {p.kind} question"

        if p.kind == "correction":  # we asked "what should I have done instead?"
            trace.correction, trace.request, trace.source = p.correction, p.original_text, "user_correction"
            trace.from_pending = True
            if answer == "no":
                trace.brain, trace.reply = MEMORY, "Okay. I've marked it as wrong and won't do anything else."
                return None
            self._run_correction(user_text, trace)
            return None
        if answer == "new" and not p.correction:  # user moved on: drop the question, treat as a fresh request
            return self.router.decide(user_text)
        trace.request, trace.from_pending, trace.correction = p.original_text, True, p.correction
        if trace.correction:
            trace.source = "user_correction"
        if answer == "no":
            trace.reply = "Okay, I won't do that."
            return None
        if answer == "yes" and p.call is not None:
            trace.source = trace.source if trace.correction else "confirmed"
            res = self._execute(p.call, trace)
            trace.reply = res.say or ("Done." if res.ok else f"That didn't work: {res.error}")
            trace.reply_from_tools = bool(res.say)
            if trace.learned and not trace.learned.get("same"):
                trace.reply += " Got it, I'll remember that."
            return None
        if self.memory and not trace.correction:
            trace.hints = self.memory.lookup(p.original_text).hints
            if p.kind == "clarify":
                trace.clarified = p.original_text
        # Anything else is a clarification. Send it as-is: history already holds the original
        # request and our question. (Measured on Qwen 7B: the answer alone -> tool call 6/6;
        # "original + (user answered: ...)" -> 0/6, it just narrated "Playing X".)
        if trace.correction:  # a clarification inside a correction finishes the correction
            self._run_correction(user_text, trace)
            return None
        return Route(p.brain, trace.route_reason, user_text)

    def _remember(self, trace: TurnTrace) -> None:
        turn = [{"role": "user", "content": trace.user_text}, *trace.exchange]
        # When the reply only repeats the tool result ("Playing X on YouTube."), don't store it
        # as something the model said: a 7B model copies that line instead of calling the tool.
        if not trace.reply_from_tools:
            turn.append({"role": "assistant", "content": trace.reply})
        self.turns.append(turn)
        self.turns = self.turns[-self.history_turns:]

    def _execute(self, call: ToolCall, trace: TurnTrace) -> ToolResult:
        res = self.registry.dispatch(call.name, call.arguments)
        aid = self._log(trace, call, res)
        trace.tool_calls.append({"name": call.name, "arguments": call.arguments, "result": res.to_dict(),
                                 "action_id": aid})
        if trace.correction and self.memory:
            self._save_correction(trace, call, res)
        trace.exchange += [
            {"role": "assistant", "content": "", "tool_calls": [{"id": call.id, "type": "function",
             "function": {"name": call.name, "arguments": json.dumps(call.arguments)}}]},
            {"role": "tool", "tool_call_id": call.id, "content": _compact_result(res)},
        ]
        return res

    def _hold(self, text: str, brain_name: str, g: gating.Gate, call: ToolCall | None, trace: TurnTrace) -> str:
        trace.gate = {"tool": call.name if call else "-", "act": False, "confidence": round(g.confidence, 2),
                      "kind": g.kind, "reason": g.reason}
        self.pending = gating.Pending(trace.request if trace.from_pending or trace.correction else text,
                                      g.kind, brain_name,
                                      call if call and g.resumable and call.name != ASK_USER else None,
                                      correction=trace.correction)
        return g.spoken()

    def _repair_args(self, call: ToolCall, trace: TurnTrace) -> None:
        """A relative fix must keep what the request was about.

        "play hello" -> "no, the one by lionel richie": a 7B model sometimes searches the literal
        words "the one by lionel richie" (and plays a different song). If the new query lost the
        original request's target words, put them back: "hello lionel richie".
        """
        if trace.correction:
            original, fix = trace.correction["action"]["user_text"], trace.correction.get("fix", "")
        elif trace.clarified:
            original, fix = trace.clarified, trace.user_text
        else:
            return
        tool = self.registry.get(call.name)
        if not tool or not RELATIVE_FIX.search(fix or ""):
            return
        key = tool.primary_param()
        val = call.arguments.get(key) if key else None
        if not isinstance(val, str):
            return
        keep = content(original) - VERBS
        targets = [w for w in dict.fromkeys(tokens(original)) if w in keep]
        if not targets or any(t in content(val) for t in targets):
            return
        rest = [w for w in tokens(val) if w not in RELATIVE_FILLER]
        call.arguments[key] = " ".join(targets + rest)

    def _repeat_last(self, text: str, trace: TurnTrace) -> str | None:
        """Same words as an earlier successful action (not marked wrong): run that action again."""
        if not self.memory or trace.correction:
            return None
        prev = self.memory.last_success_for(text)
        if not prev or not self.registry.get(prev["tool"]):
            return None
        trace.source = "repeat"
        res = self._execute(ToolCall(new_id(), prev["tool"], {**prev["args"], "confidence": 1.0}), trace)
        trace.reply_from_tools = True
        return res.say or ("Done." if res.ok else f"That didn't work: {res.error}")

    def _request_tool(self, request: str):
        """The tool whose keywords the user's request mentions ("play ..." -> play_youtube), if any."""
        low = request.lower()
        for name in self.registry.names():
            tool = self.registry.get(name)
            if any(re.search(rf"\b{re.escape(k)}", low) for k in tool.keywords):
                return tool
        return None

    def _denied_tool(self, reply: str, request: str = ""):
        """The tool the model wrongly says it can't use, if any.

        Wrong if the refusal mentions what a real tool does ("I can't play songs"), or if it
        refuses a request that a real tool handles ("play that song" -> "I can't open websites").
        """
        if request and CANT_DO.search(reply):
            low_req = request.lower()
            for name in self.registry.names():
                tool = self.registry.get(name)
                if any(re.search(rf"\b{re.escape(k)}", low_req) for k in tool.keywords):
                    return tool
        # Only the sentence that says "can't" counts: "I can't open websites. I can play videos." is fine.
        for sentence in re.split(r"(?<=[.!?])\s+|,\s*but\s+", reply):
            if not CANT_DO.search(sentence):
                continue
            low = sentence.lower()
            for name in self.registry.names():
                tool = self.registry.get(name)
                if any(re.search(rf"\b{re.escape(k)}", low) for k in tool.keywords):
                    return tool
        return None

    # ------------------------------------------------------------------ brain loop
    def _run(self, brain_name: str, text: str, trace: TurnTrace, allow_escalate: bool) -> str:
        brain = self.brains[brain_name]
        system = SYSTEM_PROMPT
        if trace.hints:  # Phase 3: similar requests the user corrected before
            system += ("\nThe user corrected you on similar requests before. Follow these when they apply:\n"
                       + "\n".join(h.hint_text() for h in trace.hints))
        messages = [{"role": "system", "content": system}, *self.history,
                    {"role": "user", "content": text}]
        # The user just told us what they want: only ask again if it's really unclear.
        threshold = min(self.threshold, 0.35) if trace.correction else self.threshold
        tools = self.registry.schemas()
        nudged = False

        for _ in range(MAX_STEPS):
            start = time.perf_counter()
            result = brain.chat(messages, tools=tools)
            trace.llm_ms.append((brain_name, int((time.perf_counter() - start) * 1000)))

            if not result.tool_calls:
                reply = result.content.strip() or "Sorry, I didn't get a response."
                action_request = bool(self._request_tool(text) or PC_ACTION.search(text) or trace.from_pending
                                      or trace.correction)
                if ACTION_CLAIM.search(reply) and not trace.tool_calls and action_request:
                    # The model said it did something without calling a tool.
                    if not nudged:
                        nudged = True
                        messages += [{"role": "assistant", "content": reply},
                                     {"role": "user", "content": NO_TOOL_NUDGE}]
                        continue
                    if brain_name == LOCAL and allow_escalate and self.cloud_ok():
                        raise Escalate("local model claimed an action without calling a tool")
                    if (again := self._repeat_last(text, trace)) is not None:
                        return again  # "play despacito" twice: the model just echoed its last answer
                    return "Sorry, I didn't manage to do that. Could you rephrase it?"
                wrong_cant = self._denied_tool(reply, text) if not trace.tool_calls else None
                if wrong_cant and not nudged:
                    # "I can't play songs" - but play_youtube exists. Remind it once and retry.
                    nudged = True
                    messages += [{"role": "assistant", "content": reply},
                                 {"role": "user", "content": f"(Note from the system: you DO have the {wrong_cant.name} "
                                  f"tool: {wrong_cant.description} If the user wants that, call it, or call ask_user "
                                  "if you need more details.)"}]
                    continue
                if (not nudged and not trace.tool_calls and not CANT_DO.search(reply) and not trace.correction
                        and not trace.from_pending
                        and PC_ACTION.search(text) and not self._request_tool(text)):
                    # "send an email to my boss" -> "Sure, what should it say?": it has no email tool.
                    nudged = True
                    messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": CANT_NUDGE}]
                    continue
                asks_permission = (reply.endswith("?") and PERMISSION_Q.search(reply)  # a yes/no "shall I?", not "which one?"
                                   and not re.search(r"\b(which|what|who|specify|tell me)\b", reply, re.I))
                if asks_permission and not nudged and not trace.tool_calls and self._request_tool(text):
                    # "Shall I play Shape of You?" after "play shape of you": the user already said so.
                    nudged = True
                    messages += [{"role": "assistant", "content": reply},
                                 {"role": "user", "content": ALREADY_ASKED_NUDGE}]
                    continue
                if (reply.endswith("?") and not trace.tool_calls and not CANT_DO.search(reply)
                        and (self._request_tool(text) or trace.from_pending or trace.correction)
                        and not GENERIC_OFFER.search(_last_sentence(reply))):
                    # A plain-text clarifying question: route it through the gate like ask_user.
                    g = gating.Gate(False, 0.3, "clarify", reply, "model asked in plain text")
                    trace.gate = {"tool": "-", "act": False, "confidence": None, "kind": "clarify",
                                  "reason": g.reason}
                    self.pending = gating.Pending(trace.request if trace.from_pending or trace.correction else text,
                                                  "clarify", brain_name, correction=trace.correction)
                    lead = "" if reply.lower().startswith(("i'm not sure", "i am not sure")) else \
                        "I'm not sure enough to act yet. "
                    return lead + reply
                return reply

            errors = [e for c in result.tool_calls if (e := self.registry.validate(c.name, c.arguments))]
            if errors and brain_name == LOCAL and allow_escalate and self.cloud_ok():
                raise Escalate(f"local model made a bad tool call ({errors[0]})")

            asks = [c for c in result.tool_calls if c.name == ASK_USER]
            if (asks and not nudged and not trace.correction and not trace.from_pending
                    and PC_ACTION.search(text) and not self._request_tool(text)):
                # A clarifying question about something no tool can do ("which LeetCode page?").
                nudged = True
                messages += [{"role": "assistant", "content": str(asks[0].arguments.get("question", "")) or "?"},
                             {"role": "user", "content": CANT_NUDGE}]
                continue
            for call in result.tool_calls:
                self._repair_args(call, trace)
            # Gate every valid call before anything runs.
            for call in result.tool_calls:
                if self.registry.validate(call.name, call.arguments):
                    continue  # dispatch returns the error to the model below
                g = gating.check(self.registry, call, threshold)
                if not g.act:
                    return self._hold(text, brain_name, g, call, trace)
                trace.gate = {"tool": call.name, "act": True, "confidence": round(g.confidence, 2),
                              "kind": "", "reason": g.reason}

            messages.append({
                "role": "assistant",
                "content": result.content or "",
                "tool_calls": [{"id": c.id, "type": "function",
                                "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                               for c in result.tool_calls],
                **result.passthrough,
            })
            results: list[ToolResult] = []
            for call in result.tool_calls:
                res = self._execute(call, trace)
                results.append(res)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(res.to_dict())})

            # Tools that already know what to tell the user skip the next model call.
            if all(r.say for r in results):
                trace.reply_from_tools = True
                return " ".join(r.say for r in results)
        return "I got stuck in a loop of tool calls, so I stopped."
