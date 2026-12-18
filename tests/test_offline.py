r"""Offline tests: no llama-server, no Gemini key, no browser opened.

    .\.venv\Scripts\python.exe tests\test_offline.py
"""
from __future__ import annotations

import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

opened: list[str] = []
webbrowser.open = lambda url, *a, **k: opened.append(url)  # never open a real browser

from areis import gating  # noqa: E402
from areis.agent import Agent  # noqa: E402
from areis.llm.base import ChatResult, LLMUnavailable, ToolCall  # noqa: E402
from areis.llm.gemini import GeminiLLM, to_gemini  # noqa: E402
from areis.router import CLOUD, LOCAL, Router  # noqa: E402
from areis.tools import HIGH_RISK, Registry, Tool, ToolResult, default_registry  # noqa: E402

failures = 0


def expect(label, cond, detail=""):
    global failures
    print(("  ok   " if cond else "  FAIL ") + label + ("" if cond else f"  -> {detail}"))
    failures += 0 if cond else 1


# ---------------------------------------------------------------- router
print("router")
r = Router({"long_request_words": 15}, cloud_available=True)
cases = [
    ("play blinding lights by the weeknd on youtube", LOCAL),
    ("play lofi hip hop", LOCAL),
    ("explain the difference between a process and a thread", CLOUD),
    ("why is the sky blue", CLOUD),
    ("pick something good to focus to and play it", CLOUD),
    ("play some jazz and then open my email", CLOUD),
    ("I have an exam tomorrow morning and I need some background music that keeps me awake but not distracted", CLOUD),
    ("/local explain recursion", LOCAL),
    ("/cloud play despacito", CLOUD),
]
for text, want in cases:
    got = r.decide(text)
    expect(f"{text[:50]!r} -> {want}", got.brain == want, f"{got.brain} ({got.reason})")
r_nokey = Router({}, cloud_available=False)
expect("no key -> always local", r_nokey.decide("explain quantum computing").brain == LOCAL)

# ---------------------------------------------------------------- gating
print("gating")
reg = default_registry()
reg.register(Tool("delete_file", "Delete a file.", {"type": "object", "properties": {"path": {"type": "string"}},
                                                     "required": ["path"]},
                  fn=lambda path: ToolResult(ok=True, say=f"Deleted {path}."), risk=HIGH_RISK,
                  describe=lambda a: f"permanently delete {a['path']}"))
T = 0.6
g = gating.check(reg, ToolCall("1", "play_youtube", {"query": "blinding lights the weeknd", "confidence": 0.95}), T)
expect("specific query, high confidence -> act", g.act, g)
g = gating.check(reg, ToolCall("1", "play_youtube", {"query": "that song", "confidence": 0.95}), T)
expect("'that song' -> clarify despite 0.95 from model", not g.act and g.kind == "clarify" and g.confidence <= 0.3, g)
g = gating.check(reg, ToolCall("1", "play_youtube", {"query": "my favorite music"}), T)
expect("'my favorite music' -> clarify", not g.act and g.kind == "clarify", g)
g = gating.check(reg, ToolCall("1", "play_youtube", {"query": "hello adele", "confidence": 0.4}), T)
expect("low model confidence -> clarify, resumable", not g.act and g.resumable, g)
g = gating.check(reg, ToolCall("1", "play_youtube", {"query": "hello adele", "confidence": 85}), T)
expect("confidence given in percent (85) -> act", g.act, g)
g = gating.check(reg, ToolCall("1", "delete_file", {"path": "C:/x.txt", "confidence": 0.99}), T)
expect("high-risk tool -> confirm even at 0.99", not g.act and g.kind == "confirm", g)
g = gating.check(reg, ToolCall("1", "ask_user", {"question": "Which Hello, Adele or Lionel Richie?"}), T)
expect("model calls ask_user -> clarify", not g.act and "Adele" in g.question, g)
for text, want in [("yes", "yes"), ("yeah go ahead", "yes"), ("yes, do it", "yes"), ("go ahead", "yes"), ("no", "no"),
                   ("cancel that", "no"), ("the one by adele", "other"), ("play despacito", "new"), ("explain recursion", "new"), ("no thanks", "no"), ("nope.", "no"), ("never mind", "no"), ("dont do it", "no"), ("no im telling you to open leetcode website", "other"), ("no, the one by adele", "other")]:
    expect(f"reply {text!r} -> {want}", gating.classify_reply(text) == want, gating.classify_reply(text))


# ---------------------------------------------------------------- agent with scripted brains
class Scripted:
    def __init__(self, name, replies, available=True):
        self.name, self.replies, self._avail, self.calls = name, list(replies), available, []

    def available(self):
        return self._avail

    def chat(self, messages, tools=None):
        self.calls.append([dict(m) for m in messages])
        nxt = self.replies.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def call(name, **args):
    return ChatResult("", [ToolCall("c1", name, args)])


print("agent: confirm flow on a high-risk tool")
local = Scripted(LOCAL, [call("delete_file", path="C:/x.txt", confidence=0.99)])
agent = Agent({LOCAL: local, CLOUD: Scripted(CLOUD, [], available=False)}, reg, Router({}, False))
t = agent.handle("delete x.txt")
expect("asks before deleting", "Should I go ahead" in t.reply and not t.tool_calls, t.reply)
t = agent.handle("yes")
expect("'yes' runs the held-back call", t.tool_calls and t.tool_calls[0]["name"] == "delete_file", t)

print("agent: clarify flow")
local = Scripted(LOCAL, [call("play_youtube", query="that song", confidence=0.9),
                         call("play_youtube", query="blinding lights the weeknd", confidence=0.95)])
agent = Agent({LOCAL: local, CLOUD: Scripted(CLOUD, [], available=False)}, reg, Router({}, False))
t = agent.handle("play that song")
expect("vague request -> states confidence + asks", t.reply.startswith("I'm about 30% sure") and not opened, t.reply)
t = agent.handle("blinding lights by the weeknd")
expect("answer sent with the question in history", local.calls[-1][-2]["content"].startswith("I'm about 30%"),
       local.calls[-1][-1])
expect("then it plays", t.tool_calls and t.tool_calls[0]["result"]["ok"] and opened, t)

print("agent: escalation")
opened.clear()
local = Scripted(LOCAL, [call("play_spotify", query="x")])
cloud = Scripted(CLOUD, [call("play_youtube", query="lofi hip hop radio", confidence=0.9)])
agent = Agent({LOCAL: local, CLOUD: cloud}, reg, Router({}, True))
t = agent.handle("play lofi")
expect("bad local tool call -> retried on cloud", t.brain == CLOUD and "bad tool call" in t.escalation, t)
local = Scripted(LOCAL, [ChatResult("Hello!")])
cloud = Scripted(CLOUD, [LLMUnavailable("HTTP 429 quota")])
agent = Agent({LOCAL: local, CLOUD: cloud}, reg, Router({}, True))
t = agent.handle("explain recursion")
expect("cloud quota error -> falls back to local", t.brain == LOCAL and "quota" in t.escalation, t)

print("made-up actions / can't-do replies")
from areis.agent import ACTION_CLAIM, CANT_DO  # noqa: E402

for text, want in [("Brave browser is opening with LeetCode website.", True), ("Playing Despacito now.", True),
                   ("I've opened LeetCode for you.", True), ("I'm opening it now.", True), ("Sure, let's open the LeetCode website in your browser.", True), ("I need to use the tool first. Let me do that now.", True), ("There was an issue. Let's try that again: Playing The Weeknd.", True), ("I'll play it for you.", True),
                   ("I can't open websites yet. I can only play videos on YouTube.", False),
                   ("A thread is the smallest unit of execution.", False)]:
    expect(f"claims an action: {text[:45]!r} -> {want}", bool(ACTION_CLAIM.search(text)) == want)
expect("can't-do reply recognised", bool(CANT_DO.search("I can't open websites yet. Want me to play something?")))
local = Scripted(LOCAL, [ChatResult("I can't open websites yet, but I can play YouTube videos. Want one?")])
agent = Agent({LOCAL: local, CLOUD: Scripted(CLOUD, [], available=False)}, reg, Router({}, False))
t = agent.handle("open leetcode")
expect("can't-do question isn't dressed up as low confidence", not t.reply.startswith("I'm not sure") and agent.pending is None,
       t.reply)

agent = Agent({LOCAL: Scripted(LOCAL, []), CLOUD: Scripted(CLOUD, [], available=False)}, reg, Router({}, False))
for text, want in [("I can't play songs directly. You can search YouTube yourself.", "play_youtube"),
                   ("I can't open websites yet. I can only play videos on YouTube.", None),
                   ("I can't open websites yet, but I can play videos on YouTube.", None)]:
    got = agent._denied_tool(text)
    expect(f"wrong can't-do detected: {text[:42]!r} -> {want}", (got.name if got else None) == want, got)
expect("refusing 'play that song' is caught", agent._denied_tool(
    "I can't open websites or apps yet. You can go to YouTube yourself.", "play that song") is not None)
expect("refusing 'open leetcode' is fine", agent._denied_tool(
    "I can't open websites or apps yet. I can play videos on YouTube.", "open leetcode") is None)
local = Scripted(LOCAL, [ChatResult("I can't play songs directly."),
                         call("play_youtube", query="blinding lights the weeknd", confidence=0.9)])
agent = Agent({LOCAL: local, CLOUD: Scripted(CLOUD, [], available=False)}, reg, Router({}, False))
t = agent.handle("play blinding lights")
expect("'I can't play songs' -> reminded, then it plays", t.tool_calls and t.tool_calls[0]["name"] == "play_youtube", t.reply)

print("modes + availability")
from areis.router import AUTO, parse_mode_command  # noqa: E402

for text, want in [("use gemini", CLOUD), ("switch to offline mode", LOCAL), ("go online", CLOUD),
                   ("switch to auto", AUTO), ("/mode local", LOCAL), ("use the cloud", CLOUD),
                   ("use gemini to explain recursion", None), ("play offline by someone", None)]:
    expect(f"mode command {text!r} -> {want}", parse_mode_command(text) == want, parse_mode_command(text))

r_local = Router({}, cloud_available=True, mode=LOCAL)
expect("Local mode keeps open-ended requests local", r_local.decide("explain recursion").brain == LOCAL)
r_cloud = Router({}, cloud_available=True, mode=CLOUD)
expect("Gemini mode sends simple commands to Gemini", r_cloud.decide("play despacito").brain == CLOUD)
expect("Gemini mode falls back when Gemini is unavailable",
       Router({}, cloud_available=False, mode=CLOUD).decide("play despacito").brain == LOCAL)

local = Scripted(LOCAL, [ChatResult("Local answer."), ChatResult("Local again.")])
cloud = Scripted(CLOUD, [LLMUnavailable("Gemini request failed: ReadTimeout")])
agent = Agent({LOCAL: local, CLOUD: cloud}, reg, Router({}, True))
t = agent.handle("explain recursion")
expect("Gemini timeout -> answered by Local, labelled", t.brain == LOCAL and t.escalation.startswith("Gemini unavailable (timed out)"),
       (t.brain, t.escalation))
expect("Gemini shown as unavailable", agent.availability()[CLOUD]["state"] == "unavailable", agent.availability())
t = agent.handle("explain closures")
expect("during cooldown: routed straight to Local, Gemini not retried",
       t.brain == LOCAL and len(cloud.calls) == 1 and "isn't available" in t.route_reason, (t.route_reason, len(cloud.calls)))
agent.mark_up(CLOUD)
expect("back on after a successful check", agent.availability()[CLOUD]["state"] == "on")

t = agent.handle("use gemini")
expect("'use gemini' switches mode, no model call", t.mode == CLOUD and agent.router.mode == CLOUD and "Gemini" in t.reply, t)
local = Scripted(LOCAL, [LLMUnavailable("Can't reach llama-server at x")])
cloud = Scripted(CLOUD, [LLMUnavailable("Gemini returned HTTP 429: quota")])
agent = Agent({LOCAL: local, CLOUD: cloud}, reg, Router({}, True))
try:
    agent.handle("play despacito")
    expect("both down -> clear error", False, "no error raised")
except LLMUnavailable as e:
    expect("both down -> clear error naming both", "Local is unavailable (local model not running)" in str(e)
           and "Gemini is unavailable too" in str(e), str(e))

# ---------------------------------------------------------------- gemini wire format against a fake server
print("gemini client (fake server)")
seen: list[dict] = []


class FakeGemini(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        seen.append({"path": self.path, "key": self.headers.get("x-goog-api-key"), "body": body})
        last = body["contents"][-1]["parts"][-1]
        if "functionResponse" in last:
            parts = [{"text": "Done, it's playing."}]
        else:
            parts = [{"functionCall": {"name": "play_youtube",
                                       "args": {"query": "bohemian rhapsody queen", "confidence": 0.9}},
                      "thoughtSignature": "SIG123"}]
        out = json.dumps({"candidates": [{"content": {"role": "model", "parts": parts}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)


srv = HTTPServer(("127.0.0.1", 18081), FakeGemini)
threading.Thread(target=srv.serve_forever, daemon=True).start()
gem = GeminiLLM({"api_key": "TESTKEY", "model": "gemini-test", "base_url": "http://127.0.0.1:18081/v1beta"})
res = gem.chat([{"role": "system", "content": "sys"}, {"role": "user", "content": "play bohemian rhapsody"}],
               tools=reg.schemas())
req = seen[-1]
expect("POSTs to models/<model>:generateContent with key header",
       req["path"] == "/v1beta/models/gemini-test:generateContent" and req["key"] == "TESTKEY", req["path"])
expect("system prompt -> systemInstruction", req["body"]["systemInstruction"]["parts"][0]["text"] == "sys")
decl = req["body"]["tools"][0]["functionDeclarations"][0]
expect("schema types upper-cased for Gemini", decl["parameters"]["type"] == "OBJECT"
       and decl["parameters"]["properties"]["query"]["type"] == "STRING", decl)
expect("functionCall parsed", res.tool_calls and res.tool_calls[0].arguments["query"] == "bohemian rhapsody queen")

body = to_gemini([{"role": "user", "content": "play x"},
                  {"role": "assistant", "content": "", "tool_calls": [{"id": "h1", "type": "function", "function": {
                      "name": "play_youtube", "arguments": json.dumps({"query": "x", "confidence": 1})}}]},
                  {"role": "tool", "tool_call_id": "h1", "content": json.dumps({"ok": True, "say": "Playing X."})},
                  {"role": "user", "content": "now something else"}], reg.schemas())
flat = json.dumps(body["contents"])
expect("local tool calls in history sent to Gemini as text (no unsigned functionCall)",
       "functionCall" not in flat and "functionResponse" not in flat and "Playing X." in flat
       and [c["role"] for c in body["contents"]] == ["user", "model", "user"], body["contents"])

# full agent turn through the fake Gemini, forcing a second model call (tool result without `say`)
reg2 = Registry()
reg2.register(Tool("play_youtube", "Play.", {"type": "object", "properties": {"query": {"type": "string"}},
                                             "required": ["query"]}, fn=lambda query: ToolResult(ok=True)))
agent = Agent({LOCAL: Scripted(LOCAL, []), CLOUD: gem}, reg2, Router({}, True))
t = agent.handle("/cloud play bohemian rhapsody")
follow = seen[-1]["body"]["contents"]
expect("thought signature echoed back on follow-up", follow[-2]["parts"][0].get("thoughtSignature") == "SIG123",
       follow[-2])
expect("tool result sent as functionResponse", "functionResponse" in follow[-1]["parts"][0], follow[-1])
expect("final reply from Gemini text", t.reply == "Done, it's playing." and t.brain == CLOUD, t.reply)
srv.shutdown()

local = Scripted(LOCAL, [ChatResult("Local answer.")])
cloud = Scripted(CLOUD, [LLMUnavailable("Gemini returned HTTP 400: bad request"), ChatResult("Gemini answer.")])
agent = Agent({LOCAL: local, CLOUD: cloud}, reg, Router({}, True))
t1 = agent.handle("explain recursion")
t2 = agent.handle("explain closures")
expect("HTTP 400 falls back once but doesn't take Gemini offline", t1.brain == LOCAL and t2.brain == CLOUD,
       (t1.escalation, t2.brain))

print(f"\n{'ALL PASSED' if not failures else f'{failures} FAILED'}")
sys.exit(1 if failures else 0)
