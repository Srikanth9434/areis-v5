r"""Phase 3 offline tests: action log, corrections, skills. No models, no network, no browser.

    .\.venv\Scripts\python.exe tests\test_memory.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from areis.agent import MEMORY, Agent  # noqa: E402
from areis.llm.base import ChatResult, ToolCall  # noqa: E402
from areis.memory import Memory, replay_ok, similarity  # noqa: E402
from areis.router import CLOUD, LOCAL, Router  # noqa: E402
from areis.tools import HIGH_RISK, Registry, Tool, ToolResult  # noqa: E402
from areis.tools.youtube import youtube_ambiguity  # noqa: E402

failures = 0


def expect(label, cond, detail=""):
    global failures
    print(("  ok   " if cond else "  FAIL ") + label + ("" if cond else f"  -> {detail}"))
    failures += 0 if cond else 1


played: list[str] = []


def fake_play(query: str) -> ToolResult:
    if query == "BROKEN":
        return ToolResult(ok=False, error="no results")
    played.append(query)
    return ToolResult(ok=True, say=f"Playing {query}.", data={"url": "https://youtube.test/" + query})


def make_registry() -> Registry:
    reg = Registry()
    reg.register(Tool("play_youtube", "Search YouTube and play the top video.",
                      {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                      fn=fake_play, ambiguity=youtube_ambiguity, keywords=("play", "song", "music", "video", "youtube"),
                      describe=lambda a: f"play '{a.get('query', '')}' on YouTube"))
    reg.register(Tool("send_message", "Send a message.",
                      {"type": "object", "properties": {"to": {"type": "string"}, "text": {"type": "string"}},
                       "required": ["to", "text"]},
                      fn=lambda to, text: ToolResult(ok=True, say=f"Sent to {to}."), risk=HIGH_RISK,
                      describe=lambda a: f"send '{a.get('text')}' to {a.get('to')}"))
    return reg


class Scripted:
    """A fake brain that replays scripted results and records what it was sent."""

    def __init__(self, name, replies, available=True):
        self.name, self.replies, self._avail, self.calls = name, list(replies), available, []

    def available(self):
        return self._avail

    def chat(self, messages, tools=None):
        self.calls.append([dict(m) for m in messages])
        if not self.replies:
            raise AssertionError(f"{self.name} brain was called but has no scripted reply left")
        r = self.replies.pop(0)
        return r


def call(name, **args):
    return ChatResult("", [ToolCall("c1", name, args)])


def fresh(local_replies=(), cloud_replies=None, mode="local"):
    mem = Memory(":memory:")
    local = Scripted(LOCAL, local_replies)
    cloud = Scripted(CLOUD, cloud_replies or [], available=cloud_replies is not None)
    router = Router({"mode": mode}, cloud_available=cloud_replies is not None)
    return Agent({LOCAL: local, CLOUD: cloud}, make_registry(), router, memory=mem), local, cloud, mem


# ---------------------------------------------------------------- matching rules
print("matching")
args = {"query": "hello lionel richie"}
for req, trig, want in [
    ("play hello", "play hello", True),
    ("play hello please", "play hello", True),
    ("can you play hello", "play hello", True),
    ("put on hello", "play hello", True),
    ("hello", "play hello", True),
    ("play hello on youtube", "play hello", True),
    ("play hello lionel richie", "play hello", True),
    ("play hello by adele", "play hello", False),        # new information: adele
    ("play hello world tutorial", "play hello", False),
    ("who sang hello", "play hello", False),
    ("play goodbye", "play hello", False),
    ("play that song", "play that song", False),         # no target words: depends on context
    ("play it again", "play it", False),
]:
    expect(f"replay {req!r} from correction of {trig!r} -> {want}", replay_ok(req, trig, args) == want)
expect("similarity: same words, different order", similarity("play hello adele", "adele hello play") > 0.9)
expect("similarity: unrelated", similarity("play hello", "explain recursion") < 0.3)

# ---------------------------------------------------------------- the main Phase 3 story
print("story: wrong once, corrected, reused, promoted to a skill")
agent, local, cloud, mem = fresh([
    call("play_youtube", query="hello adele", confidence=0.9),                 # 1 wrong guess
    call("play_youtube", query="hello lionel richie", confidence=0.9),         # 2 the correction run
])
t = agent.handle("play hello")
expect("1. first try is reasoned by the model", t.brain == LOCAL and t.source == "reasoning" and played[-1] == "hello adele",
       (t.brain, t.source, played))
expect("   and logged to action_log", len(t.action_ids) == 1 and mem.action(t.action_ids[0])["outcome"] == "success")
wrong_id = t.action_ids[0]

t = agent.handle("no, I meant the one by lionel richie")
expect("2. 'no, I meant ...' is treated as a correction", t.source == "user_correction" and t.learned
       and t.learned.get("correction_id"), (t.source, t.learned, t.reply))
expect("   the wrong action is marked wrong", mem.action(wrong_id)["outcome"] == "wrong")
expect("   the right action ran", played[-1] == "hello lionel richie", played)
expect("   the model was told what went wrong", "hello adele" in local.calls[-1][-1]["content"]
       and "lionel richie" in local.calls[-1][-1]["content"], local.calls[-1][-1]["content"])
c = mem.corrections()[0]
expect("   correction stored with trigger, right action and a reason tag",
       c["user_text"] == "play hello" and c["right_args"] == {"query": "hello lionel richie"}
       and c["failure_reason"] == "ambiguous_instruction", c)

n_calls = len(local.calls)
t = agent.handle("play hello please")
expect("3. similar request -> correction replayed, no model call", t.brain == MEMORY and t.source == "correction"
       and len(local.calls) == n_calls and played[-1] == "hello lionel richie", (t.brain, t.source, played[-1]))
expect("   success counted (1/2), not a skill yet", mem.correction(c["id"])["successes"] == 1 and not mem.skills())

t = agent.handle("can you play hello")
expect("4. second success -> promoted to a named skill", t.learned and t.learned.get("skill") and mem.skills(),
       (t.learned, mem.skills()))
skill = mem.skills()[0]
expect(f"   skill name is readable: {skill['name']!r}", skill["name"].startswith("play_hello_lionel_richie"))
expect("   reply says it learned", "skill" in t.reply, t.reply)

t = agent.handle("hello")
expect("5. next time the skill answers directly", t.source == "skill" and t.brain == MEMORY
       and len(local.calls) == n_calls, (t.source, t.brain))
expect("   skill use counted", mem.skill(skill["id"])["uses"] == 1)
t = agent.handle(f"/skill {skill['name']}")
expect("   skills are callable by name", t.source == "skill", (t.source, t.reply))

print("story: new information is NOT overridden by memory")
local.replies = [call("play_youtube", query="hello adele", confidence=0.95)]
t = agent.handle("play hello by adele")
expect("'play hello by adele' goes to the model, not the skill", t.source == "reasoning" and played[-1] == "hello adele",
       (t.source, played[-1]))

print("story: a skill that turns out wrong gets disabled and replaced")
local.replies = [call("play_youtube", query="hello by evanescence", confidence=0.9)]
agent.handle("play hello")                         # skill runs (Lionel Richie)
t = agent.handle("wrong, it should be hello by evanescence")
expect("correcting a skill's action disables that skill", not mem.skill(skill["id"])["enabled"], mem.skill(skill["id"]))
expect("and saves the new correction", t.learned and t.learned.get("correction_id"), t.learned)
t = agent.handle("play hello")
expect("next 'play hello' uses the new correction", played[-1] == "hello by evanescence" and t.source == "correction",
       (played[-1], t.source))

# ---------------------------------------------------------------- correction variants
print("'that's wrong' with no details -> asks, then learns from the answer")
agent, local, cloud, mem = fresh([call("play_youtube", query="numb linkin park", confidence=0.9),
                                  call("play_youtube", query="numb linkin park live", confidence=0.9)])
agent.handle("play numb")
t = agent.handle("that's wrong")
expect("asks what the right action is", "instead" in t.reply and agent.pending and agent.pending.kind == "correction",
       t.reply)
t = agent.handle("play the live version")
expect("the answer finishes the correction", t.learned and played[-1] == "numb linkin park live", (t.learned, played))
expect("trigger is the original request", mem.corrections()[0]["user_text"] == "play numb")

agent, local, cloud, mem = fresh([call("play_youtube", query="numb", confidence=0.9)])
agent.handle("play numb")
agent.handle("that's wrong")
t = agent.handle("no")
expect("'that's wrong' then 'no' -> just marked wrong, nothing saved", not mem.corrections()
       and mem.stats()["wrong"] == 1, (t.reply, mem.stats()))

print("not corrections")
agent, local, cloud, mem = fresh([call("play_youtube", query="numb linkin park", confidence=0.9),
                                  ChatResult("You're welcome!")])
agent.handle("play numb")
t = agent.handle("no problem, thanks")
expect("'no problem, thanks' after an action is not a correction", t.source == "reasoning" and mem.stats()["wrong"] == 0,
       (t.source, mem.stats()))
agent, local, cloud, mem = fresh([ChatResult("Recursion is when a function calls itself."),
                                  ChatResult("Sure. Which part?")])
agent.handle("explain recursion")
t = agent.handle("no I meant in python")
expect("'no I meant...' after an answer (no action) is a normal follow-up", t.source == "reasoning"
       and not mem.corrections(), t.source)

print("correction that repeats the same wrong action is not saved")
agent, local, cloud, mem = fresh([call("play_youtube", query="numb", confidence=0.9),
                                  call("play_youtube", query="numb", confidence=0.9)])
agent.handle("play numb")
t = agent.handle("no, the right numb")
expect("same action -> nothing saved, says so", not mem.corrections() and "same thing" in t.reply, t.reply)

print("correction via the app button (agent.correct)")
agent, local, cloud, mem = fresh([call("play_youtube", query="believer", confidence=0.9),
                                  call("play_youtube", query="believer imagine dragons", confidence=0.9)])
t = agent.handle("play believer")
t2 = agent.correct(t.action_ids[0], "believer by imagine dragons", reason="wrong_target")
expect("button correction saved with the chosen reason", mem.corrections()[0]["failure_reason"] == "wrong_target"
       and played[-1] == "believer imagine dragons", (mem.corrections(), played))

print("correction prefers Gemini when it's available")
agent, local, cloud, mem = fresh([call("play_youtube", query="believer", confidence=0.9)],
                                 [call("play_youtube", query="believer imagine dragons", confidence=0.9)], mode="auto")
agent.handle("play believer")
t = agent.handle("no, the imagine dragons one")
expect("correction run by Gemini", t.brain == CLOUD and played[-1] == "believer imagine dragons", (t.brain, played))

print("correction with a clarifying question in the middle")
agent, local, cloud, mem = fresh([call("play_youtube", query="hello adele", confidence=0.9),
                                  call("ask_user", question="Which version?"),
                                  call("play_youtube", query="hello lionel richie", confidence=0.9)])
agent.handle("play hello")
t = agent.handle("no not that one")
t2 = agent.handle("lionel richie")
expect("model asked during the correction, answer still saved as the correction",
       t2.learned and mem.corrections() and mem.corrections()[0]["user_text"] == "play hello",
       (t.reply, t2.reply, t2.learned))

print("hints: looser matches go to the model as hints, and following one counts")
agent, local, cloud, mem = fresh([call("play_youtube", query="shape of you", confidence=0.9),
                                  call("play_youtube", query="shape of you acoustic", confidence=0.9),
                                  call("play_youtube", query="shape of you acoustic", confidence=0.9)])
agent.handle("play shape of you")
agent.handle("no, the acoustic version")
mem.set_reason(mem.corrections()[0]["id"], "stale_state")  # stale_state: never replayed blindly
t = agent.handle("play shape of you")
sys_prompt = local.calls[-1][0]["content"]
expect("stale_state correction is a hint, not a replay", t.source == "reasoning" and "corrected you" in sys_prompt,
       (t.source, sys_prompt[-200:]))
expect("following the hint counts as a success", mem.corrections()[0]["successes"] == 1, mem.corrections()[0])

print("failed tool doesn't count as success")
agent, local, cloud, mem = fresh([call("play_youtube", query="x", confidence=0.9),
                                  call("play_youtube", query="lofi beats", confidence=0.9)])
agent.handle("play x")
agent.handle("no, play lofi beats")
cid = mem.corrections()[0]["id"]
mem._x("UPDATE corrections SET right_args=? WHERE id=?", ('{"query": "BROKEN"}', cid))
t = agent.handle("play x")
expect("failure recorded, no promotion", mem.correction(cid)["failures"] == 1 and mem.correction(cid)["successes"] == 0,
       mem.correction(cid))

print("high-risk tools still ask, even from memory")
agent, local, cloud, mem = fresh([call("send_message", to="mom", text="hi", confidence=0.95)])
t = agent.handle("text mom hi")
expect("high-risk call asks first", agent.pending and agent.pending.kind == "confirm", t.reply)
cid = mem.add_correction(user_text="text mom hi", right_tool="send_message", right_args={"to": "mom", "text": "hi"},
                         failure_reason="wrong_target")
agent.pending = None
t = agent.handle("text mom hi")
expect("memory replay of a high-risk tool still needs a yes", agent.pending and agent.pending.kind == "confirm",
       t.reply)
t = agent.handle("yes")
expect("...and runs after yes", t.tool_calls and t.tool_calls[0]["name"] == "send_message", t.reply)

print("mark-wrong bookkeeping")
mem = Memory(":memory:")
cid = mem.add_correction(user_text="play a", right_tool="play_youtube", right_args={"query": "a b"},
                         failure_reason="wrong_target")
aid = mem.log_action(user_text="play a", brain="memory", source="correction", tool="play_youtube",
                     args={"query": "a b"}, outcome="success", correction_id=cid)
mem.record_correction_use(cid, "play a", True)
mem.mark_wrong(aid)
c = mem.correction(cid)
expect("marking a replayed action wrong takes its success back", c["successes"] == 0 and c["failures"] == 1, c)
mem.mark_wrong(aid)
expect("marking twice changes nothing", mem.correction(cid)["failures"] == 1)
cid2 = mem.add_correction(user_text="Play A", right_tool="play_youtube", right_args={"query": "a c"},
                          failure_reason="bogus")
expect("re-correcting the same request replaces the old correction",
       not mem.correction(cid)["active"] and mem.correction(cid2)["active"])
expect("unknown failure reason falls back to wrong_target", mem.correction(cid2)["failure_reason"] == "wrong_target")
expect("stats", mem.stats()["wrong"] == 1, mem.stats())

print("permission questions after a direct command")
agent, local, cloud, mem = fresh([ChatResult("I'm ready to play Ed Sheeran - Shape of You on YouTube. Shall I do that now?"),
                                  call("play_youtube", query="shape of you ed sheeran", confidence=0.95)])
t = agent.handle("can you play shape of you by ed sheeran")
expect("'Shall I play X?' after 'play X' -> told to just do it", played[-1] == "shape of you ed sheeran", t.reply)
agent, local, cloud, mem = fresh([ChatResult("Which song would you like me to play?")])
t = agent.handle("play something")
expect("'Which song would you like me to play?' stays a question", agent.pending and len(local.calls) == 1, t.reply)

print("actions no tool can do")
from areis.agent import PC_ACTION  # noqa: E402

for text, want in [("send an email to my boss", True), ("can you open notepad", True), ("please shut down my pc", True),
                   ("set a timer for 10 minutes", True), ("hey areis, text mom", True), ("play despacito", False),
                   ("what is the capital of france", False), ("save your tears by the weeknd", False),
                   ("explain recursion", False), ("who sang hello", False),
                   ("no im telling you to open leetcode website", True), ("i want you to send a message to sam", True),
                   ("what does open source mean", False), ("can you explain how to open a jar file", False)]:
    expect(f"PC action: {text!r} -> {want}", bool(PC_ACTION.search(text)) == want)
agent, local, cloud, mem = fresh([ChatResult("Sure! What should the email say?"),
                                  ChatResult("I can't send emails yet, but I can play videos on YouTube.")])
t = agent.handle("send an email to my boss saying I'll be late")
expect("pretending to email -> told it has no tool -> honest answer", "can't" in t.reply and not agent.pending, t.reply)
agent, local, cloud, mem = fresh([call("play_youtube", query="that song", confidence=0.9),
                                  call("play_youtube", query="save your tears the weeknd", confidence=0.9)])
agent.handle("play that song")
t = agent.handle("save your tears by the weeknd")
expect("clarification answer 'save your tears...' isn't treated as a save command", played[-1] == "save your tears the weeknd",
       t.reply)

print("an answered clarifying question is remembered")
agent, local, cloud, mem = fresh([call("ask_user", question="Which Hello? Adele or Lionel Richie?"),
                                  call("play_youtube", query="hello lionel richie", confidence=0.95)])
agent.handle("play hello")
t = agent.handle("the lionel richie one")
expect("answer -> action -> saved", t.learned and t.learned.get("clarified") and played[-1] == "hello lionel richie",
       t.learned)
n = len(local.calls)
t = agent.handle("play hello")
expect("next time: no question, replayed from memory", t.source == "correction" and len(local.calls) == n, t.reply)
agent, local, cloud, mem = fresh([call("play_youtube", query="that song", confidence=0.9),
                                  call("play_youtube", query="save your tears the weeknd", confidence=0.9)])
agent.handle("play that song")
agent.handle("save your tears by the weeknd")
expect("'play that song' (no target words) isn't remembered", not mem.corrections(), mem.corrections())

print("refinements right after an action are corrections too")
for text, want in [("the jeff buckley version", "the jeff buckley version"), ("actually the live one", "the live one"),
                   ("I meant the cover", "the cover"), ("by the original artist, the original one", "by the original artist, the original one"),
                   ("the weather today", None), ("play despacito", None), ("no, the acoustic one", "the acoustic one"),
                   ("that's wrong", ""), ("no problem", None), ("by lionel richie", "by lionel richie"), ("by the way, who sang it?", None), ("not that one, the remix", "the remix")]:
    got = Agent._correction_text(text)
    expect(f"correction text of {text!r} -> {want!r}", got == want, got)
agent, local, cloud, mem = fresh([call("play_youtube", query="hallelujah leonard cohen", confidence=0.9),
                                  call("play_youtube", query="hallelujah jeff buckley", confidence=0.9)])
agent.handle("play hallelujah")
t = agent.handle("the jeff buckley version")
expect("'the jeff buckley version' after an action -> saved as a correction", t.learned and t.learned.get("correction_id"),
       (t.source, t.learned))

print("a replayed correction that was wrong stops being used")
agent, local, cloud, mem = fresh([call("play_youtube", query="hello adele", confidence=0.9),
                                  call("play_youtube", query="hello lionel richie", confidence=0.9),
                                  call("play_youtube", query="hello evanescence", confidence=0.9)])
agent.handle("play hello")
agent.handle("no, the lionel richie one")
t = agent.handle("play hello please")                # replays Lionel Richie
t = agent.handle("no, the evanescence one")          # that was wrong
t = agent.handle("play hello")
expect("'play hello' now uses the newest correction", played[-1] == "hello evanescence", (played[-1], t.source))

print("answers that end with a polite question aren't clarifications")
agent, local, cloud, mem = fresh([ChatResult("The capital of France is Paris. Is there anything else you'd like to know?")])
t = agent.handle("what is the capital of france")
expect("fact + 'anything else?' -> plain answer", agent.pending is None and not t.reply.startswith("I'm not sure"), t.reply)
agent, local, cloud, mem = fresh([ChatResult("Do you mean the band or the song?")])
t = agent.handle("tell me about queen")
expect("question to a non-action request isn't gated either", agent.pending is None, t.reply)
agent, local, cloud, mem = fresh([ChatResult("Which song do you mean?")])
t = agent.handle("play that one")
expect("question after a play request is still a clarification", agent.pending is not None, t.reply)

print("'I'm trying to play X. Is that what you wanted?' -> just do it")
agent, local, cloud, mem = fresh([ChatResult("I'm trying to play Despacito by Luis Fonsi on YouTube. Is that what you wanted?"),
                                  call("play_youtube", query="despacito luis fonsi", confidence=0.95)])
t = agent.handle("play despacito")
expect("nudged into the tool call", played[-1] == "despacito luis fonsi", t.reply)

print("repeat request where the model only echoes its last answer")
agent, local, cloud, mem = fresh([call("play_youtube", query="despacito", confidence=0.95),
                                  ChatResult("Playing Luis Fonsi - Despacito on YouTube."),
                                  ChatResult("Playing Luis Fonsi - Despacito on YouTube.")])
agent.handle("play despacito")
n = len(played)
t = agent.handle("play despacito")
expect("echo -> nudge -> echo again -> re-runs the earlier action", len(played) == n + 1 and t.source == "repeat",
       (t.reply, t.source))
agent, local, cloud, mem = fresh([ChatResult("Playing Despacito."), ChatResult("Playing Despacito.")])
t = agent.handle("play despacito")
expect("no earlier action -> honest failure, not a fake 'Playing'", t.reply.startswith("Sorry") and not t.tool_calls,
       t.reply)

print("relative fixes keep what the request was about")
for fix, model_query, want in [
        ("no, I meant the one by lionel richie", "the one by lionel richie", "hello lionel richie"),
        ("the live version", "live version", "hello live version"),
        ("by lionel richie", "lionel richie", "hello lionel richie"),
        ("no, bohemian rhapsody", "bohemian rhapsody", "bohemian rhapsody"),        # absolute fix: untouched
        ("the one by lionel richie", "hello lionel richie", "hello lionel richie")]:  # already fine: untouched
    agent, local, cloud, mem = fresh([call("play_youtube", query="hello adele", confidence=0.9),
                                      call("play_youtube", query=model_query, confidence=0.9)])
    agent.handle("play hello")
    agent.handle(fix)
    expect(f"{fix!r}: model said {model_query!r} -> {want!r}", played[-1] == want, played[-1])
agent, local, cloud, mem = fresh([call("ask_user", question="Which Hello?"),
                                  call("play_youtube", query="the lionel richie one", confidence=0.9)])
agent.handle("play hello")
agent.handle("the lionel richie one")
expect("same repair for a clarification answer", played[-1] == "hello lionel richie", played[-1])

print("answers that mention 'playing' aren't fake actions")
agent, local, cloud, mem = fresh([ChatResult("Kendrick Lamar is playing the halftime show.")])
t = agent.handle("who is performing at the super bowl halftime")
expect("question answer kept as-is (one model call)", t.reply.startswith("Kendrick") and len(local.calls) == 1, t.reply)

print("hints are not handed out for different requests")
mem = Memory(":memory:")
mem.add_correction(user_text="play hello", right_tool="play_youtube", right_args={"query": "hello lionel richie"},
                   failure_reason="stale_state")
expect("'play hello by adele' gets no Lionel hint", not mem.lookup("play hello by adele").hints,
       mem.lookup("play hello by adele").hints)
expect("'play hello world tutorial' gets no hint", not mem.lookup("play hello world tutorial").hints)
expect("'play hello' gets the hint", mem.lookup("play hello").hints)

print("a correction that keeps failing stops being replayed")
cid = mem.add_correction(user_text="play gone", right_tool="play_youtube", right_args={"query": "BROKEN"},
                         failure_reason="wrong_target")
mem.record_correction_use(cid, "play gone", False)
mem.record_correction_use(cid, "play gone", False)
expect("deactivated after 2 failures", not mem.correction(cid)["active"])

print("adversarial")
agent, local, cloud, mem = fresh([])
t = agent.correct(9999, "play x")
expect("correct() with an unknown action id -> polite, no crash", "couldn't find" in t.reply, t.reply)
agent, local, cloud, mem = fresh([call("play_youtube", query="numb", confidence=0.9)])
t0 = agent.handle("play numb")
t = agent.correct(t0.action_ids[0], "")
expect("Wrong button with an empty fix -> asks what instead", agent.pending and agent.pending.kind == "correction", t.reply)
agent, local, cloud, mem = fresh([call("play_youtube", query="x'); DROP TABLE skills;--", confidence=0.9)])
agent.handle("play x'); DROP TABLE skills;--")
expect("SQL-looking text is stored as plain text", mem.recent_actions(1)[0]["user_text"].startswith("play x')")
       and mem.skills() == [])
agent, local, cloud, mem = fresh([call("play_youtube", query="despacito", confidence=0.9),
                                  call("play_youtube", query="despacito remix", confidence=0.9)])
agent.handle("play 🎵 despacito 🎵")
t = agent.handle("no, the remix ✨")
expect("emoji in requests/corrections are fine", t.learned and t.learned.get("correction_id"), t.learned)
t = agent.handle("play despacito")
expect("...and the correction still matches without emoji", t.source == "correction", t.source)
agent, local, cloud, mem = fresh([])
t = agent.handle("/skill does_not_exist")
expect("unknown skill name -> says so, no model call", "skill" in t.reply.lower() and not local.calls, t.reply)
agent, local, cloud, mem = fresh([call("play_youtube", query="numb", confidence=0.9)])
agent.handle("play numb")
agent.handle("use gemini")              # mode command in between
t = agent.handle("that's wrong")
expect("correction still targets the action across a mode switch", agent.pending and agent.pending.kind == "correction",
       t.reply)
agent, local, cloud, mem = fresh([call("play_youtube", query="numb", confidence=0.9), ChatResult("Sure!"),
                                  ChatResult("Sorry, what was wrong?")])
agent.handle("play numb")
agent.handle("thanks")                  # unrelated turn in between
t = agent.handle("that's wrong")
expect("'that's wrong' two turns later doesn't silently mark the old action", mem.stats()["wrong"] == 0, mem.stats())
agent, local, cloud, mem = fresh([call("play_youtube", query="a b c " * 200, confidence=0.9)])
t = agent.handle("play " + "very long request " * 300)
expect("very long request is handled and logged", len(t.action_ids) == 1)

print("a clarifying question about an impossible action becomes an honest can't")
agent, local, cloud, mem = fresh([call("ask_user", question="Did you mean the LeetCode homepage?"),
                                  ChatResult("I can't open websites yet, but I can play YouTube videos.")])
t = agent.handle("no im telling you to open leetcode website")
expect("ask_user for 'open leetcode' -> nudged -> can't", "can't" in t.reply and agent.pending is None, t.reply)

print("persistence")
import tempfile  # noqa: E402

with tempfile.TemporaryDirectory() as d:
    db = Path(d) / "a.db"
    m1 = Memory(db)
    m1.add_correction(user_text="play hello", right_tool="play_youtube", right_args={"query": "hello lionel richie"},
                      failure_reason="ambiguous_instruction")
    m1._db.close()
    m2 = Memory(db)
    expect("corrections survive a restart", m2.lookup("play hello").replay is not None)
    m2._db.close()

print(f"\n{'ALL PASSED' if not failures else f'{failures} FAILED'}")
sys.exit(1 if failures else 0)
