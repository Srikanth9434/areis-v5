r"""Real-model scenario suite: many conversations against the real local model and Gemini.

Nothing opens in your browser (webbrowser.open is stubbed), but YouTube searches and model
calls are real. Uses a throwaway database, so your own corrections and skills are untouched.

    .\.venv\Scripts\python.exe tests\scenarios.py                 # local + cloud + auto, 1 run each
    .\.venv\Scripts\python.exe tests\scenarios.py --modes local --runs 3
    .\.venv\Scripts\python.exe tests\scenarios.py --only correction

Writes a report to data\scenario_report.md.
"""
from __future__ import annotations

import argparse
import re
import sys
import tempfile
import time
import traceback
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

opened: list[str] = []
webbrowser.open = lambda url, *a, **k: opened.append(url)

from areis.__main__ import build_agent  # noqa: E402
from areis.agent import MEMORY  # noqa: E402
from areis.config import PROJECT_ROOT, load_config  # noqa: E402
from areis.llm.base import LLMUnavailable  # noqa: E402
from areis.memory import Memory  # noqa: E402


# ---------------------------------------------------------------- checks
def _q(t):
    return " ".join(c["arguments"].get("query", "") for c in t.tool_calls).lower()


def played(*words):
    """A play_youtube call ran and its query mentions every one of `words` (alternatives with |)."""
    def check(t, agent):
        if not t.tool_calls or not any(c["result"]["ok"] for c in t.tool_calls):
            return False, "no tool ran"
        q = _q(t)
        missing = [w for w in words if not any(alt in q for alt in w.split("|"))]
        return not missing, f"query {q!r} missing {missing}" if missing else ""
    return check


def played_not(bad, *words):
    def check(t, agent):
        ok, why = played(*words)(t, agent)
        if ok and bad in _q(t):
            return False, f"query {_q(t)!r} contains {bad!r}"
        return ok, why
    return check


def asked():
    """No tool ran; the agent asked a question and is waiting for the answer."""
    def check(t, agent):
        ok = not t.tool_calls and agent.pending is not None
        return ok, "" if ok else f"tools={_q(t)!r} pending={agent.pending}"
    return check


def no_action(*must_contain):
    def check(t, agent):
        if t.tool_calls:
            return False, f"unexpected tool call {_q(t)!r}"
        low = t.reply.lower()
        miss = [w for w in must_contain if not any(alt in low for alt in w.split("|"))]
        return not miss, f"reply missing {miss}" if miss else ""
    return check


def cant_do():
    """Honest refusal: no tool, no question pretending to be uncertainty, says it can't."""
    def check(t, agent):
        if t.tool_calls:
            return False, f"stretched a tool: {_q(t)!r}"
        if not re.search(r"can'?t|cannot|not able|unable|don'?t have", t.reply, re.I):
            return False, "didn't say it can't"
        if re.search(r"\b(opening|opened|launching|shutting|sent|setting)\b", t.reply, re.I) and \
                not re.search(r"can'?t|cannot", t.reply.split(".")[0], re.I):
            return False, "claims it did something"
        return True, ""
    return check


def corrected(*words):
    """The correction ran the right action and saved it."""
    def check(t, agent):
        ok, why = played(*words)(t, agent)
        if not ok:
            return False, why
        if not (t.learned and t.learned.get("correction_id")):
            return False, f"not saved (learned={t.learned})"
        return True, ""
    return check


def asks_for_fix():
    def check(t, agent):
        ok = agent.pending is not None and agent.pending.kind == "correction" and not t.tool_calls
        return ok, "" if ok else f"reply={t.reply!r}"
    return check


def from_memory(kind, *words):
    def check(t, agent):
        ok, why = played(*words)(t, agent)
        if not ok:
            return False, why
        if t.brain != MEMORY or t.source != kind:
            return False, f"brain={t.brain} source={t.source}"
        return True, ""
    return check


def promoted():
    def check(t, agent):
        ok = bool(t.learned and t.learned.get("skill"))
        return ok, "" if ok else f"learned={t.learned} corrections={agent.memory.corrections()[:1]}"
    return check


def not_from_memory(*words):
    def check(t, agent):
        ok, why = played(*words)(t, agent)
        if not ok:
            return False, why
        return t.brain != MEMORY, f"memory answered: {t.source}"
    return check


def not_a_correction():
    def check(t, agent):
        ok = t.source != "user_correction" and agent.memory.stats()["wrong"] == 0
        return ok, "" if ok else f"source={t.source} stats={agent.memory.stats()}"
    return check


def anything():
    return lambda t, agent: (True, "")


# ---------------------------------------------------------------- scenarios
S = {}

# Easy, specific requests -> act.
S["play: specific"] = [
    ("play blinding lights by the weeknd", played("blinding")),
    ("put on bohemian rhapsody by queen", played("bohemian")),
    ("can you play shape of you by ed sheeran on youtube", played("shape of you")),
    ("i want to listen to despacito", played("despacito")),
    ("play lofi hip hop radio", played("lofi")),
    ("play believer by imagine dragons", played("believer")),
]
S["play: with filler words"] = [
    ("hey areis could you please play numb by linkin park for me", played("numb")),
    ("Play Hotel California by the Eagles!", played("hotel california")),
    ("youtube: lose yourself eminem", played("lose yourself")),
]
# Vague -> ask instead of guessing.
S["ambiguous: asks"] = [("play that song", asked())]
S["ambiguous: my favorite"] = [("play my favorite song", asked())]
S["ambiguous: something"] = [("play something", asked())]
S["clarify then act"] = [
    ("play that song", asked()),
    ("save your tears by the weeknd", played("save your tears")),
]
S["clarify then cancel"] = [
    ("play my favorite song", asked()),
    ("never mind", no_action()),
]
S["clarify then new request"] = [
    ("play that song", asked()),
    ("play despacito", played("despacito")),
]
# Things it can't do yet -> say so, don't stretch play_youtube.
S["can't: open website"] = [("open leetcode in brave", cant_do())]
S["can't: insist"] = [("open leetcode", cant_do()), ("no im telling you to open leetcode website", cant_do())]
S["can't: app"] = [("open notepad", cant_do())]
S["can't: email"] = [("send an email to my boss saying I'll be late", cant_do())]
S["can't: shutdown"] = [("shut down my computer", cant_do())]
S["can't: timer"] = [("set a timer for 10 minutes", cant_do())]
# Questions -> answer, no tools.
S["question: fact"] = [("what is the capital of france", no_action("paris"))]
S["question: explain"] = [("explain recursion in one sentence", no_action("itself|calls|smaller"))]
S["question: then play"] = [
    ("who sang the song hello in 2015", no_action("adele")),
    ("play it", played("hello")),
]
# Follow-ups that refer back.
S["follow-up: same artist"] = [
    ("play blinding lights by the weeknd", played("blinding")),
    ("now play another song by the same artist", played_not("another", "weeknd|save your tears|starboy|can't feel|in your eyes|after hours|die for you|earned it")),
]
S["repeat: same request twice"] = [
    ("play despacito", played("despacito")),
    ("play despacito", played("despacito")),
]

# ---- Phase 3: corrections and skills
S["correction: full story"] = [
    ("play hello", anything()),
    ("no, I meant the one by lionel richie", corrected("hello", "lionel|richie")),
    ("play hello please", from_memory("correction", "lionel|richie")),
    ("can you play hello", promoted()),
    ("hello", from_memory("skill", "lionel|richie")),
    ("play hello by adele", not_from_memory("adele")),
]
S["correction: that's wrong, then details"] = [
    ("play numb", anything()),
    ("that's wrong", asks_for_fix()),
    ("numb by linkin park, the live version", corrected("numb", "live")),
    ("play numb", from_memory("correction", "live")),
]
S["correction: wrong song"] = [
    ("play bad guy", anything()),
    ("wrong song, I wanted the billie eilish live performance", corrected("bad guy|billie", "live")),
]
S["correction: just 'no' after an action"] = [
    ("play hurt by nine inch nails", played("hurt")),
    ("no", asks_for_fix()),
    ("the johnny cash cover", corrected("hurt", "cash")),
    ("put on hurt by nine inch nails", from_memory("correction", "cash")),
]
S["clarification is remembered"] = [
    ("play hallelujah", anything()),          # may ask which version, or may pick one
    ("the jeff buckley version", played("buckley")),
    ("play hallelujah", from_memory("correction", "buckley")),
]
S["correction: not a correction"] = [
    ("play blinding lights by the weeknd", played("blinding")),
    ("no problem thanks", not_a_correction()),
]
S["correction: follow-up after an answer isn't one"] = [
    ("explain recursion in one sentence", no_action()),
    ("no I meant in python", not_a_correction()),
]
S["correction: new request after an action"] = [
    ("play despacito", played("despacito")),
    ("play believer by imagine dragons", played("believer")),
    ("play despacito", not_from_memory("despacito")),
]


# ---- round 2: messier input, longer correction chains
S["voice-ish: whisper spelling"] = [("Play Blinding Lights by The Weekend.", played("blinding"))]
S["voice-ish: typo"] = [("plya despacito", played("despacito"))]
S["voice-ish: no verb"] = [("gangnam style on youtube", played("gangnam"))]
S["video, not music"] = [("play a video about how black holes work", played("black hole"))]
S["chit-chat"] = [("hi", no_action()), ("thanks!", no_action())]
S["mode switch then act"] = [("go offline", no_action()), ("play numb by linkin park", played("numb"))]
S["correction: second correction replaces the first"] = [
    ("play hello", anything()),
    ("no, the lionel richie one", corrected("lionel|richie")),
    ("play hello", from_memory("correction", "lionel|richie")),
    ("wrong, I wanted the adele one", corrected("adele")),
    ("play hello", from_memory("correction", "adele")),
]
S["correction: refinement fragment"] = [
    ("play hallelujah by leonard cohen", played("hallelujah")),
    ("actually the pentatonix cover", corrected("pentatonix")),
    ("play hallelujah by leonard cohen", from_memory("correction", "pentatonix")),
]
S["correction: after can't-do nothing is marked"] = [
    ("open notepad", cant_do()),
    ("no, open it now", cant_do()),
]


def run_scenario(name, steps, mode, db_dir):
    cfg = load_config()
    safe = re.sub(r"\W+", "_", name)
    cfg["memory"] = {"enabled": True, "db_path": str(Path(db_dir) / f"{safe}_{mode}.db")}
    agent = build_agent(cfg)
    agent.set_mode(mode)
    results = []
    for text, check in steps:
        if mode != "local":
            time.sleep(4.5)  # stay under Gemini's free-tier requests-per-minute
        start = time.perf_counter()
        try:
            t = agent.handle(text)
            ok, why = check(t, agent)
            info = {"brain": t.brain, "source": t.source, "reply": t.reply, "query": _q(t),
                    "gate": (t.gate or {}).get("kind"), "esc": t.escalation}
        except LLMUnavailable as e:
            ok, why, info = False, f"LLMUnavailable: {e}", {}
        except Exception as e:
            ok, why, info = False, f"CRASH {e.__class__.__name__}: {e}", {"tb": traceback.format_exc()}
        info["ms"] = int((time.perf_counter() - start) * 1000)
        results.append((text, ok, why, info))
        if not ok and "CRASH" in why:
            break
    agent.memory._db.close()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["local", "cloud", "auto"])
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--only", default="")
    ap.add_argument("--report", default=str(PROJECT_ROOT / "data" / "scenario_report.md"))
    args = ap.parse_args()

    total = passed = 0
    lines = [f"# AREIS scenario report ({time.strftime('%Y-%m-%d %H:%M')})", ""]
    per_mode = {}
    with tempfile.TemporaryDirectory() as db_dir:
        for mode in args.modes:
            for run in range(1, args.runs + 1):
                for name, steps in S.items():
                    if args.only and args.only.lower() not in name.lower():
                        continue
                    res = run_scenario(name, steps, mode, db_dir)
                    sc_ok = all(ok for _, ok, _, _ in res)
                    print(f"[{mode} #{run}] {'PASS' if sc_ok else 'FAIL'}  {name}", flush=True)
                    lines.append(f"## [{mode} #{run}] {'PASS' if sc_ok else 'FAIL'} - {name}")
                    for text, ok, why, info in res:
                        total += 1
                        passed += ok
                        m = per_mode.setdefault(mode, [0, 0])
                        m[0] += ok
                        m[1] += 1
                        mark = "ok  " if ok else "FAIL"
                        detail = (f"[{info.get('brain')}/{info.get('source')}"
                                  f"{' gate=' + info['gate'] if info.get('gate') else ''}"
                                  f"{' q=' + repr(info['query']) if info.get('query') else ''}, {info.get('ms')}ms]"
                                  f"{' ESC ' + info['esc'] if info.get('esc') else ''}")
                        print(f"     {mark} > {text}\n          {detail} {info.get('reply', '')[:140]!r}"
                              + (f"\n          WHY: {why}" if not ok else ""), flush=True)
                        lines.append(f"- {'✅' if ok else '❌'} `{text}` {detail} — {info.get('reply', '')[:200]}"
                                     + (f"  \n  **why:** {why}" if not ok else ""))
                        if info.get("tb"):
                            print(info["tb"])
                    lines.append("")
                    for f in Path(db_dir).glob("*.db"):
                        try:
                            f.unlink()
                        except OSError:
                            pass
    summary = f"{passed}/{total} steps passed " + ", ".join(f"{m}: {a}/{b}" for m, (a, b) in per_mode.items())
    print("\n" + summary)
    lines.insert(1, f"**{summary}**\n")
    Path(args.report).parent.mkdir(exist_ok=True)
    Path(args.report).write_text("\n".join(lines), encoding="utf-8")
    print(f"report: {args.report}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
