"""AREIS main loop.

    python -m areis                       # interactive: type, or Enter on empty line to speak
    python -m areis --text "play X on YouTube"   # one command, then exit
    python -m areis --no-voice --no-tts   # pure text
    python -m areis --debug               # show routing, gating, tool calls and timings

Prefix a command with /cloud or /local to force a brain.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import Agent
from .config import load_config
from .llm.base import LLMUnavailable
from .llm.gemini import GeminiLLM
from .llm.local import LocalLLM
from .router import CLOUD, LOCAL, Router
from .tools import default_registry
from .voice.tts import TextToSpeech

BRAIN_LABEL = {LOCAL: "local", CLOUD: "gemini", "memory": "memory"}


def build_agent(cfg: dict) -> Agent:
    brains = {LOCAL: LocalLLM(cfg["local_llm"]), CLOUD: GeminiLLM(cfg["gemini"])}
    router = Router(cfg["router"], cloud_available=brains[CLOUD].available())
    mem_cfg = cfg.get("memory", {})
    memory = None
    if mem_cfg.get("enabled", True):
        from .config import PROJECT_ROOT
        from .memory import Memory
        db = Path(mem_cfg.get("db_path", "data/areis.db"))
        memory = Memory(db if db.is_absolute() else PROJECT_ROOT / db)
    return Agent(brains, default_registry(), router,
                 history_turns=cfg["agent"]["history_turns"],
                 confidence_threshold=cfg["agent"]["confidence_threshold"], memory=memory)


def run_turn(agent: Agent, tts: TextToSpeech, text: str, debug: bool) -> None:
    try:
        trace = agent.handle(text)
    except LLMUnavailable as e:
        print(f"[error] {e}")
        return
    if debug:
        print(f"  [route] {BRAIN_LABEL.get(trace.brain, trace.brain)}: {trace.route_reason}")
        if trace.escalation:
            print(f"  [escalated] {trace.escalation}")
        if trace.gate:
            g = trace.gate
            verdict = "act" if g["act"] else f"ask ({g['kind']})"
            conf = "low" if g["confidence"] is None else g["confidence"]
            print(f"  [gate] {g['tool']}: {verdict}, confidence {conf}, {g['reason']}")
        for tc in trace.tool_calls:
            print(f"  [tool] {tc['name']}({json.dumps(tc['arguments'])}) -> "
                  f"ok={tc['result']['ok']} {tc['result']['duration_ms']}ms "
                  f"{tc['result']['error'] or tc['result']['data'].get('url', '')}")
        if trace.llm_ms:
            print("  [llm] " + ", ".join(f"{BRAIN_LABEL[b]} {ms}ms" for b, ms in trace.llm_ms))
        if trace.memory:
            m = trace.memory
            print(f"  [memory] {m['kind']} {m['mode']}" + (f" '{m['name']}'" if m.get("name") else "")
                  + f" (from \"{m['trigger']}\")")
        elif trace.hints:
            print(f"  [memory] {len(trace.hints)} correction hint(s) given to the model")
        if trace.learned:
            print(f"  [learned] {trace.learned}")
    print(f"areis [{BRAIN_LABEL.get(trace.brain, '-')}]> {trace.reply}")
    tts.say(trace.reply)


def main() -> int:
    ap = argparse.ArgumentParser(prog="areis")
    ap.add_argument("--text", help="run a single command and exit")
    ap.add_argument("--no-voice", action="store_true", help="disable microphone input")
    ap.add_argument("--no-tts", action="store_true", help="don't speak replies")
    ap.add_argument("--debug", action="store_true", help="print routing, gating, tool calls and timings")
    args = ap.parse_args()

    cfg = load_config()
    agent = build_agent(cfg)
    tts = TextToSpeech({**cfg["voice"], "tts_enabled": cfg["voice"]["tts_enabled"] and not args.no_tts})

    ok, detail = agent.brains[LOCAL].health()
    if not ok:
        print(f"[warn] llama-server {detail}. Start it in another terminal: python -m areis.server")
    print(f"[brains] local: {'ok' if ok else 'down'} | gemini: "
          f"{'configured (' + agent.brains[CLOUD].model + ')' if agent.cloud_ok() else 'no api key, local only'}")

    if args.text:
        run_turn(agent, tts, args.text, args.debug)
        return 0

    stt = None
    if cfg["voice"]["input_enabled"] and not args.no_voice:
        try:
            from .voice.stt import SpeechToText
            stt = SpeechToText(cfg["voice"])
            stt.warm_up()
        except Exception as e:
            print(f"[warn] voice input unavailable ({e}); text only.")
            stt = None

    hint = "type a command, Enter on an empty line to speak" if stt else "type a command"
    print(f"AREIS ready ({hint}; 'quit' to exit).")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if line.lower() in {"quit", "exit"}:
            break
        if not line:
            if not stt:
                continue
            try:
                line, stt_ms = stt.listen()
            except Exception as e:
                print(f"[error] recording failed: {e}")
                continue
            if not line:
                print("  (heard nothing)")
                continue
            print(f"  heard: \"{line}\"" + (f"  [{stt_ms} ms]" if args.debug else ""))
        run_turn(agent, tts, line, args.debug)
    return 0


if __name__ == "__main__":
    sys.exit(main())
