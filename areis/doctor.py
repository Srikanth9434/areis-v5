"""Checks each piece of the pipe on its own, so a failure points at one layer.

    python -m areis.doctor
"""
from __future__ import annotations

import sys
import time

from .config import config_path, load_config


def check(label: str, fn) -> bool:
    print(f"- {label} ... ", end="", flush=True)
    try:
        detail = fn()
        print(f"OK {detail or ''}")
        return True
    except Exception as e:
        print(f"FAIL: {e}")
        return False


def main() -> int:
    cfg = load_config()
    results = []

    results.append(check("config.toml exists", lambda: _exists(config_path())))

    from .llm.local import LocalLLM
    llm = LocalLLM(cfg["local_llm"])

    def server():
        ok, detail = llm.health()
        if not ok:
            raise RuntimeError(detail)
        return f"({llm.server_root})"
    server_ok = check("llama-server reachable", server)
    results.append(server_ok)

    if server_ok:
        from .tools import default_registry

        def tool_call():
            start = time.perf_counter()
            res = llm.chat(
                [{"role": "user", "content": "play shape of you by ed sheeran on youtube"}],
                tools=default_registry().schemas(),
            )
            ms = int((time.perf_counter() - start) * 1000)
            if not res.tool_calls:
                raise RuntimeError(f"model answered with text instead of a tool call: {res.content[:120]!r}. "
                                   "Is llama-server running with --jinja?")
            c = res.tool_calls[0]
            return f"-> {c.name}({c.arguments}) in {ms} ms"
        results.append(check("model makes a tool call (not executed)", tool_call))

    from .llm.gemini import GeminiLLM
    gem = GeminiLLM(cfg["gemini"])

    def gemini():
        if not gem.available():
            raise RuntimeError("no api_key in [gemini] (get one at https://aistudio.google.com/apikey); "
                               "everything will run on the local model")
        ok, detail = gem.health()
        if not ok:
            raise RuntimeError(detail)
        from .tools import default_registry
        start = time.perf_counter()
        res = gem.chat([{"role": "user", "content": "play bohemian rhapsody by queen on youtube"}],
                       tools=default_registry().schemas())
        ms = int((time.perf_counter() - start) * 1000)
        if not res.tool_calls:
            raise RuntimeError(f"Gemini answered with text instead of a tool call: {res.content[:120]!r}")
        c = res.tool_calls[0]
        return f"{detail} -> {c.name}({c.arguments}) in {ms} ms"
    results.append(check("Gemini key + tool call (not executed)", gemini))

    from .tools.youtube import search_first_video

    def yt():
        v = search_first_video("never gonna give you up rick astley")
        if not v:
            raise RuntimeError("no video found in search page")
        return f"-> {v['video_id']} {v['title']!r}"
    results.append(check("YouTube search (nothing opened)", yt))

    def mic():
        import sounddevice as sd
        dev = sd.query_devices(kind="input")
        return f"default input: [{dev['index']}] {dev['name']}"
    results.append(check("microphone", mic))

    def whisper():
        import faster_whisper  # noqa: F401
        return "(faster-whisper importable)"
    results.append(check("speech-to-text", whisper))

    def tts():
        import pyttsx3
        engine = pyttsx3.init()
        voices = engine.getProperty("voices")
        engine.stop()
        return f"({len(voices)} voice(s))"
    results.append(check("text-to-speech", tts))

    print(f"\n{sum(results)}/{len(results)} checks passed.")
    return 0 if all(results) else 1


def _exists(path):
    if not path.exists():
        raise RuntimeError(f"{path} missing - run scripts\\setup.ps1 or copy config.example.toml")
    return ""


if __name__ == "__main__":
    sys.exit(main())
