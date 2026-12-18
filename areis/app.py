"""AREIS desktop app: a native window (Edge WebView2 via pywebview) around the same agent.

    pythonw -m areis.app        # normal start (what AREIS.lnk runs; no console window)
    python  -m areis.app --selftest   # opens the window, drives it, prints results, closes

The window loads areis/ui/index.html from disk and calls into Python through
pywebview's JS bridge, so there is no web server and nothing on localhost
except llama-server itself.
"""
from __future__ import annotations

import ctypes
import json
import sys
import threading
import time
import traceback
import webbrowser
from pathlib import Path

from .config import PROJECT_ROOT, load_config
from .llm.base import LLMUnavailable
from .router import CLOUD, LOCAL

UI_DIR = Path(__file__).resolve().parent / "ui"
LOG_PATH = PROJECT_ROOT / "data" / "app.log"
BRAIN_LABEL = {LOCAL: "Local", CLOUD: "Gemini", "memory": "Memory"}


class Backend:
    def __init__(self, cfg: dict):
        from .__main__ import build_agent
        from .voice.tts import SpeechWorker, TextToSpeech

        self.cfg = cfg
        self.agent = build_agent(cfg)
        self.tts = TextToSpeech(cfg["voice"])
        self.speech = SpeechWorker(self.tts)
        self.stt = None
        self.window = None
        self.server_proc = None
        self.local_state, self.local_detail = "starting", ""
        self._lock = threading.Lock()  # the agent handles one request at a time

    # ---------------------------------------------------------------- status
    def status(self) -> dict:
        gem = self.agent.brains[CLOUD]
        avail = self.agent.availability()
        local_state = self.local_state
        if local_state == "ready" and avail[LOCAL]["state"] == "unavailable":
            local_state = "down"
        return {
            "local": local_state,
            "local_detail": avail[LOCAL]["reason"] or self.local_detail,
            "gemini": avail[CLOUD]["state"],          # "on" | "unavailable" | "no key"
            "gemini_detail": avail[CLOUD]["reason"],
            "gemini_model": gem.model,
            "mode": self.agent.router.mode,
            "tts": self.tts.enabled,
            "voice_input": bool(self.cfg["voice"]["input_enabled"]),
        }

    def monitor(self) -> None:
        """Every 20 s: bring a brain back as soon as it answers again, and keep the top bar honest."""
        from .llm.gemini import GeminiLLM

        while True:
            time.sleep(20)
            try:
                changed = False
                if self.local_state != "starting":
                    up = self.agent.brains[LOCAL].health()[0]
                    if up and not self.agent.usable(LOCAL):
                        self.agent.mark_up(LOCAL)
                        changed = True
                    if up != (self.local_state == "ready"):
                        self.local_state, changed = ("ready" if up else "down"), True
                if self.agent.configured(CLOUD) and not self.agent.usable(CLOUD):
                    gem: GeminiLLM = self.agent.brains[CLOUD]
                    if gem.ping():
                        self.agent.mark_up(CLOUD)
                        changed = True
                if changed:
                    self.push_status()
            except Exception as e:
                print(f"[app] monitor: {e}")

    def set_mode(self, mode: str) -> dict:
        from .router import MODES

        if mode in MODES:
            with self._lock:
                self.agent.set_mode(mode)
        return self.status()

    def push_status(self) -> None:
        if self.window:
            self.window.evaluate_js(f"window.areis && window.areis.onStatus({json.dumps(self.status())})")

    def boot(self) -> None:
        """Make sure llama-server is up (start it hidden if needed), then warm up Whisper."""
        from .launch import LOAD_TIMEOUT_S, LOG_PATH as SERVER_LOG, _tail, start_server

        llm = self.agent.brains[LOCAL]
        try:
            if llm.health()[0]:
                self.local_state, self.local_detail = "ready", "already running"
            else:
                self.local_state, self.local_detail = "starting", "loading the model..."
                self.push_status()
                self.server_proc = start_server(self.cfg, keep=False)
                if self.server_proc is None:
                    raise RuntimeError("llama_server_path or model_path in config.toml is wrong")
                start = time.time()
                while not llm.health()[0]:
                    if self.server_proc.poll() is not None:
                        raise RuntimeError(f"llama-server exited: {_tail(SERVER_LOG, 3)}")
                    if time.time() - start > LOAD_TIMEOUT_S:
                        raise RuntimeError("the model took too long to load")
                    time.sleep(1)
                self.local_state, self.local_detail = "ready", f"loaded in {time.time() - start:.0f}s"
        except Exception as e:
            self.local_state, self.local_detail = "down", str(e)
        self.push_status()
        threading.Thread(target=self.monitor, daemon=True, name="monitor").start()

        if self.cfg["voice"]["input_enabled"]:
            try:
                from .voice.stt import SpeechToText
                self.stt = SpeechToText(self.cfg["voice"])
                self.stt.warm_up()
            except Exception as e:
                print(f"[app] voice input unavailable: {e}")
                self.stt = None

    def shutdown(self) -> None:
        if self.server_proc is not None and self.server_proc.poll() is None:
            self.server_proc.terminate()
            try:
                self.server_proc.wait(10)
            except Exception:
                self.server_proc.kill()

    # ---------------------------------------------------------------- chat
    def send(self, text: str) -> dict:
        text = (text or "").strip()
        if not text:
            return {"error": "empty message"}
        return self._run(lambda: self.agent.handle(text))

    def correct(self, action_id, text: str, reason: str | None = None) -> dict:
        """The Wrong button: mark an action wrong, do the right one, remember it."""
        from .memory import FAILURE_REASONS
        reason = reason if reason in FAILURE_REASONS else None
        return self._run(lambda: self.agent.correct(int(action_id), (text or "").strip(), reason=reason))

    def _run(self, fn) -> dict:
        start = time.perf_counter()
        with self._lock:
            try:
                trace = fn()
            except LLMUnavailable as e:
                return {"error": str(e), "status": self.status()}
            except Exception as e:
                traceback.print_exc()
                return {"error": f"{e.__class__.__name__}: {e}"}
            pending = self.agent.pending
        total_ms = int((time.perf_counter() - start) * 1000)

        tools = []
        for tc in trace.tool_calls:
            r = tc["result"]
            tools.append({
                "name": tc["name"],
                "args": {k: v for k, v in tc["arguments"].items() if k != "confidence"},
                "ok": r["ok"], "error": r["error"], "ms": r["duration_ms"],
                "url": r["data"].get("url", ""), "title": r["data"].get("title", ""),
                "channel": r["data"].get("channel", ""),
                "action_id": tc.get("action_id"),
            })
        out = {
            "reply": trace.reply,
            "brain": BRAIN_LABEL.get(trace.brain, trace.brain),
            "route_reason": trace.route_reason,
            "escalation": trace.escalation,
            "gate": trace.gate,
            "tools": tools,
            "llm_ms": [[BRAIN_LABEL[b], ms] for b, ms in trace.llm_ms],
            "total_ms": total_ms,
            "pending": {"kind": pending.kind, "can_confirm": pending.call is not None} if pending else None,
            "mode_changed": trace.mode,
            "source": trace.source,
            "memory": trace.memory,
            "learned": trace.learned,
            "hints": len(trace.hints),
            "status": self.status(),
        }
        self.speech.speak(trace.reply)
        return out

    def new_chat(self) -> None:
        with self._lock:
            self.agent.turns.clear()
            self.agent.pending = None
            self.agent.last_actions = []

    # ---------------------------------------------------------------- memory panel
    def memory_state(self) -> dict:
        from .memory import FAILURE_REASONS, PROMOTE_AFTER
        mem = self.agent.memory
        if mem is None:
            return {"enabled": False}
        return {"enabled": True, "stats": mem.stats(), "reasons": FAILURE_REASONS, "promote_after": PROMOTE_AFTER,
                "skills": mem.skills(), "corrections": mem.corrections(active_only=True),
                "recent": mem.recent_actions(25)}

    def memory_edit(self, what: str, item_id, value=None) -> dict:
        mem = self.agent.memory
        if mem is not None:
            with self._lock:
                item_id = int(item_id)
                if what == "delete_skill":
                    mem.delete_skill(item_id)
                elif what == "toggle_skill":
                    mem.set_skill_enabled(item_id, bool(value))
                elif what == "delete_correction":
                    mem.delete_correction(item_id)
                elif what == "set_reason":
                    mem.set_reason(item_id, str(value))
        return self.memory_state()

    # ---------------------------------------------------------------- voice
    def start_recording(self) -> dict:
        if self.stt is None:
            return {"ok": False, "error": "Voice input isn't ready (still loading, or no microphone)."}
        try:
            self.stt.start()
            return {"ok": True}
        except Exception as e:
            return {"ok": False, "error": f"Microphone error: {e}"}

    def stop_recording(self) -> dict:
        if self.stt is None or not self.stt.recording:
            return {"text": "", "ms": 0}
        try:
            text, ms = self.stt.stop_and_transcribe()
            return {"text": text, "ms": ms}
        except Exception as e:
            return {"text": "", "ms": 0, "error": str(e)}


class Api:
    """Methods JavaScript can call as `pywebview.api.<name>()`. Attributes starting with _ stay hidden."""

    def __init__(self, backend: Backend):
        self._b = backend

    def get_status(self):
        return self._b.status()

    def send(self, text):
        return self._b.send(text)

    def new_chat(self):
        self._b.new_chat()
        return True

    def correct(self, action_id, text, reason=None):
        return self._b.correct(action_id, text, reason)

    def memory_state(self):
        return self._b.memory_state()

    def memory_edit(self, what, item_id, value=None):
        return self._b.memory_edit(what, item_id, value)

    def start_recording(self):
        return self._b.start_recording()

    def stop_recording(self):
        return self._b.stop_recording()

    def set_mode(self, mode):
        return self._b.set_mode(mode)

    def set_tts(self, on):
        self._b.tts.enabled = bool(on)
        return self._b.tts.enabled

    def open_url(self, url):
        if isinstance(url, str) and url.startswith("https://"):
            webbrowser.open(url)
        return True


def _set_window_icon(window) -> None:
    ico = UI_DIR / "areis.ico"
    try:
        from System import Action  # pythonnet, available with pywebview's WinForms backend
        from System.Drawing import Icon

        form, icon = window.native, Icon(str(ico))

        def apply():
            form.Icon = icon

        # WinForms objects may only be touched on their own UI thread; `shown` runs on another one.
        form.BeginInvoke(Action(apply))
    except Exception as e:
        print(f"[app] couldn't set window icon: {e}")


def _redirect_output_if_windowless() -> None:
    # Under pythonw there is no console; keep prints and crashes in data\app.log.
    # (Store Python's pythonw hands out a non-None stdout that goes nowhere, so check the exe name too.)
    windowless = Path(sys.executable).name.lower() == "pythonw.exe"
    if not windowless:
        for stream in (sys.stdout, sys.stderr):  # never crash a thread over printing an emoji
            if stream is not None and hasattr(stream, "reconfigure"):
                stream.reconfigure(errors="replace")
    if windowless or sys.stdout is None or sys.stderr is None:
        LOG_PATH.parent.mkdir(exist_ok=True)
        f = open(LOG_PATH, "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = f
        print(f"\n--- AREIS app start {time.strftime('%Y-%m-%d %H:%M:%S')} ---")


def _selftest(window, backend: Backend) -> None:
    """Drive the real window: bridge, status, a send through the UI, then close."""
    def js(code):
        return window.evaluate_js(code)

    import os

    def step(msg):
        print(f"  ... {msg}", flush=True)

    watchdog = threading.Timer(300, lambda: (print("SELFTEST TIMEOUT", flush=True), os._exit(2)))
    watchdog.daemon = True
    watchdog.start()
    results = []
    step("waiting for the UI")
    try:
        for _ in range(60):
            if js("!!(window.areis && window.areis.ready)"):
                break
            time.sleep(0.5)
        results.append(("UI loaded and bridge connected", bool(js("!!(window.areis && window.areis.ready)"))))
        step("waiting for the local model")
        for _ in range(240):
            if backend.local_state != "starting":
                break
            time.sleep(0.5)
        time.sleep(1)
        results.append((f"local model status shown ({backend.local_state})",
                        "ready" in (js("document.getElementById('pill-local').className") or "")))
        step("sending 'play that song' through the UI")
        js("window.areis.submit('play that song')")
        for _ in range(120):
            if js("document.querySelectorAll('.msg.bot:not(.thinking)').length") >= 1:
                break
            time.sleep(0.5)
        reply = js("(document.querySelector('.msg.bot:not(.thinking) .text')||{}).innerText") or ""
        meta = js("(document.querySelector('.msg.bot:not(.thinking) .meta')||{}).innerText") or ""
        results.append((f"reply rendered: {reply[:70]!r}", bool(reply)))
        results.append((f"meta row: {meta.strip()[:70]!r}", "Local" in meta))
        step("clicking the Local mode button")
        js("document.querySelector('#mode button[data-mode=\"local\"]').click()")
        time.sleep(1.5)
        on = js("(document.querySelector('#mode button.on')||{}).dataset.mode") or ""
        results.append((f"mode switch: agent mode={backend.agent.router.mode}, highlighted={on}",
                        backend.agent.router.mode == "local" and on == "local"))
        # Phase 3: act, press Wrong, type the fix, check it was saved and reused (on a throwaway database).
        step("Phase 3: play, then correct it with the Wrong button")
        def bots():
            return js("document.querySelectorAll('.msg.bot:not(.thinking)').length") or 0

        def wait_bots(n):
            for _ in range(120):
                if bots() >= n:
                    return True
                time.sleep(0.5)
            return False

        n = bots()
        js("window.areis.submit('play numb by linkin park')")
        wait_bots(n + 1)
        has_fix = js("!!document.querySelector('.msg.bot:last-child .fixbtn')")
        results.append(("Wrong button shown under the action", bool(has_fix)))
        if has_fix:
            js("document.querySelector('.msg.bot:last-child .fixbtn').click()")
            time.sleep(0.4)
            js("document.querySelector('.fixform input').value = 'numb by linkin park live in texas'")
            js("document.querySelector('.fixform .go').click()")
            wait_bots(n + 2)
            badge = js("(document.querySelector('.msg.bot:last-child .badge.learned')||{}).innerText") or ""
            results.append((f"correction saved badge: {badge!r}", "saved" in badge))
            n = bots()
            js("window.areis.submit('play numb by linkin park')")
            wait_bots(n + 1)
            mem_badge = js("[...document.querySelectorAll('.msg.bot:last-child .badge.mem')].map(b => b.innerText).join(' | ')") or ""
            results.append((f"next time answered from memory: {mem_badge!r}", "correction" in mem_badge))
            js("window.areis.openMemory()")
            time.sleep(1)
            items = js("document.querySelectorAll('#drawer .item').length") or 0
            results.append((f"memory panel lists {items} item(s)", items >= 1))
            js("document.getElementById('drawer-close').click()")

        js("document.querySelector('#mode button[data-mode=\"auto\"]').click()")
        time.sleep(1)
        gem_state = backend.status()["gemini"]
        results.append((f"Gemini status shown: {gem_state}", gem_state in ("on", "unavailable", "no key")))
    except Exception as e:
        results.append((f"exception: {e}", False))
    for label, ok in results:
        print(("  ok   " if ok else "  FAIL ") + label, flush=True)
    print("SELFTEST " + ("PASSED" if all(ok for _, ok in results) else "FAILED"), flush=True)
    window.destroy()


def main() -> int:
    import webview

    _redirect_output_if_windowless()
    selftest = "--selftest" in sys.argv
    if sys.platform == "win32":
        # Own taskbar identity, so Windows shows the AREIS icon instead of Python's.
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("areis.agent.app")

    cfg = load_config()
    if selftest:  # never touch the real memory database during a self-test
        import tempfile
        cfg["memory"] = {**cfg.get("memory", {}), "db_path": str(Path(tempfile.mkdtemp()) / "selftest.db")}
        webbrowser.open = lambda *a, **k: True  # don't open videos while testing
    backend = Backend(cfg)
    if selftest:
        backend.tts.enabled = False
    window = webview.create_window(
        "AREIS", url=str(UI_DIR / "index.html"), js_api=Api(backend),
        width=1000, height=780, min_size=(560, 520), background_color="#1a1917",
    )
    backend.window = window
    window.events.shown += lambda: _set_window_icon(window)
    window.events.closed += backend.shutdown

    def on_start():
        threading.Thread(target=backend.boot, daemon=True, name="boot").start()
        if selftest:
            _selftest(window, backend)

    try:
        webview.start(on_start, private_mode=True)
    finally:
        backend.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
