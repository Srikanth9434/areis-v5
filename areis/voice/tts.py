"""Text-to-speech through Windows SAPI (pyttsx3).

A fresh engine per utterance: reusing one pyttsx3 engine on Windows is known to
hang on the second runAndWait() call.
"""
from __future__ import annotations

import queue
import threading


def _clean(text: str) -> str:
    # Drop emoji/symbols (common in YouTube titles) so SAPI doesn't read them out by name.
    return "".join(ch for ch in text if not (0x2600 <= ord(ch) <= 0x27BF or ord(ch) >= 0x1F000)).strip()


class TextToSpeech:
    def __init__(self, cfg: dict):
        self.enabled = cfg.get("tts_enabled", True)
        self.rate = cfg.get("tts_rate", 185)
        self.volume = cfg.get("tts_volume", 1.0)

    def say(self, text: str) -> None:
        text = _clean(text)
        if not self.enabled or not text:
            return
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
            engine.setProperty("volume", self.volume)
            engine.say(text)
            engine.runAndWait()
            engine.stop()
        except Exception as e:  # speech is a nice-to-have; never crash the loop over it
            print(f"[tts] failed: {e}")


class SpeechWorker:
    """Speaks in a background thread (one at a time) so the app window never freezes."""

    def __init__(self, tts: TextToSpeech):
        self.tts = tts
        self._q: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._run, daemon=True, name="tts").start()

    def speak(self, text: str) -> None:
        if self.tts.enabled and text:
            self._q.put(text)

    def _run(self) -> None:
        try:
            import comtypes  # SAPI is COM: each thread that uses it must initialise COM

            comtypes.CoInitialize()
        except Exception as e:
            print(f"[tts] COM init failed: {e}")
        while True:
            self.tts.say(self._q.get())
