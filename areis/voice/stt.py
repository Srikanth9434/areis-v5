"""Speech-to-text with faster-whisper.

Whisper runs on the CPU (int8) on purpose: the 7B model already needs nearly
all of the 6 GB of VRAM, and base.en on CPU transcribes a short command in
well under a second.

Recording is start()/stop() so both the terminal (Enter to stop) and the app
(mic button) can drive it.
"""
from __future__ import annotations

import threading
import time

SAMPLE_RATE = 16000


class SpeechToText:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._model = None
        self._load_lock = threading.Lock()
        self._stream = None
        self._chunks: list = []

    def _load(self):
        with self._load_lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                print(f"[stt] loading whisper '{self.cfg['whisper_model']}' (first run downloads it)...")
                self._model = WhisperModel(
                    self.cfg["whisper_model"],
                    device=self.cfg["whisper_device"],
                    compute_type=self.cfg["whisper_compute_type"],
                )
        return self._model

    def warm_up(self) -> None:
        self._load()

    @property
    def recording(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        import sounddevice as sd

        if self._stream is not None:
            return
        self._chunks = []
        device = self.cfg.get("mic_device", -1)
        device = None if device is None or device < 0 else device

        def callback(indata, frames, t, status):
            self._chunks.append(indata.copy())

        self._stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                      device=device, callback=callback)
        self._stream.start()

    def stop(self):
        import numpy as np

        if self._stream is None:
            return np.zeros(0, dtype="float32")
        self._stream.stop()
        self._stream.close()
        self._stream = None
        if not self._chunks:
            return np.zeros(0, dtype="float32")
        return np.concatenate(self._chunks)[:, 0]

    def transcribe(self, audio) -> str:
        if audio.size < SAMPLE_RATE * 0.3:  # under 0.3 s: nothing said
            return ""
        model = self._load()
        segments, _ = model.transcribe(audio, language="en", beam_size=1, vad_filter=True)
        return " ".join(s.text.strip() for s in segments).strip()

    def stop_and_transcribe(self) -> tuple[str, int]:
        audio = self.stop()
        start = time.perf_counter()
        text = self.transcribe(audio)
        return text, int((time.perf_counter() - start) * 1000)

    def listen(self) -> tuple[str, int]:
        """Terminal push-to-talk: record until Enter."""
        self.start()
        try:
            input("  [recording... press Enter to stop]")
        finally:
            text_ms = self.stop_and_transcribe()
        return text_ms
