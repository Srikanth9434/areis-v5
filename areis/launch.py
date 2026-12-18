"""One-step start: llama-server (hidden, if not already running) + the agent.

    python -m areis.launch [--keep-server] [any areis flags, e.g. --debug]

If this script starts llama-server, it stops it again when you quit, freeing the
VRAM. The server process is tied to this one through a Windows job object, so
even closing the window with the X button takes the server down with it.
--keep-server leaves it running so the next start skips the ~15 s model load.
If a server is already running (e.g. you started one yourself), it is reused and
never stopped.
"""
from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

from .config import PROJECT_ROOT, load_config
from .llm.local import LocalLLM
from .server import build_command

LOG_PATH = PROJECT_ROOT / "data" / "llama-server.log"
LOAD_TIMEOUT_S = 180


def _kill_with_parent(proc: subprocess.Popen):
    """Put proc in a job object that kills it when this Python process exits, however it exits."""
    if sys.platform != "win32":
        return None

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in
                    ("Read", "Write", "Other", "ReadTransfer", "WriteTransfer", "OtherTransfer")]

    class BASIC_LIMITS(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class EXTENDED_LIMITS(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BASIC_LIMITS), ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    job = k32.CreateJobObjectW(None, None)
    info = EXTENDED_LIMITS()
    info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    ok = k32.SetInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info))
    ok = ok and k32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(int(proc._handle)))
    return job if ok else None  # keep the handle alive; it closes when Python exits


def _tail(path: Path, n: int = 15) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except OSError:
        return "(no log)"


def start_server(cfg: dict, keep: bool) -> subprocess.Popen | None:
    cmd = build_command(cfg)
    for p in (cmd[0], cfg["local_llm"]["model_path"]):
        if not Path(p).exists():
            print(f"[launch] not found: {p}\n         fix llama_server_path / model_path in config.toml")
            return None
    LOG_PATH.parent.mkdir(exist_ok=True)
    log = open(LOG_PATH, "w", encoding="utf-8")
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
    if not keep:
        proc._areis_job = _kill_with_parent(proc)
    return proc


def main() -> int:
    keep = "--keep-server" in sys.argv
    sys.argv = [a for a in sys.argv if a != "--keep-server"]  # the agent's own flags pass through

    cfg = load_config()
    llm = LocalLLM(cfg["local_llm"])
    proc = None

    if llm.health()[0]:
        print("[launch] llama-server already running; using it.")
    else:
        print("[launch] starting the local model (hidden; log in data\\llama-server.log)...")
        proc = start_server(cfg, keep)
        if proc is None:
            return 1
        start = time.time()
        while True:
            if proc.poll() is not None:
                print(f"[launch] llama-server exited (code {proc.returncode}). Last log lines:\n{_tail(LOG_PATH)}")
                return 1
            if llm.health()[0]:
                break
            if time.time() - start > LOAD_TIMEOUT_S:
                print(f"[launch] model didn't load within {LOAD_TIMEOUT_S}s. Last log lines:\n{_tail(LOG_PATH)}")
                proc.kill()
                return 1
            time.sleep(1)
        print(f"[launch] model loaded in {time.time() - start:.0f}s.")

    try:
        from .__main__ import main as agent_main
        return agent_main()
    finally:
        if proc is not None and not keep:
            print("[launch] stopping the local model (frees GPU memory)...")
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    sys.exit(main())
