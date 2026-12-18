"""Start llama-server with the flags from config.toml.

    python -m areis.server          # start it (Ctrl+C to stop)
    python -m areis.server --print  # only show the command

Flags that matter for this project:
  --jinja   use the chat template embedded in the GGUF. Without it llama-server
            does NOT parse Qwen's <tool_call> output into OpenAI `tool_calls`,
            and tool calling silently stops working.
  -ngl N    layers offloaded to the GPU (see gpu_layers in config).
  -c N      context size.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

from .config import load_config


def build_command(cfg: dict) -> list[str]:
    llm = cfg["local_llm"]
    url = urlparse(llm["base_url"])
    return [
        str(llm["llama_server_path"]),
        "-m", str(llm["model_path"]),
        "--jinja",
        "-ngl", str(llm["gpu_layers"]),
        "-c", str(llm["ctx_size"]),
        "--host", url.hostname or "127.0.0.1",
        "--port", str(url.port or 8080),
        *[str(a) for a in llm.get("extra_args", [])],
    ]


def main() -> int:
    cfg = load_config()
    cmd = build_command(cfg)
    print("llama-server command:\n  " + subprocess.list2cmdline(cmd) + "\n")
    if "--print" in sys.argv:
        return 0

    missing = [p for p in (cmd[0], cfg["local_llm"]["model_path"]) if not Path(p).exists()]
    if missing:
        for p in missing:
            print(f"Not found: {p}")
        print("Fix llama_server_path / model_path in config.toml.")
        return 1

    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
