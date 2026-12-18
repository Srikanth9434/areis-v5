"""Loads config.toml (falling back to config.example.toml for any missing key)."""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_PATH = PROJECT_ROOT / "config.example.toml"


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _read_toml(path: Path) -> dict:
    # utf-8-sig: tolerate the BOM that Windows PowerShell 5 / some editors add, which tomllib rejects.
    try:
        return tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except tomllib.TOMLDecodeError as e:
        raise SystemExit(f"[config] {path.name} has a syntax error: {e}") from None


def config_path() -> Path:
    return Path(os.environ.get("AREIS_CONFIG", PROJECT_ROOT / "config.toml"))


def load_config() -> dict:
    cfg = _read_toml(EXAMPLE_PATH)
    path = config_path()
    if path.exists():
        cfg = _deep_merge(cfg, _read_toml(path))
    else:
        print(f"[config] {path.name} not found, using defaults from {EXAMPLE_PATH.name}")
    if not cfg["gemini"].get("api_key") and os.environ.get("GEMINI_API_KEY"):
        cfg["gemini"]["api_key"] = os.environ["GEMINI_API_KEY"]
    return cfg
