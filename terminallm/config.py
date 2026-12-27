"""Configuration: a small JSON file under ~/.terminallm.

AWS credentials are never read, written or stored here. TerminaLLM relies on
the standard AWS credential chain (environment, SSO, profiles, roles).
"""

from __future__ import annotations

import json
import os
import re
import secrets
import time
from pathlib import Path

DEFAULT_MODEL = "us.amazon.ergo-1.0"
DEFAULT_REGION = "us-east-1"

DEFAULT_CONFIG: dict = {
    "model_id": DEFAULT_MODEL,
    "region": DEFAULT_REGION,
    "profile": None,          # AWS profile name; None = default credential chain
    "max_tokens": 4096,
    "max_turns": 50,          # model calls allowed per user message
    "shell_timeout": 120,     # seconds
    "compact_threshold": 100_000,  # context tokens that trigger auto-compaction; 0 = never
    "prompt_caching": False,  # explicit cache points; only for models that support them
    "tools_enabled": True,
    "memory_enabled": True,
    "streaming": True,
    "current_skill": None,
    # Your prices, to see costs: model ID -> US dollars per million tokens,
    # {"input": ..., "output": ..., "cache_read": ..., "cache_write": ...}
    "prices": {},
}


def config_dir() -> Path:
    override = os.environ.get("TERMINALLM_HOME")
    return Path(override).expanduser() if override else Path.home() / ".terminallm"


def config_file() -> Path:
    return config_dir() / "config.json"


def memory_dir() -> Path:
    return config_dir() / "memory"


def ensure_dirs() -> None:
    memory_dir().mkdir(parents=True, exist_ok=True)


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    path = config_file()
    if path.exists():
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(stored, dict):
                cfg.update({k: v for k, v in stored.items() if k in DEFAULT_CONFIG})
        except (ValueError, OSError, RecursionError):
            pass  # not JSON, or not even text: fall back to defaults
    return cfg


def save_config(cfg: dict) -> None:
    ensure_dirs()
    data = {k: cfg.get(k, default) for k, default in DEFAULT_CONFIG.items()}
    write_json_atomic(config_file(), data)


STALE_AFTER = 600  # seconds: no write takes that long, so a temporary file that old was left by one that was cut short


def _remove_stale_temporaries(path: Path) -> None:
    """Remove what a write of this file left beside it when the program was ended in
    the middle of it (a closed terminal, a machine that stopped):
    `<file>.<pid>.<8 hex>.tmp`, and the `<file>.tmp` of the versions before 0.19.3.
    Only those old enough that no write can still be at work on them."""
    left = re.compile(re.escape(path.name) + r"(\.\d+\.[0-9a-f]{8})?\.tmp")
    try:
        found = [entry for entry in path.parent.iterdir() if left.fullmatch(entry.name)]
    except OSError:
        return
    for entry in found:
        try:
            if time.time() - entry.stat().st_mtime > STALE_AFTER:
                entry.unlink()
        except OSError:
            pass  # on Windows, a file another program has open: the next write tries again


def write_json_atomic(path: Path, data) -> None:
    """Write beside the file, under a name no other writer has, then put it in
    place: a reader never finds half a file, and two sessions that write at the
    same moment do not write into each other's."""
    _remove_stale_temporaries(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)  # no half-written file is left beside it
        except OSError:
            pass
        raise
