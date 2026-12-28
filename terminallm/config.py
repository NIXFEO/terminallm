"""Configuration: a small JSON file under ~/.terminallm, and that folder itself:
who may read what is kept in it, and how its files are written.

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
from typing import Optional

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


ON_WINDOWS = os.name == "nt"


def _owner(path: Path) -> Optional[int]:
    """The account a file or a folder belongs to; None when there is nothing there."""
    try:
        return os.stat(path).st_uid
    except OSError:
        return None


def ours() -> bool:
    """Whether the settings folder is the one of the account that runs the command:
    what is kept in it is then closed to every other account.

    - Not in the folder of someone else, where the settings, the approvals, the
      sessions and the logs are made as any other file. (The tokens, the lines
      typed and the kept conversations are made for whoever writes them only,
      whatever the folder.) `sudo terminallm` is the case that matters: on macOS
      the settings folder stays the user's, and what root writes there belongs to
      root. Closed to all but root, the settings and the sessions would be lost
      to the user.
    - Never on Windows. A mode only says there whether a file is read-only, and
      0o700 given to a new folder can close it to the very user, when the command
      was started as an administrator. What is kept there relies on the
      protection of the user's folder."""
    if ON_WINDOWS:
        return False
    home, me = config_dir(), os.geteuid()
    if _owner(home) not in (None, me):
        return False
    if me != 0:
        return True  # a folder that is missing will be ours, wherever it is made
    above = home.parent
    while _owner(above) is None and above != above.parent:
        above = above.parent
    return _owner(above) in (None, 0)  # root's own folder is in a folder of root's


def private_dir(path: Path) -> None:
    """Make a folder of the settings folder, with the settings folder itself and
    what lies between them when they are missing, each for its owner only (see
    `ours`). A folder that is there already keeps its modes here (see
    `keep_private`)."""
    home, mode = config_dir(), 0o700 if ours() else 0o777
    home.parent.mkdir(parents=True, exist_ok=True)  # what lies above the settings folder is not TerminaLLM's
    current = home
    for part in ("", *path.relative_to(home).parts):
        current = current / part
        try:
            os.mkdir(current, mode)
        except OSError:  # it is there already; of a folder that is there, a system can also say that it is read-only
            if not current.is_dir():
                raise


def file_mode() -> int:
    """What a new file of the settings folder is made with: for its owner only (see `ours`)."""
    return 0o600 if ours() else 0o666


def ensure_dirs() -> None:
    private_dir(memory_dir())


def owner_only(path, create: bool = False) -> None:
    """Take away what the group and the others may do with this file. Whether
    its owner may read and write it stays as it is: a file made read-only stays
    read-only. With `create`, a file that is missing is made, for its owner only.
    Nothing changes on Windows, nor in the settings folder of someone else (see
    `ours`), nor for what another account put there: the logs can be in a folder
    that others write in, where a link of theirs can lead to any file of ours.
    Nothing is raised: what cannot be made or changed is left as it is."""
    try:
        if os.path.isfile(path):
            modes = os.stat(path).st_mode & 0o7777
            # Only where there is something to take away, and only what is ours: of a link, the link itself.
            if modes & ~0o600 and ours() and os.lstat(path).st_uid == os.geteuid():
                os.chmod(path, modes & 0o600)
        elif create:
            os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600))
    except OSError:
        pass


def _owner_only_dir(path) -> None:
    """The same for a folder: what its owner may do with it stays as it is.
    `keep_private`, which is all that calls it, has looked at `ours` already.
    The folder a link leads to is left as it is: TerminaLLM did not make it, and
    others may use it."""
    try:
        if os.path.isdir(path) and not os.path.islink(path):
            modes = os.stat(path).st_mode & 0o7777
            if modes & ~0o700:
                os.chmod(path, modes & 0o700)
    except OSError:
        pass


def _saved_whole() -> list[Path]:
    """The files that hold the settings, the approvals, the sessions and their
    summaries: a save reads the file and puts it back whole, changed."""
    home, memory = config_dir(), memory_dir()
    return [config_file(), home / "permissions.json", memory / "sessions.json", memory / "long_term.json"]


def kept_files() -> list[Path]:
    """The files TerminaLLM itself writes in its settings folder, with what a write
    that was cut short left beside them (`_temporaries`). Those the user writes
    there (`mcp.json`, `hooks.json`, skills, commands, `TERMINALLM.md`) are not
    among them, and the kept conversations are not either (see `keep_private`)."""
    home = config_dir()
    replaced = [*_saved_whole(), home / "mcp-tokens.json"]
    found = [home / "input_history", *(left for path in replaced for left in _temporaries(path))]
    try:
        found += sorted((home / "logs").glob("mcp-*.log"))
    except OSError:
        pass  # a folder that cannot be listed
    return replaced + found


def keep_private() -> None:
    """What TerminaLLM keeps in its settings folder is its owner's only: at the
    start of a command, what an older version left there with ordinary modes
    loses what the group and the others may do. Never a right more, for anyone.

    - The files TerminaLLM writes (`kept_files`), wherever the settings folder is,
      and the kept conversations of each project, a folder (one file before
      0.17). These have always been made closed: another program may have opened
      them since (a copy, a restore).
    - The settings folder itself and the folders TerminaLLM makes in it, when it
      is the default one, `~/.terminallm`. Another one, named with
      `TERMINALLM_HOME`, is its owner's choice and may hold other things: it
      keeps its modes, and so do the folders already in it. What TerminaLLM
      makes there is made for its owner only all the same.
    - The files the user writes there are left as they are: in the default
      folder they are behind the folder.

    Nothing changes on Windows, nor in the settings folder of someone else (see `ours`)."""
    if not ours():
        return
    home, conversations = config_dir(), memory_dir() / "resume"
    try:
        default = os.path.samefile(home, os.path.expanduser("~/.terminallm"))
    except OSError:
        default = False  # one of them is not there
    if default:  # also when TERMINALLM_HOME names that one, in whatever words
        # The settings folder itself may be a link, to where its owner keeps it: what it leads to is closed.
        for folder in (os.path.realpath(home), memory_dir(), conversations, home / "logs"):
            _owner_only_dir(folder)
    try:
        of_each_project = list(conversations.iterdir())
    except OSError:
        of_each_project = []  # none kept yet, or a folder that cannot be listed
    for kept in of_each_project:  # named by TerminaLLM (`memory._digest`): what has another name is not its own
        if re.fullmatch(r"[0-9a-f]{16}", kept.name):
            _owner_only_dir(kept)
        elif re.fullmatch(r"[0-9a-f]{16}\.json", kept.name):
            owner_only(kept)
    for path in kept_files():
        owner_only(path)


def closed_to_us() -> bool:
    """Whether the account that runs the command cannot read what is kept in the
    settings folder: it may not enter the folder, or the one a linked file leads
    to; or a file that a save puts back whole is closed to it, as in a folder
    that two accounts share. No command is run then: taken for empty, such a file
    would be replaced at the next save, and what it holds would be lost.
    The tokens and the input history are not looked at: under `sudo` they are
    made for root only, and that must not stop the user."""
    for path in _saved_whole():
        try:
            os.stat(path)
        except PermissionError:
            return True
        except OSError:
            continue  # not there yet, for instance
        if not os.access(path, os.R_OK):
            return True
    return False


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


def _temporaries(path: Path) -> list[Path]:
    """What a write of this file leaves beside it when the program is ended in the
    middle of it (a closed terminal, a machine that stopped):
    `<file>.<pid>.<8 hex>.tmp`, and `<file>.tmp` for the tokens and for the
    versions before 0.19.3."""
    left = re.compile(re.escape(path.name) + r"(\.\d+\.[0-9a-f]{8})?\.tmp")
    try:
        return sorted(entry for entry in path.parent.iterdir() if left.fullmatch(entry.name))
    except OSError:
        return []


def _remove_stale_temporaries(path: Path) -> None:
    """Remove what earlier writes of this file left beside it: only what is old
    enough that no write can still be at work on it."""
    for entry in _temporaries(path):
        try:
            if time.time() - entry.stat().st_mtime > STALE_AFTER:
                entry.unlink()
        except OSError:
            pass  # on Windows, a file another program has open: the next write tries again


def write_json_atomic(path: Path, data) -> None:
    """Write beside the file, under a name no other writer has, then put it in
    place: a reader never finds half a file, and two sessions that write at the
    same moment do not write into each other's. The file is made for its owner
    only (see `ours`): what is put in place is a new file each time, so the modes
    of the one it replaces do not last."""
    _remove_stale_temporaries(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    text = json.dumps(data, indent=2, ensure_ascii=False)
    try:
        # O_EXCL: the name is new, and a file or a link found under it is nobody's to write into.
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, file_mode()), "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)  # no half-written file is left beside it
        except OSError:
            pass
        raise
