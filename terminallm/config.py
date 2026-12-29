"""Configuration: a small JSON file under ~/.terminallm, and that folder itself:
who may read what is kept in it, and how its files are read and written.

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


def _saved_whole() -> dict[Path, type]:
    """The files that hold the settings, the approvals, the sessions and their
    summaries, each with the kind of thing it holds: a save reads the file
    (`read_json`) and puts it back whole, changed."""
    home, memory = config_dir(), memory_dir()
    return {
        config_file(): dict, home / "permissions.json": dict,
        memory / "sessions.json": list, memory / "long_term.json": list,
    }


def kept_files() -> list[Path]:
    """The files TerminaLLM itself writes in its settings folder, with what a write
    that was cut short left beside them (`_temporaries`). Those the user writes
    there (`mcp.json`, `hooks.json`, skills, commands, `TERMINALLM.md`) are not
    among them, and the kept conversations are not either (see `keep_private`)."""
    home = config_dir()
    replaced = [*_saved_whole(), home / "mcp-tokens.json"]
    found = [home / "input_history", *(left for path in replaced for left in _temporaries(path))]
    try:
        found += sorted(log for name in ("mcp-*.log", "turns*.log") for log in (home / "logs").glob(name))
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
    that two accounts share. No command is run then: it would go without the
    settings, the approvals or the sessions kept there, and could save none.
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


class DamagedFile(ValueError):
    """What a save puts in a file cannot be had from it: it holds something else, or a
    link does not lead to it. The message names the file, or the link."""


def leads_nowhere(path: Path) -> str:
    """For a file that is not found: what to say when a link, its own or that of a folder
    above it, leads to a place that is not there (a disk that is not mounted, for
    instance). The file may well exist, then. Empty when there is no such link."""
    for place in (path, *path.parents):
        # Not `islink`, which says no of a junction, the link to a folder that Windows lets any account make.
        if os.path.lexists(place) and not os.path.exists(place):
            what = "file" if place == path else "folder"
            return f"{place} leads to a {what} that is not there: {os.path.realpath(place)} (is its disk mounted?)"
    return ""


def read_json(path: Path, kind: type):
    """What one of the files of `_saved_whole` holds: a `kind`, dict or list, empty
    when there is no file or nothing in it (a machine that stopped can leave one so).
    In every other case this raises, OSError when the file cannot be read and
    DamagedFile when it holds something else, and a save that meets either
    stops there. Taken for empty, the file would be written over and what it
    holds lost: the sessions of every other project, or settings typed by hand
    with one comma too many."""
    try:
        text = path.read_text(encoding="utf-8-sig")  # with or without the mark some editors begin a file with
        data = json.loads(text) if text.strip("\0 \t\r\n") else kind()
    except FileNotFoundError:
        if nowhere := leads_nowhere(path):  # taken for no file, a save would put one in the place of the link
            raise DamagedFile(nowhere) from None
        return kind()
    except (ValueError, RecursionError) as e:  # not JSON, or not even text
        raise DamagedFile(f"{path} is not valid JSON: {e}") from None
    if not isinstance(data, kind):
        raise DamagedFile(f"{path} does not hold {'an object' if kind is dict else 'a list'}, as it should")
    return data


def damage_report(memory_enabled: bool = True) -> list[str]:
    """What is wrong in the files of `_saved_whole`, a line each, for the start of
    a session: a file that cannot be used, which is left as it is until its
    owner sees to it, and a setting that is not what it should be, which is not
    used. With memory disabled, those of the memory are not looked at here: the
    commands that still read them (`/history`, `/memory clear`) say it themselves."""
    found = []
    for path, kind in _saved_whole().items():
        if path.parent == memory_dir() and not memory_enabled:
            continue
        try:
            held = read_json(path, kind)
        except (OSError, DamagedFile) as e:
            found.append(f"{e}. What it holds is not used, and nothing is saved in it until you fix or remove it.")
            continue
        if path == config_file():
            for key in held:
                if key in DEFAULT_CONFIG and not _usable(key, held[key]):
                    default = DEFAULT_CONFIG[key]
                    found.append(
                        f'"{key}" in {path} must be {"a number" if isinstance(default, int) else "a text in quotes"}: '
                        f'it is not used (the default is {"none" if default is None else default}).'
                    )
    return list(dict.fromkeys(found))  # of two files behind the same link, the link is one thing to say


def _usable(key: str, value) -> bool:
    """Whether a setting can be what the code that reads it takes it for: a number,
    or a text, where its default is one. Nothing at all (`null`) is left to that
    code: the default most often, never for `compact_threshold`."""
    default = DEFAULT_CONFIG[key]
    if isinstance(default, (bool, dict)):
        return True  # anything is true or false, and the prices have a check of their own
    if not isinstance(default, int):
        return value is None or isinstance(value, str)
    if value is True:
        return False  # int() would make 1 of it
    try:
        int(value or 0)
    except (TypeError, ValueError, OverflowError):
        return False
    return True


def load_config() -> dict:
    """The settings: the file's, or the default where the file has none that can be
    used (`damage_report` says so)."""
    cfg = dict(DEFAULT_CONFIG)
    try:
        stored = read_json(config_file(), dict)
    except (OSError, DamagedFile):
        return cfg
    cfg.update({k: v for k, v in stored.items() if k in DEFAULT_CONFIG and _usable(k, v)})
    return cfg


def save_config(changed: dict) -> None:
    """Put these settings in the file, and leave what else it holds as it is there now,
    which may not be what was loaded: the user corrects the file while a session is open.
    A value that cannot be used, or a name that is no setting, stays there too, for its
    owner to see. A setting that the file does not name is added with its default."""
    held = read_json(config_file(), dict)  # raises where what the file holds would be lost
    private_dir(config_dir())
    write_json_atomic(config_file(), {**DEFAULT_CONFIG, **held, **changed})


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
    of the one it replaces do not last. The error of a write that fails names
    the file, not the one made beside it."""
    _remove_stale_temporaries(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        text = json.dumps(data, indent=2, ensure_ascii=False)
        text.encode("utf-8")
    except UnicodeEncodeError:  # a byte that is no character, typed or in the name of a folder
        text = json.dumps(data, indent=2)  # escaped, it can be written, and is read back as it was
    except RecursionError:  # Python 3.12 can read more levels than it writes
        raise DamagedFile(f"{path} holds something that is nested too deep to be written again") from None
    try:
        # O_EXCL: the name is new, and a file or a link found under it is nobody's to write into.
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, file_mode()), "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException as e:
        try:
            tmp.unlink(missing_ok=True)  # no half-written file is left beside it
        except OSError:
            pass
        if isinstance(e, OSError) and e.errno is not None:
            raise OSError(e.errno, e.strerror, str(path)) from None
        raise
