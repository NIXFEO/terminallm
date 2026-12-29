"""The log of the turns: how each message of a session ended, when, and after how long.

It answers "why did it stop?" when the terminal no longer shows it: one line per
message in ~/.terminallm/logs/turns.log. A line holds facts about the work and
nothing of what was said in it: no text, no file name, no command, and of an
error its kind, not its message (AWS puts the account and the identity in some).
So it can be sent as it is to whoever helps.
"""

from __future__ import annotations

import os
import re
import traceback
from datetime import datetime
from pathlib import Path

from botocore.exceptions import BotoCoreError, ClientError

from .bedrock import BrokenAnswer
from .config import config_dir, file_mode, owner_only, private_dir

MAX_BYTES = 500_000  # about 2,500 messages: the file then becomes the previous one, and a new one is begun


def log_file() -> Path:
    return config_dir() / "logs" / "turns.log"


def about(failure: BaseException) -> dict:
    """What the log says of an error: its kind, and for one that is neither AWS's nor the
    connection's, where it came from in TerminaLLM. Not its message."""
    if isinstance(failure, BrokenAnswer):
        return {"error": failure.kind}
    if isinstance(failure, ClientError):
        return {"error": failure.response.get("Error", {}).get("Code") or type(failure).__name__}
    if isinstance(failure, BotoCoreError):
        return {"error": type(failure).__name__}
    places = [
        f"{frame.f_globals.get('__name__')}:{line}" for frame, line in traceback.walk_tb(failure.__traceback__)
        if str(frame.f_globals.get("__name__")).startswith("terminallm.")
    ]
    return {"error": type(failure).__name__, "at": places[-1] if places else ""}


def write(end: str, **facts) -> None:
    """Add a line: the time, how the turn ended, and the facts that are not empty, each
    as name=value. Raises OSError when it cannot be written."""
    path = log_file()
    private_dir(path.parent)
    _begin_a_new_one(path)
    said = {"end": end, **facts}
    line = " ".join([
        datetime.now().astimezone().isoformat(timespec="seconds"),
        *(f"{name}={_word(value)}" for name, value in said.items() if value),
    ])
    # In one write, added at the end: two sessions that write at the same moment do not mix their lines.
    log = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, file_mode())
    try:
        os.write(log, f"{line}\n".encode())
    finally:
        os.close(log)
    owner_only(path)


def _word(value) -> str:
    """A value on one line, without a space, and without the number of an AWS account, which
    the name of a model can hold (an application inference profile)."""
    return re.sub(r"\d{12}", "<account>", re.sub(r"[^\w.:/+-]+", "_", str(value)))[:200]


def _begin_a_new_one(path: Path) -> None:
    """When the log is long enough, or is not one we may add to: a run with `sudo` can have made it."""
    try:
        if path.stat().st_size >= MAX_BYTES or not os.access(path, os.W_OK):
            os.replace(path, path.with_name("turns.previous.log"))
    except OSError:
        pass  # none yet; or, on Windows, one that another program has open: the next line tries again
