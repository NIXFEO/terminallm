"""`terminallm doctor`: check, step by step, that everything needed to work is there.

Each check says what was found and, when something is wrong, what to do about it.
The model checks send three small requests (a few hundred tokens at most).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from . import hooks
from .bedrock import BedrockClient, describe_error
from .config import DamagedFile, config_file, damage_report, read_json
from .mcp_client import load_server_configs
from .pricing import parse_prices

OK, WARN, FAIL, SKIP = "ok", "warn", "fail", "skip"
PROMPT = [{"role": "user", "content": [{"text": "Reply with the single word OK."}]}]
MAX_TOKENS = 16
# The tool check asks for a real tool call. Models that think before they act
# need room for it, so this request gets a larger limit than the two others.
TOOL_PROMPT = [{"role": "user", "content": [{"text": "Call the ping tool now."}]}]
TOOL_MAX_TOKENS = 300
PING_TOOL = {"toolSpec": {
    "name": "ping",
    "description": "Does nothing. Only here to check that the model can call a tool.",
    "inputSchema": {"json": {"type": "object", "properties": {}, "required": []}},
}}


@dataclass
class Check:
    status: str       # OK, WARN, FAIL or SKIP
    label: str
    detail: str = ""
    advice: str = ""  # what to do, when something is wrong


def run(cfg: dict, workdir: Path, client: BedrockClient) -> Iterator[Check]:
    """Yield the checks one by one, so each can be shown as soon as it is known."""
    yield _settings(bool(cfg.get("memory_enabled", True)))
    yield _hooks()
    yield _mcp(workdir)

    ok, message = client.check_credentials()
    if not ok:
        yield Check(FAIL, "AWS credentials", "", message)
        for label in ("Model answers", "Streaming", "Tools", "Model list"):
            yield Check(SKIP, label, "not tried without credentials")
        return
    yield Check(OK, "AWS credentials", message)

    model, region = client.model_id, cfg.get("region") or ""
    profile = client.profile or ""
    where = f"{model} in {region}" if region else model

    answers = _timed(lambda: client.converse(PROMPT, max_tokens=MAX_TOKENS), model, region, profile)
    if answers.status != OK:
        yield Check(FAIL, "Model answers", where, answers.advice)
        yield Check(SKIP, "Streaming", "not tried: the model did not answer")
        yield Check(SKIP, "Tools", "not tried: the model did not answer")
    else:
        yield Check(OK, "Model answers", f"{where}, {answers.detail}")

        streaming = _timed(lambda: client.converse_stream(PROMPT), model, region, profile)
        if streaming.status == OK:
            yield Check(OK, "Streaming", streaming.detail)
        else:
            yield Check(
                WARN, "Streaming", "answers arrive, but not as a stream",
                f"{streaming.advice}\nStreaming needs bedrock:InvokeModelWithResponseStream, and a connection "
                "that does not cut the answer (a proxy or a VPN can). Without them, set \"streaming\": false "
                "in the settings file.",
            )

        reply: list = []
        tools = _timed(
            lambda: reply.append(
                client.converse(TOOL_PROMPT, tool_specs=[PING_TOOL], max_tokens=TOOL_MAX_TOKENS)
            ),
            model, region, profile,
        )
        if tools.status == OK and any("toolUse" in block for block in reply[0].content):
            yield Check(OK, "Tools", "the model called a tool when asked")
        elif tools.status == OK:
            yield Check(
                WARN, "Tools", "the model accepts tools but did not call one when asked",
                "Some models take tool definitions and never use them: they describe what they "
                "would do instead of doing it.\nRun the check again to be sure. If it stays, this "
                "model can only chat (--no-tools); to let TerminaLLM work on files, pick another "
                "one with /model <id>.",
            )
        else:
            yield Check(
                WARN, "Tools", "the model refused a request that offers a tool",
                f"{tools.advice}\nWith this model TerminaLLM can only chat (--no-tools). "
                "To let it work on files, pick a model that supports tools with /model <id>.",
            )

    try:
        count = len(client.list_models())
    except Exception:  # noqa: BLE001 - an error of a check is what it found, whatever it is
        # Many identities may invoke a model without being allowed to list them: not a problem.
        yield Check(SKIP, "Model list", "not open to your identity; optional, only /models needs it")
    else:
        yield Check(OK, "Model list", f"{count} models and inference profiles visible")


def _timed(call, model: str, region: str, profile: str = "") -> Check:
    start = time.monotonic()
    try:
        call()
    except Exception as e:  # noqa: BLE001 - as for the list of models
        return Check(FAIL, "", "", describe_error(e, model, region, profile))
    return Check(OK, "", f"{time.monotonic() - start:.1f} s")


def _settings(memory_enabled: bool = True) -> Check:
    """The settings file, and what is wrong in the others that a save puts back whole (`config._saved_whole`)."""
    path, wrong = config_file(), damage_report(memory_enabled)
    try:
        stored = read_json(path, dict)
    except (OSError, DamagedFile):
        found = f"{path} cannot be read, defaults in use"
    else:
        found = str(path) if path.exists() else f"no settings file yet, defaults in use ({path})"
        wrong += [f"{p}: not used." for p in parse_prices(stored.get("prices"))[1]]
    return Check(WARN if wrong else OK, "Settings", found, "\n".join(wrong))


def _hooks() -> Check:
    try:
        found = hooks.load_hooks()
    except hooks.HookConfigError as e:
        return Check(FAIL, "Hooks", "", f"{e}\nTerminaLLM does not start until it is fixed or removed.")
    return Check(OK, "Hooks", f"{len(found)} declared" if found else "none declared")


def _mcp(workdir: Path) -> Check:
    servers, problems = load_server_configs(workdir)
    detail = f"{len(servers)} declared (not started by this check)" if servers else "none declared"
    if problems:
        return Check(WARN, "MCP servers", detail, "\n".join(problems))
    return Check(OK, "MCP servers", detail)


def failed(checks: list[Check]) -> bool:
    return any(c.status == FAIL for c in checks)
