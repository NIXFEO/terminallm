"""MCP servers: external tools the model can call.

Configuration uses the usual `mcpServers` layout:

    {"mcpServers": {
        "files":  {"command": "npx", "args": ["-y", "some-mcp-server"], "env": {"KEY": "${MY_KEY}"}},
        "remote": {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ${TOKEN}"}},
        "signin": {"url": "https://example.com/mcp", "auth": "oauth"}
    }}

It is read from two places:

    ~/.terminallm/mcp.json            your own servers, trusted
    <working directory>/.mcp.json     servers proposed by the project

A project file can make your machine run any command, so each of its servers
must be approved by the user before it is started. `${NAME}` is replaced from
the environment, so secrets do not have to be written in these files.
"auth": "oauth" (your own servers only) signs in through the browser; see
mcp_oauth.py.

The MCP SDK is asynchronous; the rest of TerminaLLM is not. All servers live
on one event loop in a background thread, and calls are handed over to it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import signal
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .config import config_dir, file_mode, leads_nowhere, owner_only, private_dir

CONNECT_TIMEOUT = 30
ENDING_TIMEOUT = 8  # seconds given to the servers whose start was given up to be ended, when the servers are closed
CALL_TIMEOUT = 120
_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]")


@dataclass
class ServerConfig:
    name: str
    source: str                       # "user" | "project"
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    cwd: Optional[str] = None
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    auth: str = ""                    # "" | "oauth"

    def summary(self) -> str:
        """What starting this server does, without secret values."""
        if self.url:
            return self.url
        return " ".join([self.command, *self.args])

    def resolved_url(self) -> str:
        return _expand(self.url)

    def fingerprint(self) -> str:
        """Changes whenever what would be run or contacted changes."""
        payload = json.dumps(
            [self.command, self.args, sorted(self.env.items()), self.cwd, self.url, sorted(self.headers.items())],
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def approval_key(self) -> str:
        return f"mcpserver:{self.name}:{self.fingerprint()}"


def _expand(value: Any) -> str:
    return _ENV_RE.sub(lambda m: os.environ.get(m.group(1), ""), str(value))


def parse_config(data: Any, source: str) -> tuple[dict[str, ServerConfig], list[str]]:
    """Returns (servers, problems). The fingerprint covers the file as written,
    before ${NAME} expansion, so approvals do not depend on secret values."""
    servers: dict[str, ServerConfig] = {}
    problems: list[str] = []
    entries = data.get("mcpServers") if isinstance(data, dict) else None
    if not isinstance(entries, dict):
        return servers, ["no \"mcpServers\" object"]
    for name, raw in entries.items():
        if not isinstance(raw, dict) or raw.get("disabled") is True:
            continue
        command, url = raw.get("command"), raw.get("url")
        args, env, headers = raw.get("args") or [], raw.get("env") or {}, raw.get("headers") or {}
        if not ((isinstance(command, str) and command) or (isinstance(url, str) and url)):
            problems.append(f"{name}: needs a \"command\" or a \"url\"")
            continue
        if not isinstance(args, list) or not isinstance(env, dict) or not isinstance(headers, dict):
            problems.append(f"{name}: \"args\" must be a list, \"env\" and \"headers\" objects")
            continue
        auth = raw.get("auth") or ""
        if auth:
            if auth != "oauth":
                problems.append(f"{name}: \"auth\" can only be \"oauth\"")
                continue
            if not (isinstance(url, str) and url):
                problems.append(f"{name}: \"auth\": \"oauth\" needs a \"url\"")
                continue
            if source != "user":
                # A cloned repository must not be able to start a sign-in in the user's name.
                problems.append(f"{name}: ignored, OAuth sign-in is only for servers in your own mcp.json")
                continue
        servers[str(name)] = ServerConfig(
            name=str(name), source=source,
            command=str(command or ""), args=[str(a) for a in args],
            env={str(k): str(v) for k, v in env.items()},
            cwd=str(raw["cwd"]) if raw.get("cwd") else None,
            url=str(url or ""), headers={str(k): str(v) for k, v in headers.items()},
            auth=str(auth),
        )
    return servers, problems


def load_server_configs(workdir: Optional[Path]) -> tuple[list[ServerConfig], list[str]]:
    """User servers, then project servers (a project cannot replace a user server)."""
    found: dict[str, ServerConfig] = {}
    problems: list[str] = []
    sources = [(config_dir() / "mcp.json", "user")]
    if workdir:
        sources.append((Path(workdir) / ".mcp.json", "project"))
    for path, source in sources:
        try:
            path.stat()  # an error in a folder that is closed, where `is_file` may only say no
            if not path.is_file():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, NotADirectoryError):
            if nowhere := leads_nowhere(path):
                problems.append(nowhere)
            continue
        except (OSError, ValueError, RecursionError) as e:  # closed, not JSON, or not even text
            problems.append(f"{path.name}: cannot be read ({e})")
            continue
        servers, issues = parse_config(data, source)
        problems += [f"{path.name}: {issue}" for issue in issues]
        for name, cfg in servers.items():
            if name in found:
                problems.append(f"{path.name}: server '{name}' ignored, the name is already used by your own config")
            else:
                found[name] = cfg
    return list(found.values()), problems


@dataclass
class McpTool:
    server: str
    name: str            # the server's own name for the tool
    full_name: str       # the name the model sees
    description: str
    schema: dict

    def spec(self) -> dict:
        return {"toolSpec": {
            "name": self.full_name,
            "description": self.description,
            "inputSchema": {"json": self.schema},
        }}


@dataclass
class _Server:
    config: ServerConfig
    ready: threading.Event = field(default_factory=threading.Event)
    client: Any = None
    tools: list[McpTool] = field(default_factory=list)
    error: str = ""
    stop: Any = None     # asyncio.Event, created on the loop
    task: Any = None
    signing_in: bool = False  # waiting for the user in the browser
    ended: threading.Event = field(default_factory=threading.Event)  # its task is over: a local server is ended


def _root_cause(exc: BaseException) -> str:
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    text = str(exc).strip() or type(exc).__name__
    return text.splitlines()[0][:300]


def _whatever_is_pressed(wait, seconds: float):
    """`wait(seconds)`, taken up again for what is left of its time when Ctrl+C cuts it short. Closing
    the servers has its own limits; a key that ended one of its waits, or cancelled the task that is
    ending a server, would leave that server running. What `wait` returns or raises when its time is
    over is returned or raised."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            return wait(max(0.0, deadline - time.monotonic()))
        except KeyboardInterrupt:
            pass


def open_log(server: str):
    """The file a local server's error output is added to, in the settings folder:
    for its owner only, like its folder (see `config.ours`), since a server may
    write there whatever it was given. One left by an older version is made so."""
    log_dir = config_dir() / "logs"
    private_dir(log_dir)
    path = log_dir / f"mcp-{_NAME_RE.sub('_', server)}.log"
    log = os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, file_mode()), "a", encoding="utf-8")
    owner_only(path)
    return log


class McpManager:
    def __init__(self, workdir: Optional[Path] = None, on_login=None):
        """`on_login(server name, address)` shows the user where to sign in to an
        OAuth server. Without it, a server that needs a sign-in fails to start."""
        self.workdir = str(workdir) if workdir else None
        self.on_login = on_login
        self.servers: dict[str, _Server] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._names: set[str] = set()

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def start(self, configs: list[ServerConfig], timeout: float = CONNECT_TIMEOUT) -> None:
        """Connect to every server at once and wait until each is ready or has failed."""
        if not configs:
            return
        if self._loop is None:
            self._loop = asyncio.new_event_loop()
            self._thread = threading.Thread(target=self._loop.run_forever, name="mcp", daemon=True)
            self._thread.start()
        started = []
        for cfg in configs:
            server = _Server(cfg)
            self.servers[cfg.name] = server
            server.task = asyncio.run_coroutine_threadsafe(self._serve(server), self._loop)
            started.append(server)
        for server in started:
            deadline = time.monotonic() + timeout
            try:
                while not server.ready.wait(0.1):
                    if server.signing_in:
                        # The user is in the browser: the sign-in has its own, longer limit.
                        deadline = time.monotonic() + timeout
                    elif time.monotonic() > deadline:
                        server.error = f"no answer after {int(timeout)}s"
                        server.task.cancel()
                        break
            except KeyboardInterrupt:
                server.error = "sign-in cancelled" if server.signing_in else "cancelled"
                server.task.cancel()

    def close(self) -> None:
        """For the time of the closing, Ctrl+C is taken here and nothing is raised: not in the waits, and
        not between them either, where an interruption would leave the closing. Only where the handler in
        place is Python's own, and only in the main thread, where Python raises the key."""
        def nothing(number, frame):
            pass

        try:
            try:
                if signal.getsignal(signal.SIGINT) is signal.default_int_handler:
                    signal.signal(signal.SIGINT, nothing)
            except ValueError:  # not the main thread
                pass
            self._close()
        finally:
            try:
                if signal.getsignal(signal.SIGINT) is nothing:  # only this call can have put it there
                    signal.signal(signal.SIGINT, signal.default_int_handler)
            except BaseException:
                # Python handles the signals that wait before it changes a handler, and changes nothing when
                # the handler of one of them raises (a time limit, say): `nothing` would stay in place, and
                # Ctrl+C would have no effect on whatever runs after the closing. Given back at a second try.
                if signal.getsignal(signal.SIGINT) is nothing:
                    signal.signal(signal.SIGINT, signal.default_int_handler)
                raise

    def _close(self) -> None:
        loop = self._loop
        if loop is None:
            return
        for server in self.servers.values():
            if server.stop is not None:
                loop.call_soon_threadsafe(server.stop.set)
        for server in self.servers.values():
            if server.task is not None:
                try:
                    _whatever_is_pressed(server.task.result, 5)
                except BaseException:  # noqa: BLE001 - closing must not raise
                    server.task.cancel()
        # A server whose start was given up (no answer in time, Ctrl+C while it was waited for) is
        # still being ended by its task, which closes its input, waits, then kills it. The loop is
        # not stopped under that task: the server would be left running after the command.
        deadline = time.monotonic() + ENDING_TIMEOUT
        for server in self.servers.values():
            if server.task is not None:
                _whatever_is_pressed(server.ended.wait, deadline - time.monotonic())
        loop.call_soon_threadsafe(loop.stop)
        if self._thread is not None:
            _whatever_is_pressed(self._thread.join, 5)
        self._loop = None
        self.servers.clear()

    async def _serve(self, server: _Server) -> None:
        """The task of one server, from its start to its end."""
        try:
            await self._connect(server)
        finally:
            server.ended.set()  # whatever happened, its task is over: a local server has been ended

    async def _connect(self, server: _Server) -> None:
        from mcp import Client  # imported here: only needed when servers are configured

        cfg = server.config
        server.stop = asyncio.Event()
        log = None
        try:
            if cfg.url:
                from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

                headers = {k: _expand(v) for k, v in cfg.headers.items()}
                url, auth = cfg.resolved_url(), None
                if cfg.auth == "oauth":
                    from . import mcp_oauth

                    auth = mcp_oauth.make_auth(
                        cfg.name, url, self._login_notifier(server),
                        on_done=lambda: setattr(server, "signing_in", False),
                    )
                transport = streamable_http_client(
                    url, http_client=create_mcp_http_client(headers=headers or None, auth=auth)
                )
            else:
                from mcp import StdioServerParameters
                from mcp.client.stdio import get_default_environment, stdio_client

                log = open_log(cfg.name)
                env = {**get_default_environment(), **{k: _expand(v) for k, v in cfg.env.items()}}
                params = StdioServerParameters(
                    command=cfg.command, args=cfg.args, env=env, cwd=cfg.cwd or self.workdir
                )
                transport = stdio_client(params, errlog=log)

            async with Client(transport) as client:
                listed, cursor = [], None
                while True:
                    page = await client.list_tools(cursor=cursor)
                    listed += page.tools
                    cursor = getattr(page, "next_cursor", None)
                    if not cursor:
                        break
                server.tools = [self._describe(cfg.name, tool) for tool in listed]
                server.client = client
                server.ready.set()
                await server.stop.wait()
        except BaseException as e:  # noqa: BLE001 - one broken server must not stop the others
            if not server.ready.is_set() or not isinstance(e, asyncio.CancelledError):
                server.error = server.error or _root_cause(e)
        finally:
            server.client = None
            server.ready.set()
            if log is not None:
                log.close()

    def _login_notifier(self, server: _Server):
        if self.on_login is None:
            return None

        def notify(name: str, address: str) -> None:
            server.signing_in = True
            self.on_login(name, address)

        return notify

    def _describe(self, server: str, tool: Any) -> McpTool:
        base = f"mcp__{_NAME_RE.sub('_', server)}__{_NAME_RE.sub('_', tool.name)}"[:64]
        full, n = base, 2
        while full in self._names:
            suffix = f"_{n}"
            full, n = base[: 64 - len(suffix)] + suffix, n + 1
        self._names.add(full)
        schema = getattr(tool, "input_schema", None)
        if not isinstance(schema, dict) or schema.get("type") != "object":
            schema = {"type": "object", "properties": {}}
        description = (getattr(tool, "description", "") or "").strip()
        description = description[:2000] or f"Tool '{tool.name}' from the MCP server '{server}'."
        return McpTool(server, tool.name, full, description, schema)

    # ── Use ──────────────────────────────────────────────────────────────────

    def tools(self) -> list[McpTool]:
        return [tool for server in self.servers.values() if not server.error for tool in server.tools]

    def status(self) -> list[tuple[str, str, str, list[str]]]:
        """(name, source, error or "", tool names) for each server."""
        return [
            (s.config.name, s.config.source, s.error, [t.name for t in s.tools])
            for s in self.servers.values()
        ]

    def call(self, tool: McpTool, arguments: dict, timeout: float = CALL_TIMEOUT) -> tuple[str, bool]:
        server = self.servers.get(tool.server)
        if server is None or server.client is None or self._loop is None:
            reason = server.error if server and server.error else "it is not connected"
            return f"Error: MCP server '{tool.server}' is unavailable: {reason}", True
        future = asyncio.run_coroutine_threadsafe(
            server.client.call_tool(tool.name, arguments or {}, read_timeout_seconds=timeout), self._loop
        )
        try:
            result = future.result(timeout + 5)
        except KeyboardInterrupt:
            future.cancel()
            raise
        except TimeoutError:
            future.cancel()
            return f"Error: MCP tool '{tool.name}' timed out after {int(timeout)}s.", True
        except Exception as e:  # noqa: BLE001 - report to the model
            return f"Error: MCP tool '{tool.name}' failed: {_root_cause(e)}", True
        return _result_text(result), bool(getattr(result, "is_error", False))


def _result_text(result: Any) -> str:
    parts: list[str] = []
    for item in getattr(result, "content", None) or []:
        text = getattr(item, "text", None)
        if isinstance(text, str):
            parts.append(text)
        else:
            parts.append(f"[{getattr(item, 'type', 'non-text')} content omitted]")
    if not parts:
        structured = getattr(result, "structured_content", None)
        if structured is not None:
            parts.append(json.dumps(structured, ensure_ascii=False, default=str))
    return "\n".join(parts) or "(no output)"
