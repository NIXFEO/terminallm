"""Ctrl+C that nothing else takes ends the command with one line: while it loads, before the first
input line, and wherever no turn or question is there to take it. Whenever it ends the command, the
exit code is 130: also in print mode during the request, where the turn takes the key."""
import _thread
import builtins
import json
import signal
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

import pytest
from botocore.exceptions import ClientError
from rich.console import Console

from terminallm import __main__ as entry
from terminallm import cli, mcp_client, memory, ui
from terminallm.cli import AppState

ROOT = Path(__file__).resolve().parent.parent
LOADING = "\nInterrupted while TerminaLLM was loading: nothing was started.\n"
STARTING = "! Interrupted before the first input line: no session was started."


@pytest.fixture(autouse=True)
def wide(monkeypatch):
    """What is printed does not depend on the width of the terminal the tests are run in."""
    monkeypatch.setattr(ui, "console", Console(width=200))


def shown(capsys) -> list[str]:
    """The lines printed, on either stream, without the empty ones."""
    captured = capsys.readouterr()
    return [line.strip() for line in (captured.out + captured.err).splitlines() if line.strip()]


def ctrl_c(*args, **kwargs):
    raise KeyboardInterrupt


def ended(run, *args, **kwargs):
    """What `run` returns. An interruption that goes through fails the test that asked: left to
    pytest, it would stop the whole run."""
    try:
        return run(*args, **kwargs)
    except KeyboardInterrupt:
        pytest.fail("Ctrl+C was not taken: it would end the command with a Python traceback")


@pytest.fixture
def python_has_the_key():
    """Python's own handler for Ctrl+C, for the time of a test. Where the suite was started with Ctrl+C
    ignored (a background job of a script), Python took no handler for it."""
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, before)


def press_ctrl_c():
    """The key itself, for the main thread: the handler in place is called, as for the signal of a terminal."""
    _thread.interrupt_main()
    for _ in range(200):  # the handler is called between two instructions of the thread: here at the latest
        time.sleep(0.001)
    pytest.fail("Ctrl+C was pressed and no interruption was raised")


# ── While the command loads ──────────────────────────────────────────────────

def test_the_two_commands_start_through_the_entry_that_loads_the_rest():
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]
    assert scripts == {"terminallm": "terminallm.__main__:main", "tllm": "terminallm.__main__:main"}


def test_the_entry_loads_nothing_until_it_is_called():
    """Not the rest of TerminaLLM, and nothing else either: what is loaded before `main` runs is
    loaded where nothing can take Ctrl+C, as the whole of the command was before. The Python that is
    asked starts without `site` (-S): what this environment loads at every start (an editable install,
    a sitecustomize) would hide the same modules loaded by the entry."""
    code = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r}); before = frozenset(sys.modules); "
        "import terminallm.__main__; print(sorted(frozenset(sys.modules) - before))"
    )
    done = subprocess.run(
        [sys.executable, "-S", "-c", code], capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL,
    )
    loaded = done.stdout.strip()
    assert done.returncode == 0 and loaded == "['terminallm', 'terminallm.__main__']", done.stdout + done.stderr


def loading(monkeypatch, meanwhile):
    """The rest of the command loads as it does, and `meanwhile` is what happens while its modules are read."""
    load = builtins.__import__

    def slowly(name, globals=None, locals=None, fromlist=(), level=0):
        if (name, level) == ("cli", 1) and (globals or {}).get("__name__") == "terminallm.__main__":
            meanwhile()
        return load(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", slowly)


@pytest.mark.parametrize("key", [ctrl_c, press_ctrl_c])  # the interruption alone, and the key that raises it
def test_ctrl_c_while_the_command_loads_ends_it_with_one_line(monkeypatch, capsys, python_has_the_key, key):
    hook = sys.unraisablehook
    loading(monkeypatch, key)
    monkeypatch.setattr(cli, "main", lambda argv=None: pytest.fail("the command went on after Ctrl+C"))
    assert ended(entry.main, []) == 130
    captured = capsys.readouterr()
    assert captured.err == LOADING and captured.out == ""
    # What the entry took for the time of the loading is given back.
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler and sys.unraisablehook is hook
    assert sys.stderr is not None  # dropped only where the line could not be written


class NobodyReads:
    """A stderr whose reader is gone."""

    def write(self, text):
        raise BrokenPipeError(32, "Broken pipe")


@pytest.mark.parametrize("stderr", [None, NobodyReads()])  # closed by the shell (2>&-), or a pipe nobody reads any more
def test_ctrl_c_while_the_command_loads_ends_it_with_130_without_a_stderr_too(monkeypatch, stderr):
    loading(monkeypatch, ctrl_c)
    monkeypatch.setattr(sys, "stderr", stderr)
    assert ended(entry.main, []) == 130


def test_ctrl_c_while_the_command_loads_ends_the_process_with_130_when_nobody_reads_its_stderr():
    """What the shell is given, not what `main` returns: the line that could not be written must not be
    tried again as Python ends, which makes the exit code 120."""
    code = (
        f"import builtins, sys; sys.path.insert(0, {str(ROOT)!r}); import terminallm.__main__ as entry\n"
        "load = builtins.__import__\n"
        "def interrupted(name, globals=None, locals=None, fromlist=(), level=0):\n"
        "    if (name, level) == ('cli', 1) and (globals or {}).get('__name__') == 'terminallm.__main__':\n"
        "        raise KeyboardInterrupt  # as when the key is pressed while the modules are read\n"
        "    return load(name, globals, locals, fromlist, level)\n"
        "builtins.__import__ = interrupted\n"
        "sys.stdin.readline()  # until the reader of stderr is gone\n"
        "sys.exit(entry.main([]))\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    try:
        child.stderr.close()  # nobody reads it any more
        child.stdin.write(b"\n")
        child.stdin.close()
        assert child.wait(timeout=120) == 130
    finally:
        child.kill()
        child.wait()


def lost_by_a_module():
    """As where the standard library tries the fast variant of one of its modules: whatever makes the
    loading of it fail is taken for its absence."""
    try:
        press_ctrl_c()
    except KeyboardInterrupt:
        pass


class EndsWithTheKey:
    """An object at whose end the key falls: nothing can be raised there, Python only tells what was."""

    def __del__(self):
        press_ctrl_c()


def lost_at_the_end_of_an_object():
    EndsWithTheKey()


@pytest.mark.parametrize("lost", [lost_by_a_module, lost_at_the_end_of_an_object])
def test_ctrl_c_that_is_lost_while_the_command_loads_ends_it_all_the_same(
    monkeypatch, capsys, python_has_the_key, lost,
):
    """The interruption that the key raises does not come back to the entry, and the loading goes to its
    end: the command would start as if nothing had been pressed. It ends with the same line, and nothing
    else is printed: not what Python says of an interruption it could not raise."""
    told = []
    monkeypatch.setattr(sys, "unraisablehook", lambda unraisable: told.append(unraisable.exc_type))
    hook = sys.unraisablehook
    loading(monkeypatch, lost)
    monkeypatch.setattr(cli, "main", lambda argv=None: pytest.fail("the command went on after Ctrl+C"))
    assert ended(entry.main, []) == 130
    captured = capsys.readouterr()
    assert captured.err == LOADING and captured.out == "" and told == []
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler and sys.unraisablehook is hook


def test_ctrl_c_that_a_module_turns_into_a_failure_of_the_loading_ends_the_command_as_ctrl_c_does(
    monkeypatch, capsys, python_has_the_key,
):
    """A module can report the interruption as what it was loading not being there: the command would
    end with the traceback of an error that never was."""
    def turned_into_a_failure():
        try:
            press_ctrl_c()
        except KeyboardInterrupt:
            raise ImportError("could not import module") from None

    loading(monkeypatch, turned_into_a_failure)
    assert ended(entry.main, []) == 130
    captured = capsys.readouterr()
    assert captured.err == LOADING and captured.out == ""


def test_a_failure_of_the_loading_is_raised_as_it_is_when_no_key_was_pressed(monkeypatch, capsys, python_has_the_key):
    def fails():
        raise ImportError("No module named 'boto3'")

    loading(monkeypatch, fails)
    with pytest.raises(ImportError, match="boto3"):
        entry.main([])
    captured = capsys.readouterr()
    assert captured.err == "" and captured.out == ""
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


@pytest.mark.parametrize("error, after_the_key", [(ValueError, False), (KeyboardInterrupt, False), (ValueError, True)])
def test_what_python_cannot_raise_while_the_command_loads_is_told_as_before(
    monkeypatch, capsys, python_has_the_key, error, after_the_key,
):
    """Only an interruption, and only once a key was noted, is kept from what Python tells: not another
    error, also after the key, and not an interruption before any key."""
    class EndsBadly:
        def __del__(self):
            raise error("at the end of an object")

    def meanwhile():
        if after_the_key:
            lost_by_a_module()
        EndsBadly()

    told = []
    monkeypatch.setattr(sys, "unraisablehook", lambda unraisable: told.append(unraisable.exc_type))
    loading(monkeypatch, meanwhile)
    monkeypatch.setattr(cli, "main", lambda argv=None: 7)
    assert ended(entry.main, []) == (130 if after_the_key else 7)
    assert told == [error] and capsys.readouterr().err == (LOADING if after_the_key else "")


@pytest.mark.parametrize(
    "theirs", [signal.SIG_IGN, signal.SIG_DFL, lambda number, frame: None],
    ids=["ignored", "the default of the system", "of the caller"],
)
def test_the_entry_leaves_a_handler_for_ctrl_c_that_is_not_pythons_own(monkeypatch, theirs):
    """Where the command was started with Ctrl+C ignored (a background job of a script), the key stays
    ignored while the command loads; and a handler that whoever calls `main` has set stays theirs."""
    seen, hook = [], sys.unraisablehook
    loading(monkeypatch, lambda: seen.append((signal.getsignal(signal.SIGINT), sys.unraisablehook)))
    monkeypatch.setattr(cli, "main", lambda argv=None: 7)
    before = signal.signal(signal.SIGINT, theirs)
    try:
        assert entry.main([]) == 7
        assert seen == [(theirs, hook)] and signal.getsignal(signal.SIGINT) == theirs and sys.unraisablehook is hook
    finally:
        signal.signal(signal.SIGINT, before)


def test_the_entry_called_from_another_thread_than_the_main_one_loads_the_command_all_the_same(
    monkeypatch, python_has_the_key,
):
    """Python lets the main thread only set a handler, and raises the key there only."""
    seen, got = [], []
    loading(monkeypatch, lambda: seen.append(signal.getsignal(signal.SIGINT)))
    monkeypatch.setattr(cli, "main", lambda argv=None: 7)
    thread = threading.Thread(target=lambda: got.append(entry.main([])), daemon=True)
    thread.start()
    thread.join(30)
    assert got == [7] and seen == [signal.default_int_handler]
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


@pytest.mark.parametrize("moment", ["as the entry looks at the handler", "once the handler is given back"])
def test_ctrl_c_while_the_entry_gives_back_what_it_took_ends_the_command_and_leaves_nothing_in_place(
    monkeypatch, capsys, python_has_the_key, moment,
):
    """The key can fall in the instant the loading is over, while the entry is giving back the handler and
    the hook it took: it is noted like any other, and neither of the two is left in place."""
    hook, look, put, calls = sys.unraisablehook, signal.getsignal, signal.signal, []
    monkeypatch.setattr(sys, "unraisablehook", hook)  # put back after the test, whatever the entry left

    def looked_at(number):
        calls.append("look")
        if moment == "as the entry looks at the handler" and calls.count("look") == 2:  # once the loading is over
            press_ctrl_c()
        return look(number)

    def put_in_place(number, handler):
        calls.append("put")
        before = put(number, handler)
        if moment == "once the handler is given back" and calls.count("put") == 2:  # the first took it
            press_ctrl_c()
        return before

    with monkeypatch.context() as patch:
        patch.setattr(signal, "getsignal", looked_at)
        patch.setattr(signal, "signal", put_in_place)
        patch.setattr(cli, "main", lambda argv=None: pytest.fail("the command went on after Ctrl+C"))
        assert ended(entry.main, []) == 130
    assert capsys.readouterr().err == LOADING
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler and sys.unraisablehook is hook


@pytest.mark.parametrize("argv", [["-p", "hello"], ["-p", "hello", "--json"], [], ["doctor"]])
def test_ctrl_c_while_the_arguments_are_read_is_told_as_while_the_command_loads(monkeypatch, capsys, argv):
    """The mode is not known yet and nothing was started: the same line, on stderr, and nothing on stdout,
    where a script reads the answer."""
    monkeypatch.setattr(cli, "parse_args", ctrl_c)
    assert ended(cli.main, argv) == 130
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == "\n! " + LOADING[1:]  # on a line of its own there too


@pytest.mark.parametrize("as_json", [False, True])
def test_in_print_mode_ctrl_c_right_after_the_arguments_are_read_is_reported_like_any_failure(
    monkeypatch, capsys, as_json,
):
    """The key falls at the first look at the arguments once they are read, whoever takes that look: the
    mode is known from then on. The reason on stderr; on stdout nothing, or the JSON object when asked for."""
    read, looked = cli.parse_args, []

    def read_then_ctrl_c_at_the_first_look(argv=None):
        args = read(argv)

        class Read(type(args)):
            def __getattribute__(self, name):
                if not looked:
                    looked.append(name)
                    raise KeyboardInterrupt
                return super().__getattribute__(name)

        looked_at = Read()
        object.__getattribute__(looked_at, "__dict__").update(vars(args))
        return looked_at

    monkeypatch.setattr(cli, "parse_args", read_then_ctrl_c_at_the_first_look)
    monkeypatch.setattr(cli, "run_print", lambda *args, **kwargs: pytest.fail("the command went on after Ctrl+C"))
    assert ended(cli.main, ["-p", "hello"] + (["--json"] if as_json else [])) == 130 and looked
    captured = capsys.readouterr()
    assert captured.err == "\n! Interrupted.\n"
    if as_json:
        report = json.loads(captured.out)
        assert report["ok"] is False and report["error"] == "Interrupted." and report["result"] == ""
    else:
        assert captured.out == ""


def test_once_loaded_the_entry_hands_over_to_the_command(monkeypatch):
    given = []
    monkeypatch.setattr(cli, "main", lambda argv=None: given.append(argv) or 7)
    assert entry.main(["--version"]) == 7 and given == [["--version"]]
    # As the two commands call it: no arguments of its own, and the command reads the command line.
    assert entry.main() == 7 and given == [["--version"], None]


def test_the_line_of_an_interruption_starts_on_a_line_of_its_own(capsys):
    """The key may be pressed in the middle of what is being printed."""
    ui.console.print("half a line", end="")
    ui.print_interrupted("Interrupted.")
    assert capsys.readouterr().out == "half a line\n! Interrupted.\n"


# ── Before the first input line ──────────────────────────────────────────────

class Server:
    """Stands in for the servers of the session: knows whether it was ended."""

    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1

    def tools(self):
        return []


def a_session(monkeypatch, make_client, tmp_path) -> Server:
    """What a session needs to start in an empty folder without AWS, and a server that it starts."""
    client, _ = make_client([])
    client.check_credentials = lambda: (True, "test credentials")
    server = Server()

    def start(self):
        self.mcp = server
        return []

    monkeypatch.setattr(cli, "BedrockClient", lambda cfg: client)
    monkeypatch.setattr(AppState, "start_mcp", start)
    monkeypatch.chdir(tmp_path)
    return server


@pytest.mark.parametrize("target, name, started", [
    (cli, "BedrockClient", False),         # while the session is being made
    (ui, "print_banner", False),
    (AppState, "start_mcp", False),        # while the servers are started
    (cli, "report_credentials", True),     # while the AWS credentials are looked for
    (ui, "get_prompt_session", True),      # while the input line is made
])
def test_ctrl_c_before_the_first_input_line_ends_the_command_with_one_line(
    monkeypatch, make_client, tmp_path, capsys, target, name, started,
):
    server = a_session(monkeypatch, make_client, tmp_path)
    monkeypatch.setattr(target, name, ctrl_c)
    order, say, close = [], ui.print_interrupted, server.close
    monkeypatch.setattr(ui, "print_interrupted", lambda msg: order.append("line") or say(msg))
    server.close = lambda: order.append("closed") or close()
    assert ended(cli.main, []) == 130
    assert order == (["line", "closed"] if started else ["line"])  # the line first: ending servers can take seconds
    captured = capsys.readouterr()
    assert captured.out.splitlines()[-2:] == ["", STARTING] and captured.err == ""  # on a line of its own
    lines = [line.strip() for line in captured.out.splitlines() if line.strip()]
    assert lines[-1] == STARTING and sum("Interrupted" in line for line in lines) == 1
    assert not any("Traceback" in line or "Saving session" in line or "Nothing was said" in line for line in lines)
    assert server.closed == (1 if started else 0)  # a server that was started is ended with the command
    assert memory._load(memory._sessions_file()) == [] and memory.list_conversations(str(tmp_path.resolve())) == []


def test_ctrl_c_before_the_first_input_line_leaves_a_conversation_that_was_continued_as_it_was(
    monkeypatch, make_client, tmp_path, capsys,
):
    a_session(monkeypatch, make_client, tmp_path)
    workdir = str(tmp_path.resolve())
    kept = [
        {"role": "user", "content": [{"text": "the parser"}]}, {"role": "assistant", "content": [{"text": "Done."}]},
    ]
    memory.save_conversation(workdir, "aaaaaaaa", kept)
    before = memory._conversation_file(workdir, "aaaaaaaa").read_bytes()
    monkeypatch.setattr(cli, "report_credentials", ctrl_c)
    assert ended(cli.main, ["--continue"]) == 130
    lines = shown(capsys)
    assert "✓ Continuing the last conversation (2 messages)." in lines and lines[-1] == STARTING
    assert memory._conversation_file(workdir, "aaaaaaaa").read_bytes() == before
    assert memory._load(memory._sessions_file()) == []  # no session is recorded


def test_the_servers_are_handed_to_the_end_of_the_command_before_they_start(monkeypatch, make_client, tmp_path):
    """Not after: an interruption that leaves their start still finds them at the end of the command."""
    client, _ = make_client([])
    monkeypatch.setattr(cli, "BedrockClient", lambda cfg: client)
    state = AppState(dict(cli.DEFAULT_CONFIG), {}, tmp_path, cli.Permissions(mode="deny"))
    order = []

    class Manager:
        def __init__(self, *args, **kwargs):
            pass

        def start(self, configs):
            order.append("started")
            raise KeyboardInterrupt

        def close(self):
            order.append("closed")

    config = mcp_client.ServerConfig(name="mine", command="python", source="user")
    monkeypatch.setattr(mcp_client, "load_server_configs", lambda workdir: ([config], []))
    monkeypatch.setattr(mcp_client, "McpManager", Manager)
    monkeypatch.setattr(cli.atexit, "register", lambda function: order.append(function))
    with pytest.raises(KeyboardInterrupt):
        state.start_mcp()
    assert order == [state.close_mcp, "started"]
    order[0]()  # what Python calls when the command ends
    assert order[2:] == ["closed"] and state.mcp is None  # the servers whose start was left are the ones it ends


# ── A server that is slow to start ───────────────────────────────────────────

DEMO = str(ROOT / "tests" / "mcp_demo_server.py")
DEAF = (  # never answers, never reads its input, and writes the time to a file while it runs (a minute at most)
    "import sys, time\n"
    "from pathlib import Path\n"
    "end = time.time() + 60\n"
    "while time.time() < end:\n"
    "    Path(sys.argv[1]).write_text(str(time.time()))\n"
    "    time.sleep(0.02)\n"
)


def a_deaf_server(tmp_path, monkeypatch, name: str = "deaf", in_a_hurry: bool = True) -> tuple:
    """A local server that never answers, and the file that tells whether it still runs."""
    import mcp.client.stdio as stdio

    if in_a_hurry:
        # What the library waits before it kills: 2 seconds.
        monkeypatch.setattr(stdio, "PROCESS_TERMINATION_TIMEOUT", 0.2)
    beat, script = tmp_path / f"beat-{name}.txt", tmp_path / "deaf_server.py"
    script.write_text(DEAF, encoding="utf-8")
    config = mcp_client.ServerConfig(name=name, command=sys.executable, args=[str(script), str(beat)], source="user")
    return config, beat


def still_runs(beat) -> bool:
    def written() -> str:
        try:
            return beat.read_text(encoding="utf-8")
        except OSError:  # not there, or being written at this instant
            return "?"

    before = written()
    time.sleep(0.3)
    return written() != before


def test_ctrl_c_while_a_server_is_waited_for_gives_up_that_server_and_the_start_goes_on(tmp_path, monkeypatch):
    """The third place of the start that takes Ctrl+C itself, with the two questions. The server that
    was given up is ended when the servers are closed, also when that is at once: it is not left running.
    The server that comes after it is still waited for, and started."""
    config, beat = a_deaf_server(tmp_path, monkeypatch)
    after_it = mcp_client.ServerConfig(name="demo", command=sys.executable, args=[DEMO], source="user")
    manager = mcp_client.McpManager(tmp_path)

    def press_when_it_runs():
        deadline = time.monotonic() + 20
        while not beat.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        _thread.interrupt_main()  # Ctrl+C, for the main thread

    pressing = threading.Thread(target=press_when_it_runs, daemon=True)
    # Where the suite was started with Ctrl+C ignored (a background job of a script), Python took no
    # handler for it, and interrupt_main would do nothing: the test takes Python's own for its time.
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    pressing.start()
    try:
        manager.start([config, after_it], timeout=60)
        pressing.join(25)  # a key that the start did not take is pressed here, and is this test's failure
    except KeyboardInterrupt:
        pytest.fail("Ctrl+C was not taken by the wait for the server")
    finally:
        signal.signal(signal.SIGINT, before)
    assert manager.servers["deaf"].error == "cancelled"
    assert manager.servers["demo"].error == "" and len(manager.tools()) == 3  # only that server was given up
    manager.close()
    assert beat.exists() and not still_runs(beat)


def test_a_server_that_gave_no_answer_in_time_is_ended_when_the_servers_are_closed_at_once(tmp_path, monkeypatch):
    """Two of them, given up one after the other, and the waits of the library as they are: the time
    given to the servers that are still being ended covers those waits, and is given to each of them."""
    (one, first), (two, second) = (
        a_deaf_server(tmp_path, monkeypatch, name, in_a_hurry=False) for name in ("one", "two")
    )
    manager = mcp_client.McpManager(tmp_path)
    manager.start([one, two], timeout=1)
    assert [server.error for server in manager.servers.values()] == ["no answer after 1s"] * 2
    manager.close()
    assert not still_runs(first) and not still_runs(second)


def test_closing_servers_does_not_wait_for_those_that_are_over(tmp_path, monkeypatch):
    """The wait is for a task that is still ending its server: a task that is over has said so. Closing
    takes the same time whatever time is given to the servers that are still being ended."""

    def closing_takes(limit: float) -> float:
        monkeypatch.setattr(mcp_client, "ENDING_TIMEOUT", limit)
        manager = mcp_client.McpManager(tmp_path)
        manager.start([mcp_client.ServerConfig(name="demo", command=sys.executable, args=[DEMO], source="user")])
        assert manager.servers["demo"].error == "" and len(manager.tools()) == 3
        began = time.monotonic()
        manager.close()
        return time.monotonic() - began

    with_none, with_a_minute = closing_takes(0), closing_takes(60)
    assert with_a_minute < with_none + 1, (with_none, with_a_minute)


def test_closing_servers_does_not_wait_for_a_task_that_failed_before_it_reached_its_server(tmp_path, monkeypatch):
    """Whatever ended the task of a server, it has said that it is over: here the MCP library cannot be loaded."""
    monkeypatch.setattr(mcp_client, "ENDING_TIMEOUT", 20)
    monkeypatch.setitem(sys.modules, "mcp", None)  # `from mcp import Client` fails
    manager = mcp_client.McpManager(tmp_path)
    manager.start([mcp_client.ServerConfig(name="demo", command=sys.executable, args=[DEMO], source="user")], timeout=1)
    assert manager.servers["demo"].error == "no answer after 1s"
    began = time.monotonic()
    manager.close()
    assert time.monotonic() - began < 10


def test_closing_servers_does_not_wait_for_ever_for_one_that_is_never_over(tmp_path, monkeypatch):
    """The wait has its limit (ENDING_TIMEOUT): a task that never comes to its end does not hold the command."""
    import asyncio

    over = []

    async def never_over(self, server):
        server.ready.set()
        while not over:
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                pass  # as a server that nothing manages to end

    monkeypatch.setattr(mcp_client.McpManager, "_connect", never_over)
    monkeypatch.setattr(mcp_client, "ENDING_TIMEOUT", 0.3)
    manager = mcp_client.McpManager(tmp_path)
    manager.start([mcp_client.ServerConfig(name="stuck", command="none", source="user")])
    loop = manager._loop
    manager.servers["stuck"].task.cancel()  # its start is given up
    closing = threading.Thread(target=manager.close, daemon=True)
    closing.start()
    closing.join(10)  # without the limit the close never returns: the test fails here, it does not hang
    assert not closing.is_alive()
    # Nothing of it is left to the tests that follow: the task ends now, and its loop is closed.
    over.append(True)
    left = asyncio.all_tasks(loop)
    for task in left:
        task.cancel()
    loop.run_until_complete(asyncio.gather(*left, return_exceptions=True))
    loop.close()


# ── Ctrl+C while the servers are being closed ────────────────────────────────

SLOW_TO_STOP = (  # the demo server, which answers; once its input is closed it goes on for 30 s, writing the time
    "import runpy, sys, time\n"
    "from pathlib import Path\n"
    "demo, beat, closed = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])\n"
    "try:\n"
    "    sys.argv = [demo]\n"
    "    runpy.run_path(demo, run_name='__main__')\n"
    "finally:\n"
    "    closed.write_text('closed')\n"
    "    end = time.time() + 30\n"
    "    while time.time() < end:\n"
    "        beat.write_text(str(time.time()))\n"
    "        time.sleep(0.02)\n"
)


def test_ctrl_c_while_a_given_up_server_is_being_ended_does_not_leave_the_closing(tmp_path, monkeypatch):
    """The key does nothing while the servers are being closed: the closing has its own limits and goes
    to its end. Nothing is raised (as the command ends, that would be a traceback), and the server is
    not left running."""
    import mcp.client.stdio as stdio

    config, beat = a_deaf_server(tmp_path, monkeypatch, in_a_hurry=False)
    monkeypatch.setattr(stdio, "PROCESS_TERMINATION_TIMEOUT", 1.0)  # the closing lasts long enough for a key
    manager = mcp_client.McpManager(tmp_path)
    manager.start([config], timeout=1)
    assert manager.servers["deaf"].error == "no answer after 1s"

    def press():
        time.sleep(0.3)
        _thread.interrupt_main()  # Ctrl+C, for the main thread

    pressing = threading.Thread(target=press, daemon=True)
    before = signal.signal(signal.SIGINT, signal.default_int_handler)  # as in the test of the wait for a server
    pressing.start()
    try:
        manager.close()
        pressing.join(5)
        time.sleep(0.2)  # a key that the closing did not take is pressed here, and is this test's failure
    except KeyboardInterrupt:
        pytest.fail("Ctrl+C left the closing of the servers")
    finally:
        signal.signal(signal.SIGINT, before)
    assert beat.exists() and not still_runs(beat)


def test_ctrl_c_that_cuts_the_wait_for_a_given_up_server_short_does_not_leave_it_running(tmp_path, monkeypatch):
    """Where an interruption still cuts a wait of the closing short (the handler in place is not Python's
    own, so that the closing has not taken it, and it raises), the wait for a server that is still being
    ended is gone on with: the loop of the servers is not stopped under what ends it. No timer and no
    signal here, so that it runs the same on every system: that wait is cut short by the key, once."""
    import mcp.client.stdio as stdio

    config, beat = a_deaf_server(tmp_path, monkeypatch, in_a_hurry=False)
    monkeypatch.setattr(stdio, "PROCESS_TERMINATION_TIMEOUT", 1.0)  # it is still being ended when the key falls
    manager = mcp_client.McpManager(tmp_path)
    manager.start([config], timeout=1)
    server = manager.servers["deaf"]
    assert server.error == "no answer after 1s"
    wait, pressed = server.ended.wait, []

    def cut_short_once(timeout=None):
        if not pressed:
            pressed.append(True)
            raise KeyboardInterrupt
        return wait(timeout)

    server.ended.wait = cut_short_once
    try:
        manager.close()
    except KeyboardInterrupt:
        pytest.fail("Ctrl+C left the closing of the servers")
    assert pressed and manager.servers == {} and manager._loop is None
    assert beat.exists() and not still_runs(beat)  # the server was ended, not left running


@pytest.mark.skipif(not hasattr(signal, "pthread_kill"), reason="needs a signal for the main thread: not on Windows")
def test_ctrl_c_while_a_server_is_being_stopped_does_not_stop_what_ends_it(tmp_path, monkeypatch):
    """A key that cut the wait short used to cancel the task that was ending the server: the server was
    left running, and the closing then waited for it to the limit."""
    import mcp.client.stdio as stdio

    monkeypatch.setattr(stdio, "PROCESS_TERMINATION_TIMEOUT", 1.0)  # what the library waits before it kills: 2 seconds
    monkeypatch.setattr(mcp_client, "ENDING_TIMEOUT", 3)
    beat, closed, script = tmp_path / "beat.txt", tmp_path / "closed.txt", tmp_path / "slow_to_stop.py"
    script.write_text(SLOW_TO_STOP, encoding="utf-8")
    config = mcp_client.ServerConfig(
        name="slow", command=sys.executable, args=[str(script), DEMO, str(beat), str(closed)], source="user",
    )
    manager = mcp_client.McpManager(tmp_path)
    manager.start([config])
    assert manager.servers["slow"].error == "" and len(manager.tools()) == 3
    main = threading.main_thread().ident

    def press_when_its_input_is_closed():
        deadline = time.monotonic() + 20
        while not closed.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        time.sleep(0.2)
        signal.pthread_kill(main, signal.SIGINT)  # Ctrl+C, as a terminal sends it

    pressing = threading.Thread(target=press_when_its_input_is_closed, daemon=True)
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    pressing.start()
    began = time.monotonic()
    try:
        manager.close()
        took = time.monotonic() - began
        pressing.join(25)
        time.sleep(0.2)  # a key that the closing did not take is pressed here, and is this test's failure
    except KeyboardInterrupt:
        pytest.fail("Ctrl+C left the closing of the servers")
    finally:
        signal.signal(signal.SIGINT, before)
    assert closed.exists() and not still_runs(beat)  # the server was ended, not left running
    assert took < 2.5  # and the closing took what it takes without a key: one second here, not the limit


@pytest.mark.parametrize("wait_of", ["the task of the server", "the end of the server", "the thread of the servers"])
def test_ctrl_c_in_any_wait_of_the_closing_neither_leaves_it_nor_stops_what_ends_the_server(
    tmp_path, monkeypatch, wait_of,
):
    """No thread that presses and no signal here, so that it runs the same on every system: each wait of
    the closing in turn is cut short by the key, once, when the input of the server has been closed; for
    the wait of the task, that is while the library is ending the server. The server answers and goes on
    after its input is closed: the library ends it one second later, unless the key stopped that."""
    import mcp.client.stdio as stdio

    monkeypatch.setattr(stdio, "PROCESS_TERMINATION_TIMEOUT", 1.0)  # what the library waits before it kills: 2 seconds
    monkeypatch.setattr(mcp_client, "ENDING_TIMEOUT", 3)
    beat, closed, script = tmp_path / "beat.txt", tmp_path / "closed.txt", tmp_path / "slow_to_stop.py"
    script.write_text(SLOW_TO_STOP, encoding="utf-8")
    config = mcp_client.ServerConfig(
        name="slow", command=sys.executable, args=[str(script), DEMO, str(beat), str(closed)], source="user",
    )
    manager = mcp_client.McpManager(tmp_path)
    manager.start([config])
    server = manager.servers["slow"]
    assert server.error == "" and len(manager.tools()) == 3
    holder, name = {
        "the task of the server": (server.task, "result"), "the end of the server": (server.ended, "wait"),
        "the thread of the servers": (manager._thread, "join"),
    }[wait_of]
    wait, pressed = getattr(holder, name), []

    def cut_short_once(timeout=None):
        if not pressed:
            pressed.append(True)
            deadline = time.monotonic() + 20
            while not closed.exists() and time.monotonic() < deadline:
                time.sleep(0.02)  # the key falls while the server is being ended, not before
            raise KeyboardInterrupt
        return wait(timeout)

    setattr(holder, name, cut_short_once)
    began = time.monotonic()
    try:
        manager.close()
    except KeyboardInterrupt:
        pytest.fail("Ctrl+C left the closing of the servers")
    took = time.monotonic() - began
    assert pressed and manager.servers == {} and manager._loop is None
    assert closed.exists() and not still_runs(beat)  # the server was ended, not left running
    assert took < 2.5  # in the time it takes without a key: one second here, not the limit


@pytest.mark.parametrize("moment", ["set", "stop"])  # as a server is asked to stop, and as the loop of the servers is
def test_ctrl_c_between_the_waits_of_the_closing_does_not_leave_it_either(tmp_path, python_has_the_key, moment):
    """The key itself (a signal for this process), outside the three waits: nothing is raised there
    either, the closing goes to its end and forgets its servers."""
    manager = mcp_client.McpManager(tmp_path)
    manager.start([mcp_client.ServerConfig(name="demo", command=sys.executable, args=[DEMO], source="user")])
    assert manager.servers["demo"].error == "" and len(manager.tools()) == 3
    hand_over, pressed = manager._loop.call_soon_threadsafe, []

    def with_the_key(callback, *args):
        if getattr(callback, "__name__", "") == moment and threading.current_thread() is threading.main_thread():
            pressed.append(moment)
            signal.raise_signal(signal.SIGINT)
        return hand_over(callback, *args)

    manager._loop.call_soon_threadsafe = with_the_key
    try:
        manager.close()
        time.sleep(0.05)  # a key that the closing did not take is raised here at the latest
    except KeyboardInterrupt:
        pytest.fail("Ctrl+C left the closing of the servers")
    assert pressed == [moment] and manager.servers == {} and manager._loop is None
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler  # given back


@pytest.mark.parametrize(
    "theirs", [signal.SIG_IGN, signal.SIG_DFL, lambda number, frame: None],
    ids=["ignored", "the default of the system", "of the caller"],
)
def test_closing_the_servers_leaves_a_handler_for_ctrl_c_that_is_not_pythons_own(monkeypatch, tmp_path, theirs):
    """Where Ctrl+C is ignored (a background job of a script), has the default of the system, or has
    the handler of whoever uses the manager, the closing does not take it: it is the same while the
    servers are closed and afterwards."""
    seen = []
    monkeypatch.setattr(mcp_client.McpManager, "_close", lambda self: seen.append(signal.getsignal(signal.SIGINT)))
    before = signal.signal(signal.SIGINT, theirs)
    try:
        mcp_client.McpManager(tmp_path).close()
        assert seen == [theirs] and signal.getsignal(signal.SIGINT) == theirs
    finally:
        signal.signal(signal.SIGINT, before)


def test_closing_the_servers_takes_ctrl_c_for_its_time_only_and_only_in_the_main_thread(
    monkeypatch, tmp_path, python_has_the_key,
):
    """Python's own handler is given back once the servers are closed, also when the closing fails.
    Outside the main thread, where Python lets no handler be set and raises no key, the closing goes
    on without taking it."""
    seen = []
    monkeypatch.setattr(mcp_client.McpManager, "_close", lambda self: seen.append(signal.getsignal(signal.SIGINT)))
    manager = mcp_client.McpManager(tmp_path)
    manager.close()
    assert len(seen) == 1 and seen[0] is not signal.default_int_handler  # the key does nothing meanwhile
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler  # and is Python's again afterwards
    closing = threading.Thread(target=manager.close, daemon=True)
    closing.start()
    closing.join(30)
    assert seen[1:] == [signal.default_int_handler] and signal.getsignal(signal.SIGINT) is signal.default_int_handler

    def fails(self):
        raise RuntimeError("the closing fails")

    monkeypatch.setattr(mcp_client.McpManager, "_close", fails)
    with pytest.raises(RuntimeError):
        manager.close()
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler  # given back when the closing fails too


@pytest.mark.parametrize("moment", ["once the handler is taken", "as the handler is given back"])
def test_closing_the_servers_gives_ctrl_c_back_whatever_is_raised_as_it_takes_it_or_gives_it_back(
    monkeypatch, tmp_path, python_has_the_key, moment,
):
    """Python handles the signals that wait when a handler is changed, before it changes it and once it
    has: what the handler of another signal raises there (a time limit, say) is raised out of the
    closing, and the handler that does nothing is not left in place, where Ctrl+C would be dead."""
    put, raised = signal.signal, []

    def put_in_place(number, handler):
        giving_back = handler is signal.default_int_handler
        if giving_back and moment == "as the handler is given back" and not raised:
            raised.append(moment)
            raise RuntimeError("raised by the handler of another signal")  # and nothing is changed
        before = put(number, handler)
        if not giving_back and moment == "once the handler is taken" and not raised:
            raised.append(moment)
            raise RuntimeError("raised by the handler of another signal")
        return before

    monkeypatch.setattr(mcp_client.McpManager, "_close", lambda self: None)
    with monkeypatch.context() as patch:
        patch.setattr(signal, "signal", put_in_place)
        with pytest.raises(RuntimeError):
            mcp_client.McpManager(tmp_path).close()
    assert raised == [moment] and signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_ctrl_c_does_not_make_a_wait_of_the_closing_last_longer_than_its_limit():
    """A key every twentieth of a second, for as long as the wait lasts: each key leaves the wait what
    is left of its time, not the whole of it again, and the wait ends when its time is over, with what
    it gives then."""
    asked = []

    def wait(timeout):
        asked.append(timeout)
        if timeout <= 0 or len(asked) > 60:
            return False  # the time is over (or the keys have kept the wait alive six times its limit)
        time.sleep(min(timeout, 0.05))
        raise KeyboardInterrupt

    assert ended(mcp_client._whatever_is_pressed, wait, 0.5) is False
    assert 2 <= len(asked) <= 60 and asked[-1] == 0 and asked == sorted(asked, reverse=True), asked


# ── Wherever nothing else takes it ───────────────────────────────────────────

def test_ctrl_c_during_the_checks_of_doctor_ends_the_command_with_one_line(monkeypatch, capsys):
    monkeypatch.setattr(cli, "run_doctor", ctrl_c)
    assert ended(cli.main, ["doctor"]) == 130
    captured = capsys.readouterr()
    assert captured.out == "\n! Interrupted.\n" and captured.err == ""  # where a command prints: stderr is print mode's


@pytest.mark.parametrize("as_json", [False, True])
def test_in_print_mode_ctrl_c_before_the_request_is_reported_like_any_failure(monkeypatch, capsys, as_json):
    """The reason on stderr; on stdout nothing, or the JSON object when it was asked for."""
    monkeypatch.setattr(cli, "run_print", ctrl_c)
    assert ended(cli.main, ["-p", "hello"] + (["--json"] if as_json else [])) == 130
    captured = capsys.readouterr()
    assert captured.err == "\n! Interrupted.\n"  # on a line of its own there too
    if as_json:
        report = json.loads(captured.out)
        assert report["ok"] is False and report["error"] == "Interrupted." and report["result"] == ""
    else:
        assert captured.out == ""


@pytest.mark.parametrize("as_json", [False, True])
def test_in_print_mode_ctrl_c_during_the_request_ends_the_command_with_the_same_code(
    make_client, tmp_path, monkeypatch, capsys, as_json,
):
    """130, the code of an interruption anywhere else in the command, where it was the code of a failure up
    to 0.19.3. The rest is as it was: the reason on stderr, and the JSON object when it was asked for."""
    monkeypatch.chdir(tmp_path)
    client, _ = make_client([KeyboardInterrupt()])
    settings = dict(cli.DEFAULT_CONFIG, model_id="test.model", memory_enabled=False)
    assert ended(cli.run_print, "hello", settings, {}, False, False, as_json=as_json, client=client) == 130
    captured = capsys.readouterr()
    assert [line.strip() for line in captured.err.splitlines() if line.strip()] == ["! Interrupted."]
    if as_json:
        report = json.loads(captured.out)
        assert report["ok"] is False and report["error"] == "Interrupted." and report["result"] == ""
    else:
        assert captured.out == ""


@pytest.mark.parametrize("argv, ok", [
    (["-p", "hello", "--json"], True), (["-p", " ", "--json"], False), (["-p", "hello", "--json", "--resume"], False),
])
def test_with_json_ctrl_c_right_after_the_object_is_written_does_not_add_a_second_one(
    make_client, tmp_path, monkeypatch, capsys, argv, ok,
):
    """One JSON object on stdout, whatever happened: the one that was written, not a second one for the key."""
    monkeypatch.chdir(tmp_path)
    client, _ = make_client([([{"text": "The answer."}], "end_turn")])
    monkeypatch.setattr(cli, "BedrockClient", lambda cfg: client)
    write, pressed = print, []

    def then_ctrl_c(*args, **kwargs):
        write(*args, **kwargs)
        if kwargs.get("file") is None and not pressed:  # the object, on stdout
            pressed.append(True)
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "print", then_ctrl_c, raising=False)
    assert ended(cli.main, argv) == 130 and pressed
    report = json.loads(capsys.readouterr().out)  # one object: a second one would not parse
    assert report["ok"] is ok and report["result"] == ("The answer." if ok else "")
    # That an object was written is said of one run: the next run of the same process writes its own.
    monkeypatch.setattr(cli, "print", write, raising=False)
    monkeypatch.setattr(cli, "run_print", ctrl_c)
    assert ended(cli.main, ["-p", "hello", "--json"]) == 130
    assert json.loads(capsys.readouterr().out)["error"] == "Interrupted."


def test_only_a_message_that_ctrl_c_ended_counts_as_interrupted(make_client, tmp_path, monkeypatch):
    """Not the message that follows it, and not one that failed: the print mode ends those with 0 and with 1."""
    monkeypatch.chdir(tmp_path)
    denied = ClientError({"Error": {"Code": "ResourceNotFoundException", "Message": "nope"}}, "Converse")
    client, _ = make_client([KeyboardInterrupt(), ([{"text": "Hello."}], "end_turn"), denied])
    state = AppState(dict(cli.DEFAULT_CONFIG, memory_enabled=False), {}, tmp_path, cli.Permissions(mode="deny"))
    state.client = state.agent.client = client
    assert ended(cli.send, "first", state, cli.PrintEvents()) is None and state.interrupted
    assert cli.send("second", state, cli.PrintEvents()) is not None and not state.interrupted
    assert cli.send("third", state, cli.PrintEvents()) is None and not state.interrupted
    settings = dict(cli.DEFAULT_CONFIG, model_id="test.model", memory_enabled=False)
    for script, code in (([([{"text": "Hello."}], "end_turn")], 0), ([denied], 1)):
        client, _ = make_client(script)
        assert cli.run_print("hello", settings, {}, False, False, client=client) == code


def test_ctrl_c_that_nothing_takes_during_a_session_ends_it_after_the_session_is_saved(
    monkeypatch, make_client, tmp_path, capsys,
):
    """Where a slash command has nothing that takes Ctrl+C (here /usage; /compact, /paste, the list of /resume
    and a turn that a command starts take it themselves), the session ends, saved as at /exit, without a traceback."""
    a_session(monkeypatch, make_client, tmp_path)
    client, runtime = make_client([([{"text": "Hello."}], "end_turn"), ([{"text": "a summary"}], "end_turn")])
    client.check_credentials = lambda: (True, "test credentials")
    monkeypatch.setattr(cli, "BedrockClient", lambda cfg: client)

    class Typed:
        lines = ["hello", "/usage"]

        def prompt(self, *args, **kwargs):
            return self.lines.pop(0)

    monkeypatch.setattr(ui, "get_prompt_session", lambda completer, **how: Typed())
    monkeypatch.setattr(cli, "handle_command", ctrl_c)
    assert ended(cli.main, []) == 130
    lines = shown(capsys)
    assert lines[-1] == "! Interrupted." and any(line.startswith("✓ Session saved.") for line in lines)
    assert not any("Traceback" in line for line in lines)
    recorded = memory._load(memory._sessions_file())
    assert len(recorded) == 1 and recorded[0]["summary"] == "a summary" and len(runtime.requests) == 2
