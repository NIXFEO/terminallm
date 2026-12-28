"""What cannot be read, written or shown is said in plain words. It is never written over, and it
never ends a session: a damaged or closed file, a full disk, a wrong setting, a byte that is no text."""
import contextlib
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console
from rich.prompt import Prompt

from terminallm import cli, config, doctor, hooks, mcp_oauth, memory, tools, ui
from terminallm.bedrock import BedrockClient, plain_text
from terminallm.config import (
    DEFAULT_CONFIG,
    DamagedFile,
    config_dir,
    config_file,
    damage_report,
    load_config,
    read_json,
)
from terminallm.mcp_client import load_server_configs
from terminallm.tools import ApprovalRequest, Permissions, PermissionStore, ToolBox

from .conftest import tool_use

ANSWER = ([{"text": "Done."}], "end_turn")
SUMMARY = ([{"text": "a summary"}], "end_turn")
A_FILE = ([tool_use("write_file", {"path": "n.txt", "content": "new"})], "tool_use")

needs_modes = pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason="needs an account that the modes of a file stop",
)
needs_links = pytest.mark.skipif(os.name != "posix", reason="a link needs a right of its own on Windows")
needs_limits = pytest.mark.skipif(os.name != "posix", reason="Windows sets no limit on the size of a file")

# The files a save puts back whole: each with the kind of thing it holds.
KEPT = {"config.json": dict, "permissions.json": dict, "memory/sessions.json": list, "memory/long_term.json": list}
FOLDER = "a folder in its place"  # it is there, and cannot be read: on every system, for every account
TOO_DEEP = pytest.param(b"[" * 200_000, id="nested too deep")
DAMAGES = {
    "one comma too many": {dict: b'{"model_id": "mine",}', list: b'[{"id": "aaaaaaaa"},]'},
    "cut short": {dict: b'{"model_id": "mi', list: b'[{"id": "aaaaaaaa", "work'},
    "not text": {dict: b'{"profile": "caf\xe9"}', list: b'["caf\xe9"]'},
    "nested too deep": {dict: b"[" * 200_000, list: b"[" * 200_000},
    "another kind of thing": {dict: b"[]", list: b'{"a": 1}'},
    FOLDER: {dict: None, list: None},
}


class Typed:
    """What happens at the input line: a text is a line the user types, a function is something
    that takes place before the next one."""

    def __init__(self, steps):
        self.steps = list(steps)

    def prompt(self, *args, **kwargs):
        while self.steps:
            step = self.steps.pop(0)
            if isinstance(step, str):
                return step
            step()
        raise EOFError


@pytest.fixture(autouse=True)
def wide(monkeypatch):
    """No line is folded, whatever the width of the terminal the tests are run in. The command
    sets a console of its own in print mode: the one of before is put back."""
    monkeypatch.setenv("COLUMNS", "9999")
    monkeypatch.setattr(ui, "console", Console(width=9999))


@pytest.fixture
def run(make_client, tmp_path, monkeypatch, capsys):
    """The whole command, in a folder of its own, with what is typed. Returns its exit status, what
    it said, the settings each client was made with, and the requests that were sent."""
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)

    def _run(script, *steps, arguments=(), answer="yes"):
        client, runtime = make_client(script)
        client.check_credentials = lambda: (True, "test credentials")
        settings = []
        ui.set_console(Console(width=9999))
        with monkeypatch.context() as patch:
            patch.setattr(cli, "BedrockClient", lambda cfg: (settings.append(dict(cfg)), client)[1])
            patch.setattr(ui, "get_prompt_session", lambda completer, **how: Typed(steps))
            patch.setattr(ui, "ask_permission", lambda request: answer)
            status = cli.main(list(arguments))
        said = capsys.readouterr()
        return SimpleNamespace(
            status=status, out=said.out, err=said.err, settings=settings, asked=runtime.requests,
            wrong=[line for line in (said.out + said.err).splitlines() if line.startswith(("! ", "✗ "))],
        )

    return _run


def kept(name: str) -> Path:
    return config_dir() / name


def names(line: str, name: str) -> bool:
    """Whether a message names the file. The system's own writes a path as Python does: on Windows, with
    each backslash twice."""
    path = str(kept(name))
    return path in line or repr(path)[1:-1] in line


def damage(name: str, how: str):
    """Returns what looks at the file: called at any time, it gives the same as now as long as nothing touched it."""
    path, content = kept(name), DAMAGES[how][KEPT[name]]
    path.parent.mkdir(parents=True, exist_ok=True)
    if content is None:
        path.mkdir()
        (path / "mine").write_text("mine", encoding="utf-8")
        return lambda: [found.name for found in path.iterdir()]
    path.write_bytes(content)
    return path.read_bytes


def closed_from_now_on(patch, *closed: str) -> None:
    """These files can no longer be read, and a save could still replace them: for that, the rights on
    the folder are enough."""
    paths, read_text = [kept(name) for name in closed], Path.read_text

    def _read_text(self, *args, **kwargs):
        if self in paths:
            raise PermissionError(13, "Permission denied", str(self))
        return read_text(self, *args, **kwargs)

    patch.setattr(Path, "read_text", _read_text)


def of_another_project() -> list:
    """A session of another folder on record, with its summary. Returns what the two files hold."""
    session = memory.new_session("/another/folder")
    memory.close_session(session, [{"role": "user", "content": [{"text": "elsewhere"}]}], "its summary")
    memory.add_long_term_entry("its summary", "/another/folder")
    return on_record()


def on_record() -> list:
    return [read_json(kept(name), list) for name in ("memory/sessions.json", "memory/long_term.json")]


def in_place_of_the_memory_folder() -> None:
    """The memory folder is set aside, and a file has its name: nothing can be read or written there."""
    memory.memory_dir().rename(config_dir() / "set aside")
    memory.memory_dir().write_text("mine", encoding="utf-8")


def the_memory_folder_again() -> None:
    memory.memory_dir().unlink()
    (config_dir() / "set aside").rename(memory.memory_dir())


# ── Reading a file that a save puts back whole ───────────────────────────────

@pytest.mark.parametrize("content, held", [
    (None, []), (b"", []), (b" \r\n\t", []), (b"\0" * 64, []), (b"[1]", [1]),
    (b"\xef\xbb\xbf[1]\r\n", [1]), (b"\xef\xbb\xbf", []),  # the mark that some editors begin a text with
])
def test_no_file_and_a_file_with_nothing_in_it_are_empty(tmp_path, content, held):
    path = tmp_path / "list.json"
    if content is not None:
        path.write_bytes(content)
    assert read_json(path, list) == held


@pytest.mark.parametrize("content", [b"{not json", b"[1,]", b'["caf\xe9"]', TOO_DEEP, b'{"a": 1}', b"5", b"null"])
def test_whatever_else_it_holds_is_damage_and_the_file_is_named(tmp_path, content):
    path = tmp_path / "list.json"
    path.write_bytes(content)
    with pytest.raises(DamagedFile, match=re.escape(str(path))):
        read_json(path, list)


def test_the_four_files_are_all_there_are():
    """A file added to `_saved_whole` is held to the same rules by the tests below."""
    assert {path.relative_to(config_dir()).as_posix(): kind for path, kind in config._saved_whole().items()} == KEPT


# ── A session with one of them damaged ───────────────────────────────────────

SAID = {  # what each file makes a session say, once, besides the line at the start
    "config.json": ["! Not saved, so it holds for this session only: "],
    "permissions.json": ["! This rule could not be saved, so it holds for this session only: "],
    "memory/sessions.json": [
        "✗ The sessions on record cannot be read: ", "! This session could not be added to this project's memory: ",
    ],
    "memory/long_term.json": [
        "✗ The long-term memory could not be cleared: ",
        "! The summary of this session could not be added to this project's memory: ",
    ],
}


@pytest.mark.parametrize("how", DAMAGES)
@pytest.mark.parametrize("name", KEPT)
def test_a_damaged_file_is_said_and_left_as_it_is_and_the_session_does_its_work(run, name, how):
    as_it_is = damage(name, how)
    before = as_it_is()
    done = run(
        [A_FILE, ANSWER, SUMMARY], "/model other.model", "write it", "/history", "/memory clear", answer="project",
    )
    assert done.status == 0 and as_it_is() == before
    assert Path("n.txt").read_text(encoding="utf-8") == "new"  # what was approved was done
    # Said at the start, then where something was to be saved in it or read from it, and nowhere else.
    start, *later = done.wrong
    assert names(start, name)
    assert start.endswith("What it holds is not used, and nothing is saved in it until you fix or remove it.")
    if how in ("one comma too many", "cut short"):
        assert re.search(r" is not valid JSON: .+ line 1 column \d+ ", start)
    if how == "not text":
        assert "codec can't decode" in start
    if how == "another kind of thing":
        assert f" does not hold {'an object' if KEPT[name] is dict else 'a list'}, as it should. " in start
    assert [line[:len(said)] for line, said in zip(later, SAID[name], strict=True)] == SAID[name]
    assert all(names(line, name) for line in later)
    # The three others hold what the session saved in them.
    in_effect = {
        "config.json": lambda held: held["model_id"] == "other.model",
        "permissions.json": lambda held: held == {str(Path.cwd()): ["write"]},
        "memory/sessions.json": lambda held: [s["summary"] for s in held] == ["a summary"],
        "memory/long_term.json": lambda held: [e["summary"] for e in held] == ["a summary"],
    }
    for other in KEPT:
        assert other == name or in_effect[other](read_json(kept(other), KEPT[other])), other
    assert done.settings[-1]["model_id"] == "other.model"
    assert ("The conversation is saved." if name == "memory/sessions.json" else "Session saved.") in done.out
    assert not [left for left in config_dir().rglob("*.tmp")]


def test_nothing_is_said_where_nothing_is_wrong(run):
    assert damage_report() == []  # no settings folder yet
    of_another_project()
    config.save_config(dict(DEFAULT_CONFIG))
    done = run([ANSWER, SUMMARY], "hello")
    assert done.status == 0 and done.wrong == [] and "Session saved." in done.out


def test_each_thing_that_is_wrong_has_a_line_of_its_own(run):
    config_dir().mkdir()
    config_file().write_text('{"max_turns": "many", "model_id": 5}', encoding="utf-8")
    damage("memory/sessions.json", "cut short")
    damage("memory/long_term.json", "not text")
    start = run([]).wrong
    assert [line.split(" ")[1] for line in start[:2]] == ['"max_turns"', '"model_id"']
    assert len(start) == 4 and names(start[2], "memory/sessions.json") and names(start[3], "memory/long_term.json")


def test_print_mode_says_it_on_stderr_and_stdout_holds_the_json_object_alone(run):
    look = [damage(name, "one comma too many") for name in KEPT]
    before = [as_it_is() for as_it_is in look]
    done = run([ANSWER], arguments=["-p", "hello", "--json"])
    assert done.status == 0 and json.loads(done.out)["result"] == "Done."
    assert [names(line, name) for name, line in zip(KEPT, done.wrong, strict=True)] == [True] * 4
    assert [as_it_is() for as_it_is in look] == before


def test_a_session_with_memory_disabled_has_nothing_to_say_of_the_files_of_the_memory(run):
    config.save_config(dict(DEFAULT_CONFIG, memory_enabled=False))
    for name in ("memory/sessions.json", "memory/long_term.json"):
        damage(name, "cut short")
    for arguments in ([], ["-p", "hello"]):
        done = run([ANSWER], "hello", arguments=arguments)
        assert done.status == 0 and done.wrong == []


@pytest.mark.parametrize("how", ["not text", FOLDER])
def test_doctor_names_each_of_them(tmp_path, how):
    for name in KEPT:
        damage(name, how)
    check = doctor._settings()
    assert check.status == doctor.WARN and check.detail == f"{config_file()} cannot be read, defaults in use"
    assert [names(line, name) for name, line in zip(KEPT, check.advice.splitlines(), strict=True)] == [True] * 4
    with_memory_off = next(doctor.run(dict(DEFAULT_CONFIG, memory_enabled=False), tmp_path, None))
    assert len(with_memory_off.advice.splitlines()) == 2


# ── A session that cannot be recorded when it ends ───────────────────────────

def test_a_file_that_can_no_longer_be_read_keeps_the_sessions_of_the_other_projects(run, monkeypatch):
    """Unreadable when the session ends: taken for empty, it would be written back with this session alone."""
    before = of_another_project()
    with monkeypatch.context() as patch:
        def unreadable():
            closed_from_now_on(patch, "memory/sessions.json", "memory/long_term.json")

        done = run([ANSWER, SUMMARY], unreadable, "hello")
    assert done.status == 0 and on_record() == before
    assert [line.split(" could")[0] for line in done.wrong] == ["! The summary of this session", "! This session"]
    assert "Session saved" not in done.out and "The conversation is saved. Continue it later with" in done.out


def test_when_neither_the_session_nor_the_conversation_can_be_saved_nothing_says_that_it_is(run):
    before = of_another_project()
    done = run([ANSWER, SUMMARY], in_place_of_the_memory_folder, "hello")
    the_memory_folder_again()
    assert done.status == 0 and on_record() == before
    assert "is saved" not in done.out and "Session saved" not in done.out and "Continue it" not in done.out
    assert len([line for line in done.wrong if "could not be added to this project's memory" in line]) == 2


def test_a_session_on_record_since_an_earlier_turn_is_not_said_to_be_missing(run):
    """Its end is what could not be added: the next session lists it as it was."""
    done = run([ANSWER, SUMMARY], "hello", in_place_of_the_memory_folder)
    the_memory_folder_again()
    (session,) = read_json(kept("memory/sessions.json"), list)
    assert done.status == 0 and len(session["messages"]) == 2
    assert session["summary"] is None and session["ended_at"] is None
    assert [line.split(" could")[0] for line in done.wrong] == [
        "! The summary of this session", "! The end of this session",
    ]
    # The same when there is no summary to add.
    done = run([ANSWER, RuntimeError("the model is busy")], "hello", in_place_of_the_memory_folder)
    the_memory_folder_again()
    assert done.status == 0 and done.wrong[0].startswith("! The end of this session could not be added")


def test_a_session_whose_conversation_cannot_be_saved_is_on_record_and_nothing_offers_to_continue_it(run):
    memory.memory_dir().mkdir(parents=True)
    (memory.memory_dir() / "resume").write_text("mine", encoding="utf-8")
    done = run([ANSWER, SUMMARY], "hello")
    assert done.status == 0 and [len(held) for held in on_record()] == [1, 1]
    assert "✓ Session saved.\n" in done.out and "Continue it" not in done.out


def test_a_session_on_record_without_its_summary_is_saved_all_the_same(run):
    damage("memory/long_term.json", FOLDER)
    done = run([ANSWER, SUMMARY], "hello")
    (session,) = read_json(kept("memory/sessions.json"), list)
    assert session["summary"] == "a summary" and "Session saved. Continue it later with" in done.out


@pytest.mark.parametrize("recorded, said", [
    (True, "! Session saved without a summary: "), (False, "! No summary was written: "),
])
def test_why_there_is_no_summary_is_not_said_as_if_the_session_were_saved(run, recorded, said):
    if not recorded:
        damage("memory/sessions.json", FOLDER)
    done = run([ANSWER, RuntimeError("the model is busy")], "hello")
    assert done.status == 0 and done.wrong[-1].startswith(said) and "the model is busy" in done.wrong[-1]
    done = run([ANSWER, KeyboardInterrupt()], "hello")  # Ctrl+C while the summary is written
    assert done.status == 0 and done.wrong[-1] == "! Summary skipped."


@pytest.mark.parametrize("text", ["", " \n", "<thinking>what was it about?</thinking>"])
def test_a_summary_with_nothing_in_it_is_said_to_be_missing(run, text):
    done = run([ANSWER, ([{"text": text}], "end_turn")], "hello")
    assert done.status == 0 and done.wrong == ["! Session saved without a summary: the model returned no text"]
    (session,) = read_json(kept("memory/sessions.json"), list)
    assert session["summary"] is None and session["ended_at"] and not kept("memory/long_term.json").exists()


def test_what_clear_could_not_take_off_the_record_is_said_at_the_end(run, monkeypatch):
    with monkeypatch.context() as patch:
        done = run([ANSWER], "not to be kept", lambda: closed_from_now_on(patch, "memory/sessions.json"), "/clear")
    assert done.status == 0 and len(read_json(kept("memory/sessions.json"), list)) == 1
    assert done.wrong[-1].startswith("! What was said before /clear is still on record, and could not be removed: ")


def test_clear_has_nothing_to_say_of_a_session_that_never_was_on_record(run):
    damage("memory/sessions.json", "cut short")
    done = run([ANSWER], "hello", "/clear")
    assert done.status == 0 and len(done.wrong) == 1  # the line at the start


def test_what_clear_took_off_the_record_is_not_looked_for_again(run, monkeypatch):
    with monkeypatch.context() as patch:
        done = run([ANSWER], "not to be kept", "/clear", lambda: closed_from_now_on(patch, "memory/sessions.json"))
    assert done.status == 0 and done.wrong == [] and read_json(kept("memory/sessions.json"), list) == []


def test_a_record_written_just_before_ctrl_c_goes_with_clear(make_client, tmp_path, monkeypatch, capsys):
    state = cli.AppState(dict(DEFAULT_CONFIG), {}, tmp_path, Permissions(mode="deny"))
    state.client = state.agent.client = make_client([ANSWER])[0]
    state.recording, keep = True, memory.keep_session

    def then_interrupted(session, messages):
        keep(session, messages)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(memory, "keep_session", then_interrupted)
        with pytest.raises(KeyboardInterrupt):
            cli.send("not to be kept", state, cli.PrintEvents())
    assert len(read_json(kept("memory/sessions.json"), list)) == 1
    cli.handle_command("/clear", state, cli.PrintEvents())
    assert read_json(kept("memory/sessions.json"), list) == []


# ── What the commands say of them ────────────────────────────────────────────

def test_memory_clear_all_replaces_a_damaged_file(run):
    """All of it goes: what the file holds does not matter."""
    damage("memory/long_term.json", "cut short")
    done = run([], "/memory clear all")
    assert "✓ Long-term memory cleared (0 entries, all projects)." in done.out
    assert read_json(kept("memory/long_term.json"), list) == []


def test_memory_clear_writes_nothing_when_there_is_nothing_of_this_project(run):
    of_another_project()
    written = kept("memory/long_term.json").stat().st_mtime_ns, kept("memory/long_term.json").stat().st_ino
    done = run([], "/memory clear")
    assert "✓ Long-term memory cleared (0 entries, this project)." in done.out
    assert (kept("memory/long_term.json").stat().st_mtime_ns, kept("memory/long_term.json").stat().st_ino) == written


def test_records_that_hold_something_else_than_they_should_are_shown_as_far_as_they_can_be(run):
    here = {"workdir": str(Path.cwd())}
    strange = [
        1, None, "text", [2], {}, {"workdir": 5}, here, {**here, "messages": 5}, {**here, "messages": [3, None]},
        {**here, "messages": [{"role": "user", "content": ["x"]}], "summary": ["x"], "id": 5, "skill": {"a": 1}},
        {**here, "started_at": 5, "messages": [{"role": "user", "content": "the parser"}]},
        {**here, "id": "[/x]", "skill": "[/y]", "summary": "its [/z] summary", "started_at": "[/t]", "date": 5},
    ]
    for name in ("memory/sessions.json", "memory/long_term.json"):
        kept(name).parent.mkdir(parents=True, exist_ok=True)
        kept(name).write_text(json.dumps(strange), encoding="utf-8")
    done = run([ANSWER, SUMMARY], "/history", "/memory", "hello")
    assert done.status == 0 and done.wrong == []
    assert "the parser" in done.out and "[/x]" in done.out and "[/y]" in done.out and "its [/z] summary" in done.out
    assert "['x']" not in done.out  # what is no text is not turned into one
    assert [held[:-1] for held in on_record()] == [strange, strange]  # each stays where it is


# ── The tokens of the remote MCP servers ─────────────────────────────────────

def two_sign_ins() -> None:
    """The user's servers and their tokens, there once the session is open: nothing is contacted."""
    urls = {name: f"https://{name}.example/mcp" for name in ("mine", "other")}
    servers = {name: {"url": url, "auth": "oauth"} for name, url in urls.items()}
    config_dir().mkdir(exist_ok=True)
    kept("mcp.json").write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")
    mcp_oauth.tokens_file().write_text(json.dumps({url: {"tokens": {}} for url in urls.values()}), encoding="utf-8")


def test_a_sign_out_that_cannot_be_written_is_said_and_the_session_goes_on(run):
    def no_new_file_can_be_made():
        two_sign_ins()
        kept("mcp-tokens.json.tmp").mkdir()

    done = run([ANSWER, SUMMARY], no_new_file_can_be_made, "/mcp logout mine", "hello")
    assert done.status == 0 and len(done.asked) == 2 and "Session saved." in done.out
    assert len(done.wrong) == 1 and done.wrong[0].startswith("✗ Could not sign out of 'mine': ")
    assert all(mcp_oauth.is_signed_in(f"https://{name}.example/mcp") for name in ("mine", "other"))


@pytest.mark.parametrize("content", [b"{oops", b'{"caf\xe9": 1}', TOO_DEEP, b'["https://mine.example/mcp"]'])
def test_tokens_that_cannot_be_read_mean_that_nobody_is_signed_in(run, content):
    def damaged():
        two_sign_ins()
        mcp_oauth.tokens_file().write_bytes(content)

    done = run([ANSWER, SUMMARY], damaged, "/mcp logout mine", "hello")
    assert done.status == 0 and done.wrong == [] and "'mine' was not signed in." in done.out
    assert mcp_oauth.tokens_file().read_bytes() == content


# ── Settings that cannot be saved, or are not what they should be ────────────

def test_a_setting_that_cannot_be_saved_holds_for_the_session(run, monkeypatch):
    config.save_config({"region": "eu-west-3"})
    before = config_file().read_bytes()
    with monkeypatch.context() as patch:
        done = run([ANSWER, SUMMARY], lambda: closed_from_now_on(patch, "config.json"), "/tokens 900", "hello")
    assert config_file().read_bytes() == before  # it could not be read: what it holds is not written over
    assert done.status == 0 and done.asked[0]["inferenceConfig"]["maxTokens"] == 4096  # of the client given here
    assert done.settings[-1]["max_tokens"] == 900 and "Max output tokens: 900" in done.out
    assert [line for line in done.wrong if line.startswith("! Not saved, so it holds for this session only: ")]


def test_settings_corrected_during_a_session_are_not_written_over(run):
    """What the line at the start asks for. The session holds the defaults: none of them replaces what the file has."""
    mine = {**DEFAULT_CONFIG, "model_id": "mine", "region": "eu-west-3", "profile": "work", "max_turns": 80, "note": 1}
    mine["compact_threshold"] = None  # never compact, which is not what the default means
    typed = {key: value for key, value in mine.items() if key != "streaming"}  # what is missing gets its default
    damage("config.json", "one comma too many")
    done = run(
        [ANSWER, SUMMARY], "/model other.model",
        lambda: config_file().write_text(json.dumps(typed), encoding="utf-8"), "/tokens 900", "hello",
    )
    assert done.status == 0 and read_json(config_file(), dict) == {**mine, "max_tokens": 900}
    # What was said of the model stays true: it holds for the session, and is not in the file.
    assert len(done.wrong) == 2 and "it holds for this session only" in done.wrong[1]
    assert (done.settings[-1]["model_id"], done.settings[-1]["max_tokens"]) == ("other.model", 900)


@needs_modes
def test_in_a_settings_folder_that_is_read_only_the_message_names_what_was_not_saved(run):
    config_dir().mkdir(mode=0o500)  # with no memory folder in it: that one has nothing to do with a setting
    try:
        done = run([A_FILE, ANSWER, SUMMARY], "/tokens 900", "write it", answer="project")
    finally:
        config_dir().chmod(0o700)
    assert done.status == 0 and Path("n.txt").exists()
    assert done.wrong[0].startswith("! Not saved, ") and names(done.wrong[0], "config.json")
    assert done.wrong[1].startswith("! This rule could not be saved, ") and names(done.wrong[1], "permissions.json")


NOT_A_SETTING = [
    ("max_turns", "many"), ("max_tokens", "all"), ("max_tokens", float("inf")), ("max_turns", float("nan")),
    ("shell_timeout", [60]), ("compact_threshold", {"at": 5}), ("model_id", 5), ("region", ["us-east-1"]),
    ("profile", 5), ("current_skill", True), ("compact_threshold", True), ("max_turns", True),
]


@pytest.mark.parametrize("key, value", NOT_A_SETTING)
def test_a_setting_that_is_not_what_it_should_be_is_said_and_its_default_is_used(run, key, value):
    config_dir().mkdir()
    config_file().write_text(json.dumps({"streaming": False, key: value}), encoding="utf-8")
    before = config_file().read_bytes()
    assert load_config() == {**DEFAULT_CONFIG, "streaming": False}
    done = run([ANSWER, SUMMARY], "hello")
    default = DEFAULT_CONFIG[key]
    kind = "a number" if isinstance(default, int) else "a text in quotes"
    assert done.status == 0 and config_file().read_bytes() == before
    said = f'! "{key}" in {config_file()} must be {kind}: it is not used (the default is {default or "none"}).'
    assert done.wrong == [said]


@pytest.mark.parametrize("key, value", NOT_A_SETTING)
def test_a_setting_that_is_not_what_it_should_be_stays_in_the_file_when_another_is_saved(run, key, value):
    """Replaced by its default there, it would be lost, and no longer named at the start."""
    config_dir().mkdir()
    config_file().write_text(json.dumps({key: value}), encoding="utf-8")
    typed, other, saved = "/tokens 900", "max_tokens", 900
    if key == other:
        typed, other, saved = "/skill review", "current_skill", "review"
    said = run([ANSWER, SUMMARY], typed, "hello").wrong
    held = read_json(config_file(), dict)
    assert repr(held[key]) == repr(value) and held[other] == saved  # repr: "not a number" equals nothing
    assert len(said) == 1 and run([ANSWER, SUMMARY], "hello").wrong == said


def test_a_setting_that_is_not_what_it_should_be_gives_way_to_what_the_user_sets(run):
    config_dir().mkdir()
    config_file().write_text('{"max_tokens": "all", "max_turns": "many"}', encoding="utf-8")
    default = DEFAULT_CONFIG["max_tokens"]
    run([ANSWER, SUMMARY], f"/tokens {default}", "hello")  # the default, when it is what the user asks for
    held = read_json(config_file(), dict)
    assert (held["max_tokens"], held["max_turns"]) == (default, "many")


def test_what_the_settings_could_be_so_far_is_taken_as_before():
    held = {
        "max_turns": "20", "max_tokens": None, "compact_threshold": False, "shell_timeout": 60.5, "profile": None,
        "current_skill": "", "region": None, "streaming": "no", "memory_enabled": 1, "prices": [], "unknown": {"a": 1},
    }
    config_dir().mkdir()
    config_file().write_text(json.dumps(held), encoding="utf-8")
    assert damage_report() == []
    held.pop("unknown")
    assert load_config() == {**DEFAULT_CONFIG, **held}


@pytest.fixture
def setup(run, monkeypatch):
    """/setup in a session, with an answer to each question; an exception is raised at the question."""
    def _setup(*answers):
        left = list(answers)

        def ask(*args, **kwargs):
            answer = left.pop(0)
            if isinstance(answer, type):
                raise answer
            return answer

        with monkeypatch.context() as patch:
            patch.setattr(Prompt, "ask", ask)
            patch.setattr(cli, "report_credentials", lambda state: None)
            done = run([ANSWER, SUMMARY], "/setup", "hello")
        assert left == []
        return done

    return _setup


@pytest.mark.parametrize("key", [EOFError, KeyboardInterrupt])
@pytest.mark.parametrize("answers", [[], ["mine"], ["mine", "eu-west-3"]])
def test_setup_that_is_left_at_a_question_changes_nothing_and_the_session_goes_on(setup, answers, key):
    config.save_config(dict(DEFAULT_CONFIG, region="us-west-2"))
    before = config_file().read_bytes()
    done = setup(*answers, key)
    assert done.status == 0 and "· Nothing changed." in done.out and "Session saved." in done.out
    assert config_file().read_bytes() == before and len(done.settings) == 1  # the client is the one of the start


def test_setup_saves_its_three_answers_or_says_once_that_it_cannot(setup):
    mine = {"profile": "mine", "region": "eu-west-3", "model_id": "a.model"}
    done = setup(*mine.values())
    assert done.wrong == [] and load_config() == {**DEFAULT_CONFIG, **mine}
    damage_done = damage("config.json", "one comma too many")
    before = damage_done()
    done = setup("other", "eu-west-1", "b.model")
    assert damage_done() == before
    assert len(done.wrong) == 2 and done.wrong[1].startswith("! Not saved, so it holds for this session only: ")
    assert [done.settings[-1][key] for key in mine] == ["other", "eu-west-1", "b.model"]


# ── Approvals that cannot be saved ───────────────────────────────────────────

def a_request(rule: str = "write") -> ApprovalRequest:
    return ApprovalRequest(kind="write", title="Create a.txt", preview="new", always_key=rule, always_label=rule)


def test_a_rule_that_cannot_be_saved_holds_for_the_session(tmp_path, monkeypatch):
    before = damage("permissions.json", "one comma too many")
    told, asked = [], []
    permissions = Permissions(
        prompt=lambda request: (asked.append(request), "project")[1], store=PermissionStore(tmp_path),
        on_not_saved=told.append,
    )
    content = before()
    assert permissions.approve(a_request()) and permissions.approve(a_request())
    assert len(asked) == 1 and [type(e) for e in told] == [DamagedFile]  # asked once, told once
    assert permissions.always == {"write"} and permissions.saved == set() and before() == content
    assert Permissions(store=PermissionStore(tmp_path)).always == set()  # a later session asks again
    # With nobody to tell, what was approved is done all the same. And a file that is only closed, which could be
    # replaced, is not: the rules of the other projects would go with it.
    kept("permissions.json").write_text('{"/another/folder": ["write"]}', encoding="utf-8")
    with monkeypatch.context() as patch:
        closed_from_now_on(patch, "permissions.json")
        assert Permissions(prompt=lambda request: "project", store=PermissionStore(tmp_path)).approve(a_request())
    assert read_json(kept("permissions.json"), dict) == {"/another/folder": ["write"]}


def test_a_rule_that_is_saved_joins_those_of_the_project(tmp_path):
    store, answers = PermissionStore(tmp_path), iter(["always", "project"])
    store.save({"shell:ls"})
    permissions = Permissions(prompt=lambda request: next(answers), store=store)
    assert permissions.approve(a_request("shell:pwd")) and permissions.approve(a_request())
    assert store.load() == {"shell:ls", "write"}  # and not the one that was allowed for the session only


def test_rules_that_cannot_be_read_when_another_is_saved_are_not_lost(tmp_path, monkeypatch):
    """For an instant, while another program has the file open (Windows): read again at once, it can be."""
    store, told, read_text = PermissionStore(tmp_path), [], Path.read_text
    store.save({"shell:ls"})
    permissions = Permissions(prompt=lambda request: "project", store=store, on_not_saved=told.append)
    refused = [PermissionError(13, "Permission denied")]

    def _read_text(self, *args, **kwargs):
        if refused:
            raise refused.pop()
        return read_text(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", _read_text)
        assert permissions.approve(a_request())
    assert store.load() == {"shell:ls"} and len(told) == 1


def test_a_rule_taken_out_of_the_file_is_not_shown_as_saved(tmp_path):
    store = PermissionStore(tmp_path)
    store.save({"shell:ls"})
    permissions = Permissions(prompt=lambda request: "project", store=store)
    store.save({"shell:ls", "shell:git"})  # by another session of the project: what it adds does not hold in this one
    assert permissions.saved == {"shell:ls"} == permissions.always
    store.save(set())
    assert permissions.saved == set() and permissions.always == {"shell:ls"}  # it holds for this session only
    assert permissions.approve(a_request()) and store.load() == {"write"} == permissions.saved
    assert Permissions().saved == set()  # with no file to keep them in


def test_permissions_shows_which_rules_are_saved_and_which_hold_for_the_session(run):
    store = PermissionStore(Path.cwd())
    store.save({"shell:ls", "shell:pwd"})
    done = run([A_FILE, ANSWER, SUMMARY], "write it", lambda: store.save({"shell:ls"}), "/permissions", answer="always")
    for kind, rule in (
        ("saved for this project", "shell commands starting with: ls"),
        ("this session only", "shell commands starting with: pwd"), ("this session only", "create and change files"),
    ):
        assert re.search(f"^  {kind} +{rule}$", done.out, re.MULTILINE), rule


@pytest.mark.parametrize("typed, rules", [
    ("write", set()), (5, set()), (None, set()), ({"write": True}, set()),
    (["write", 5, None, ["shell:pwd"]], {"write"}),
])
def test_rules_typed_by_hand_in_another_form_allow_nothing_and_end_nothing(tmp_path, typed, rules):
    store = PermissionStore(tmp_path)
    config_dir().mkdir()
    kept("permissions.json").write_text(
        json.dumps({store.workdir: typed, "/another/folder": ["write"]}), encoding="utf-8",
    )
    permissions = Permissions(prompt=lambda request: "project", store=store)
    assert permissions.always == rules == permissions.saved
    assert permissions.approve(a_request("shell:ls")) and store.load() == rules | {"shell:ls"}
    assert read_json(kept("permissions.json"), dict)["/another/folder"] == ["write"]


def test_rules_corrected_during_a_session_are_kept_beside_the_one_it_saves(run):
    here, before = str(Path.cwd()), {str(Path.cwd()): ["shell:ls"], "/another/folder": ["write"]}
    damage("permissions.json", "one comma too many")
    run(
        [A_FILE, ANSWER, SUMMARY], lambda: kept("permissions.json").write_text(json.dumps(before), encoding="utf-8"),
        "write it", answer="project",
    )
    assert read_json(kept("permissions.json"), dict) == {**before, here: ["shell:ls", "write"]}


def test_rules_that_could_not_be_removed_do_not_come_back_with_the_next_ones_that_are_saved(tmp_path):
    store, aside = PermissionStore(tmp_path), kept("permissions.json").with_suffix(".aside")
    store.save({"shell:ls"})
    permissions = Permissions(prompt=lambda request: "project", store=store)
    kept("permissions.json").rename(aside)
    kept("permissions.json").mkdir()
    with pytest.raises(OSError):
        permissions.clear()
    assert permissions.approve(a_request("shell:pwd"))  # cannot be saved either: the others are still to be removed
    kept("permissions.json").rmdir()
    aside.rename(kept("permissions.json"))
    assert permissions.approve(a_request()) and store.load() == {"write"}
    store.save({"write", "shell:git"})  # by another session: from now on, what the file holds is kept
    assert permissions.approve(a_request("shell:ls")) and store.load() == {"write", "shell:git", "shell:ls"}
    permissions.clear()
    assert store.load() == set()
    store.save({"shell:git"})  # by another session, after rules that could be removed
    assert permissions.approve(a_request()) and store.load() == {"write", "shell:git"}


def test_nothing_is_allowed_on_the_word_of_a_file_that_cannot_be_used(tmp_path):
    kept("permissions.json").parent.mkdir(parents=True)
    kept("permissions.json").write_text(json.dumps({str(tmp_path.resolve()): ["write"]}) + ",", encoding="utf-8")
    assert Permissions(store=PermissionStore(tmp_path)).always == set()


@pytest.mark.parametrize("how", ["cut short", FOLDER])
def test_rules_that_cannot_be_removed_are_said_and_no_longer_apply(run, how):
    store = PermissionStore(Path.cwd())
    store.save({"write"})
    aside, broken = kept("permissions.json").with_suffix(".aside"), kept("permissions.json").with_suffix(".broken")

    def unusable():
        kept("permissions.json").rename(aside)
        damage("permissions.json", how)

    def usable():
        kept("permissions.json").rename(broken)
        aside.rename(kept("permissions.json"))

    done = run([], unusable, "/permissions clear", "/permissions", usable)
    assert done.status == 0 and store.load() == {"write"}
    assert len(done.wrong) == 1 and "no longer apply in this session" in done.wrong[0]
    assert "may apply again in the next one" in done.wrong[0] and names(done.wrong[0], "permissions.json")
    assert "No \"always allow\" rule." in done.out and "rules removed" not in done.out
    # Once the file can be used again, the same command removes them.
    done = run([], "/permissions clear")
    assert "✓ All \"always allow\" rules removed for this project." in done.out and store.load() == set()


def test_permissions_clear_writes_nothing_when_no_rule_was_saved(run):
    done = run([], "/permissions clear")
    assert "rules removed" in done.out and not kept("permissions.json").exists()
    PermissionStore(Path("/another/folder")).save({"write"})
    written = kept("permissions.json").stat().st_mtime_ns, kept("permissions.json").stat().st_ino
    done = run([], "/permissions clear")
    assert "rules removed" in done.out
    assert (kept("permissions.json").stat().st_mtime_ns, kept("permissions.json").stat().st_ino) == written


# ── What is kept elsewhere, behind a link ────────────────────────────────────

ELSEWHERE = "/not/there/mine"  # on a disk that is not mounted, for instance


@needs_links
@pytest.mark.parametrize("name", KEPT)
def test_a_link_that_leads_nowhere_is_said_and_stays_a_link(run, name):
    """A file put in the place of the link would hide what is kept there."""
    kept(name).parent.mkdir(parents=True, exist_ok=True)
    kept(name).symlink_to(ELSEWHERE)
    done = run([A_FILE, ANSWER, SUMMARY], "/model other.model", "write it", answer="project")
    assert done.status == 0 and os.readlink(kept(name)) == ELSEWHERE
    assert done.wrong[0].startswith(f"! {kept(name)} leads to a file that is not there: {ELSEWHERE} (is its disk ")


@needs_links
def test_a_settings_folder_behind_a_link_that_leads_somewhere_is_like_any_other(run, tmp_path):
    """Nothing is in it yet: each file that is missing is only missing."""
    (tmp_path / "disk").mkdir()
    config_dir().symlink_to(tmp_path / "disk")
    done = run([A_FILE, ANSWER, SUMMARY], "/tokens 900", "write it", answer="project")
    assert done.status == 0 and done.wrong == [] and "Session saved." in done.out
    assert read_json(tmp_path / "disk" / "config.json", dict) == {**DEFAULT_CONFIG, "max_tokens": 900}
    assert load_server_configs(Path.cwd()) == ([], []) and hooks.load_hooks() == []


@needs_links
def test_a_memory_folder_that_a_link_does_not_reach_is_said_once(run):
    config_dir().mkdir()
    memory.memory_dir().symlink_to(ELSEWHERE)
    done = run([ANSWER, SUMMARY], "hello")
    said = f"{memory.memory_dir()} leads to a folder that is not there: {ELSEWHERE} (is its disk mounted?)"
    assert done.status == 0 and [line for line in done.wrong if line.startswith(f"! {said}. ")] == done.wrong[:1]
    assert f"! This session could not be added to this project's memory: {said}" in done.wrong
    assert os.readlink(memory.memory_dir()) == ELSEWHERE


@needs_links
@pytest.mark.parametrize("arguments", [[], ["-p", "write it", "--yes"]])
def test_a_settings_folder_that_a_link_does_not_reach_is_not_taken_for_one_without_hooks(run, arguments):
    config_dir().symlink_to(ELSEWHERE)
    done = run([A_FILE, ANSWER, SUMMARY], "write it", arguments=arguments)
    assert done.status == 2 and done.asked == [] and not Path("n.txt").exists()
    assert f"✗ {config_dir()} leads to a folder that is not there: {ELSEWHERE} (is its disk " in done.out + done.err


def test_a_junction_that_leads_nowhere_is_not_taken_for_no_hooks_either(run, tmp_path, monkeypatch):
    """What `mklink /J` makes, which Windows lets any account do: `os.path.islink` says no of it. On the
    other systems a link stands for it, and `islink` is made to say no."""
    disk = tmp_path / "disk"
    disk.mkdir()
    with monkeypatch.context() as patch:
        if os.name == "nt":
            subprocess.run(["cmd", "/c", "mklink", "/J", str(config_dir()), str(disk)], check=True, capture_output=True)
        else:
            config_dir().symlink_to(disk)
            patch.setattr(os.path, "islink", lambda path: False)
        disk.rmdir()
        done = run([A_FILE, ANSWER], arguments=["-p", "write it", "--yes"])
    assert done.status == 2 and done.asked == [] and not Path("n.txt").exists()
    assert f"✗ {config_dir()} leads to a folder that is not there: " in done.err


@needs_links
def test_servers_that_a_link_does_not_reach_are_said_to_be_missing(tmp_path):
    config_dir().mkdir()
    kept("mcp.json").symlink_to(ELSEWHERE)
    servers, (problem,) = load_server_configs(tmp_path)
    assert servers == [] and problem.startswith(f"{kept('mcp.json')} leads to a file that is not there: {ELSEWHERE}")


# ── What is typed at the prompt ──────────────────────────────────────────────

NOT_KEPT = "! What you type at the prompt is not kept for later sessions: "


def test_an_input_history_that_cannot_be_used_is_said_once_and_the_lines_of_the_session_are_known(capsys):
    (config_dir() / "input_history").mkdir(parents=True)
    history = ui.get_prompt_session().history
    said = capsys.readouterr().out
    assert said.startswith(NOT_KEPT) and "input_history" in said and said.count("\n") == 1
    assert list(history.load_history_strings()) == []
    history.append_string("first line")
    history.append_string("second line")
    assert history.get_strings() == ["first line", "second line"] and capsys.readouterr().out == ""


def test_a_settings_folder_that_cannot_be_made_does_not_stop_the_input_line(capsys):
    config_dir().write_text("mine", encoding="utf-8")  # a file has its name
    history = ui.get_prompt_session().history
    assert capsys.readouterr().out.startswith(NOT_KEPT)
    history.append_string("first line")
    assert history.get_strings() == ["first line"] and config_dir().read_text(encoding="utf-8") == "mine"


@needs_modes
@pytest.mark.parametrize("closed", ["the file", "the file, to writing", "the folder, with no file in it yet"])
def test_an_input_history_closed_to_the_account_is_said_at_the_start(capsys, closed):
    path, folder = config_dir() / "input_history", closed.startswith("the folder")
    memory.memory_dir().mkdir(parents=True)
    if not folder:
        path.write_bytes(b"\n# 2026-01-01 10:00:00\n+typed before\n")
    shut, before = (config_dir(), 0o700) if folder else (path, 0o600)
    shut.chmod({"the file": 0o000, "the file, to writing": 0o400}.get(closed, 0o500))
    try:
        history = ui.get_prompt_session().history
        assert capsys.readouterr().out.startswith(NOT_KEPT)
        assert list(history.load_history_strings()) == (["typed before"] if closed == "the file, to writing" else [])
        history.append_string("first line")
        assert "first line" in history.get_strings()
    finally:
        shut.chmod(before)
    assert path.exists() is not folder


@needs_links
@pytest.mark.parametrize("folder", [None, pytest.param(0o500, marks=needs_modes)])
def test_an_input_history_that_a_link_does_not_reach_is_said_at_the_start(tmp_path, capsys, folder):
    """It leads to a disk that is not mounted, or to a folder where the file cannot be made."""
    config_dir().mkdir()
    kept("input_history").symlink_to(tmp_path / "disk" / "history")
    if folder is not None:
        (tmp_path / "disk").mkdir(mode=folder)
    history = ui.get_prompt_session().history
    said = capsys.readouterr().out
    assert said.startswith(NOT_KEPT) and str(tmp_path / "disk") in said
    assert ("Permission denied" in said) is (folder is not None)
    history.append_string("first line")
    assert history.get_strings() == ["first line"] and not (tmp_path / "disk" / "history").exists()


@needs_links
def test_nothing_is_said_of_a_link_to_a_file_that_can_be_made(tmp_path, capsys):
    config_dir().mkdir()
    kept("input_history").symlink_to(tmp_path / "history")
    ui.get_prompt_session().history.append_string("first line")
    assert capsys.readouterr().out == "" and "+first line" in (tmp_path / "history").read_text(encoding="utf-8")


def test_a_memory_folder_that_cannot_be_used_does_not_keep_the_input_history_from_being_used(capsys):
    config_dir().mkdir()
    memory.memory_dir().write_text("not a folder", encoding="utf-8")
    ui.get_prompt_session().history.append_string("first line")
    assert capsys.readouterr().out == "" and "+first line" in kept("input_history").read_text(encoding="utf-8")


def test_nothing_is_said_when_the_settings_folder_is_the_one_the_command_runs_in(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERMINALLM_HOME", ".")
    ui.get_prompt_session().history.append_string("first line")
    assert capsys.readouterr().out == "" and "+first line" in Path("input_history").read_text(encoding="utf-8")


def test_nothing_is_said_of_an_input_history_that_can_be_used(capsys):
    history = ui.get_prompt_session().history
    history.append_string("caf\udce9")  # a byte that is no text
    assert list(ui.get_prompt_session().history.load_history_strings()) == ["caf\ufffd"]
    assert capsys.readouterr().out == ""


# ── A name that no file can have, a file that cannot be opened ───────────────

NO_FILE = ["a\0b.txt", pytest.param("x" * 5000, id="too long"), "~no-such-account-here/a.txt"]


@pytest.mark.parametrize("name", NO_FILE)
def test_a_name_that_no_file_can_have_is_an_answer_like_another(tmp_path, monkeypatch, capsys, name):
    monkeypatch.chdir(tmp_path)
    assert ui.load_file_content(name) is None and capsys.readouterr().out.startswith("✗ ")
    typed = f"look at @{name} please"
    assert ToolBox(tmp_path, Permissions(mode="deny")).expand_mentions(typed) == (typed, [], [])


@needs_links
def test_a_link_that_leads_to_itself_is_no_file(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "loop").symlink_to("loop")
    assert ui.load_file_content("loop") is None and capsys.readouterr().out.startswith("✗ ")
    box = ToolBox(tmp_path, Permissions(mode="deny"))
    assert box.expand_mentions("see @loop") == ("see @loop", [], [])
    (tmp_path / "a.txt").write_text("one", encoding="utf-8")
    found, is_error = box.dispatch("search_files", {"pattern": "one"})
    assert not is_error and "a.txt:1: one" in found  # it does not stop the search of the others


@needs_modes
def test_a_file_in_a_closed_folder_cannot_be_read_and_the_session_goes_on(run):
    Path("shut").mkdir()
    Path("shut/a.txt").write_text("mine", encoding="utf-8")
    Path("shut").chmod(0o000)
    try:
        done = run([ANSWER, SUMMARY], "/file shut/a.txt", "see @shut/a.txt")
    finally:
        Path("shut").chmod(0o700)
    assert done.status == 0 and len(done.wrong) == 1 and done.wrong[0].startswith("✗ Cannot read file: ")
    assert done.asked[0]["messages"][0]["content"] == [{"text": "see @shut/a.txt"}]


@needs_modes
def test_a_project_folder_that_can_no_longer_be_entered_does_not_end_the_session(run):
    project = Path.cwd()
    try:
        done = run([ANSWER, ANSWER, SUMMARY], "one", lambda: project.chmod(0o000), "two")
    finally:
        project.chmod(0o700)
    assert done.status == 0 and len(done.asked) == 3 and "Session saved." in done.out


@pytest.mark.parametrize("path, said", [
    ("no.txt", "File not found: "), ("a.txt/b", "File not found: "), (".", "Not a file: "),
    ("big.txt", "File too large (max 500 KB)."), ("a.txt", None),
])
def test_file_says_what_is_wrong_with_a_path(tmp_path, monkeypatch, capsys, path, said):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.txt").write_text("one", encoding="utf-8")
    (tmp_path / "big.txt").write_text("x" * 500_001, encoding="utf-8")
    loaded = ui.load_file_content(path)
    out = capsys.readouterr().out
    assert (loaded is None and said in out) if said else (loaded[0] == "one" and out == "")


def test_a_path_that_goes_through_a_file_is_not_found_by_the_model_either(tmp_path):
    (tmp_path / "a.txt").write_text("one", encoding="utf-8")
    text, is_error = ToolBox(tmp_path, Permissions(mode="auto")).dispatch("read_file", {"path": "a.txt/b"})
    assert is_error and text == "Error: file not found: a.txt/b"


# ── The files the user writes ────────────────────────────────────────────────

@pytest.mark.parametrize("content", [b"{not json", b"[]", b'{"pre_tool": []}', b'{"a": "caf\xe9"}', TOO_DEEP])
def test_hooks_that_cannot_be_used_stop_the_run_and_json_says_why(run, content):
    config_dir().mkdir()
    hooks.hooks_file().write_bytes(content)
    done = run([], arguments=["-p", "hello", "--json"])
    report = json.loads(done.out)
    assert done.status == 2 and report["ok"] is False and str(hooks.hooks_file()) in report["error"]
    assert report["error"].endswith(". Fix or remove it, then start again.") and ".." not in report["error"]
    assert report["error"] in done.err and done.asked == []
    done = run([], arguments=["-p", "hello"])
    assert done.status == 2 and done.out == "" and report["error"] in done.err
    done = run([])
    assert done.status == 2 and report["error"] in done.out


@pytest.mark.parametrize("content", [b"{not json", b'{"caf\xe9": 1}', TOO_DEEP])
def test_servers_of_a_file_that_cannot_be_used_are_said_and_the_others_are_kept(tmp_path, content):
    config_dir().mkdir()
    (config_dir() / "mcp.json").write_text('{"mcpServers": {"mine": {"command": "mine"}}}', encoding="utf-8")
    (tmp_path / ".mcp.json").write_bytes(content)
    servers, problems = load_server_configs(tmp_path)
    assert [server.name for server in servers] == ["mine"]
    assert len(problems) == 1 and problems[0].startswith(".mcp.json: cannot be read (")


@needs_links
def test_hooks_that_a_link_does_not_reach_are_not_taken_for_none(tmp_path, monkeypatch):
    """A guard kept on a disk that is not mounted, for instance: nothing runs without it."""
    hooks.hooks_file().parent.mkdir(parents=True, exist_ok=True)
    hooks.hooks_file().symlink_to("/not/there/hooks.json")
    with pytest.raises(hooks.HookConfigError, match="leads to a file that is not there: /not/there/hooks.json"):
        hooks.load_hooks()
    (tmp_path / "disk").symlink_to("/not/there")  # the link can be far above the settings folder
    with monkeypatch.context() as patch:
        patch.setenv("TERMINALLM_HOME", str(tmp_path / "disk" / "mine" / "settings" / "tllm"))
        with pytest.raises(hooks.HookConfigError, match="/disk leads to a folder that is not there: /not/there "):
            hooks.load_hooks()


@needs_modes
@pytest.mark.parametrize("answers", ["of this Python", "of Python 3.14"])
def test_what_is_in_a_closed_folder_is_said_to_be_closed_and_not_missing(tmp_path, monkeypatch, capsys, answers):
    """With every version of Python: from 3.14 on, `Path.exists` and its like say no there."""
    if answers == "of Python 3.14":
        for name, answer in {"exists": os.path.exists, "is_dir": os.path.isdir, "is_file": os.path.isfile}.items():
            monkeypatch.setattr(Path, name, lambda self, answer=answer, **how: answer(self))
    (tmp_path / "shut" / "in").mkdir(parents=True)
    (tmp_path / "shut" / "a.txt").write_text("mine", encoding="utf-8")
    (tmp_path / "shut" / "mcp.json").write_text("{}", encoding="utf-8")
    (tmp_path / ".mcp.json").symlink_to(tmp_path / "shut" / "mcp.json")
    asked = []
    box = ToolBox(tmp_path, Permissions(prompt=lambda request: asked.append(request) or "yes"))
    box.changes.record(tmp_path / "shut" / "a.txt", b"before", b"mine")
    (tmp_path / "shut").chmod(0o000)
    try:
        said = [
            box.dispatch("read_file", {"path": "shut/a.txt"}),
            box.dispatch("write_file", {"path": "shut/a.txt", "content": "other"}),
            box.dispatch("edit_file", {"path": "shut/a.txt", "old_string": "mine", "new_string": "other"}),
            box.dispatch("list_dir", {"path": "shut/in"}),
            box.dispatch("list_dir", {"path": "shut", "recursive": True}),
            box.dispatch("search_files", {"pattern": "mine", "path": "shut/in"}),
            box.dispatch("search_files", {"pattern": "mine", "path": "shut"}),
        ]
        ((_, undone),) = box.changes.undo_last()
        _, problems = load_server_configs(tmp_path)
        assert ui.load_file_content(str(tmp_path / "shut" / "a.txt")) is None
        around, is_error = box.dispatch("list_dir", {})
    finally:
        (tmp_path / "shut").chmod(0o700)
    assert all(refused and "Permission denied" in text for text, refused in said), said
    assert asked == [] and len(problems) == 1 and "Permission denied" in problems[0]
    assert undone.startswith("failed: ") and (tmp_path / "shut" / "a.txt").read_text(encoding="utf-8") == "mine"
    assert capsys.readouterr().out.startswith("✗ Cannot read file: ")
    assert not is_error and ".mcp.json" in around and "shut/" in around  # a link to what is there stops no list


# ── A byte that is no text ───────────────────────────────────────────────────

def test_a_request_holds_no_half_character():
    client = BedrockClient({"model_id": "test.model"}, client=object())
    # The two halves of one character are that character: the console of Windows can give an emoji so.
    half, whole = "caf\udce9 \ud83d \ud83d\ude00 \U0001f600", "caf\ufffd \ufffd \U0001f600 \U0001f600"
    messages = [
        {"role": "user", "content": [{"text": half}, {"image": {"format": "png", "source": {"bytes": b"\xe9"}}}]},
        {"role": "assistant", "content": [tool_use("read_file", {half: [half, 1, None]})]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "t1", "content": [{"text": half}]}}]},
    ]
    before = json.dumps(messages[1:])
    assert [plain_text(alone) for alone in ("\ud83d", "\udce9", "\ude00\ud83d")] == ["\ufffd", "\ufffd", "\ufffd" * 2]
    look = {"toolSpec": {"name": "look", "description": half, "inputSchema": {"json": {"type": "object"}}}}
    request = client.build_request(messages, system=half, tool_specs=[look])
    assert request["toolConfig"]["tools"][0]["toolSpec"]["description"] == whole
    assert request["system"] == [{"text": whole}]
    assert request["messages"][0]["content"] == [
        {"text": whole}, {"image": {"format": "png", "source": {"bytes": b"\xe9"}}},
    ]
    assert request["messages"][1]["content"][0]["toolUse"]["input"] == {whole: [whole, 1, None]}
    assert request["messages"][2]["content"][0]["toolResult"]["content"] == [{"text": whole}]
    assert messages[0]["content"][0]["text"] == half and json.dumps(messages[1:]) == before  # the conversation is not


def test_a_byte_that_is_no_text_is_sent_kept_and_given_back(run):
    done = run([ANSWER, ([{"text": "a summ\udce9ry"}], "end_turn")], "caf\udce9", "/file caf\udce9.txt", "/caf\udce9")
    assert done.status == 0 and "Session saved." in done.out
    assert done.asked[0]["messages"][0]["content"][0]["text"] == "caf\ufffd"
    (session,), (entry,) = on_record()
    assert session["messages"][0]["content"] == "caf\udce9" and entry["summary"] == "a summ\udce9ry"
    done = run([ANSWER, SUMMARY], "and then?", arguments=["--continue"])
    assert done.status == 0 and done.asked[0]["messages"][0]["content"][0]["text"] == "caf\ufffd"
    assert "summ\ufffdry" in done.asked[0]["system"][0]["text"]


@pytest.mark.parametrize("errors, answer, error", [
    ("strict", b"caf? ?", b"? Empty prompt."),
    ("surrogateescape", b"caf? ?", b"? Empty prompt."),  # what Python sets for stdout on Windows and in a C locale
    ("backslashreplace", rb"caf\xe9 \u2713", rb"\u2717 Empty prompt."),
])
def test_a_character_the_output_cannot_take_never_ends_the_command(run, monkeypatch, errors, answer, error):
    """An encoding of its own for the terminal, or for the file the output goes to. Another way
    to show such characters, chosen with PYTHONIOENCODING, stays the one that was chosen."""
    out, err = (io.TextIOWrapper(io.BytesIO(), encoding="ascii", errors=errors) for _ in range(2))
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", out)
        patch.setattr(sys, "stderr", err)
        status = run([([{"text": "caf\xe9 \u2713"}], "end_turn")], arguments=["-p", "hello"]).status
        refused = run([], arguments=["-p", " "]).status  # said on stderr, with a sign that is not in ASCII
    out.flush()
    err.flush()
    assert status == 0 and answer in out.buffer.getvalue()
    assert refused == 2 and error in err.buffer.getvalue()


@pytest.mark.parametrize("setting", [{}, {"PYTHONUTF8": "1"}, {"LC_ALL": "C"}, {"LC_ALL": "C.UTF-8"}])
def test_what_python_sets_by_itself_for_an_output_never_ends_the_command(setting):
    """In a process of its own: Python chooses by the system and by the locale, and what it chooses may raise."""
    code = (
        "from terminallm import cli\n"
        "try:\n"
        "    cli.main(['--version'])\n"
        "finally:\n"
        "    print('\\u2713 \\ud83d')\n"
    )
    chosen = ("PYTHONIOENCODING", "PYTHONUTF8", "LC_ALL")
    env = {name: value for name, value in os.environ.items() if name not in chosen}
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=Path(__file__).resolve().parent.parent, env={**env, **setting},
        capture_output=True, timeout=120, stdin=subprocess.DEVNULL,
    )
    assert done.returncode == 0 and done.stdout.rstrip().endswith(b"?"), done.stderr[-300:]


@pytest.mark.parametrize("encoding, written", [("cp1252", b'caf\\u00e9 \\u2713'), ("utf-8", "caf\xe9 \u2713".encode())])
def test_the_json_object_says_the_same_whatever_the_output_can_take(run, monkeypatch, encoding, written):
    out = io.TextIOWrapper(io.BytesIO(), encoding=encoding)
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", out)
        run([([{"text": "caf\xe9 \u2713"}], "end_turn")], arguments=["-p", "hello", "--json"])
    out.flush()
    assert written in out.buffer.getvalue()
    assert json.loads(out.buffer.getvalue().decode(encoding))["result"] == "caf\xe9 \u2713"


@pytest.mark.parametrize("prompt, status", [("hello", 0), (" ", 2)])
def test_a_command_that_has_no_output_at_all_does_its_work(run, monkeypatch, prompt, status):
    """Its output was closed (`>&-`), or it has no console (Windows): Python then has no stdout."""
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", None)
        assert run([ANSWER], arguments=["-p", prompt, "--json"]).status == status


def test_an_output_that_cannot_be_set_is_left_as_it_is(run, monkeypatch):
    """Those of a program that calls the command itself: one has not all that Python's own have, one is closed."""
    written = []
    own = SimpleNamespace(errors="strict", encoding="utf-8", write=written.append, flush=lambda: None)
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", own)
        assert run([ANSWER], arguments=["-p", "hello"]).status == 0
    assert "Done." in "".join(written)
    closed = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    closed.close()
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stderr", closed)
        assert run([ANSWER], arguments=["-p", "hello"]).status == 0


def test_a_file_that_holds_whole_characters_only_can_be_read_by_people(tmp_path):
    config.write_json_atomic(tmp_path / "list.json", ["caf\xe9 \u2713"])
    assert (tmp_path / "list.json").read_text(encoding="utf-8") == '[\n  "caf\xe9 \u2713"\n]'
    config.write_json_atomic(tmp_path / "list.json", ["caf\xe9 \udce9"])
    assert read_json(tmp_path / "list.json", list) == ["caf\xe9 \udce9"]


# ── A write that fails ───────────────────────────────────────────────────────

def test_the_error_of_a_write_names_the_file_and_leaves_nothing_beside_it(tmp_path):
    target = tmp_path / "list.json"
    target.mkdir()
    with pytest.raises(OSError) as failed:
        config.write_json_atomic(target, ["one"])
    assert failed.value.filename == str(target) and [path.name for path in tmp_path.iterdir()] == ["list.json"]


def test_what_can_be_read_and_not_written_again_is_said_and_the_session_goes_on(run, monkeypatch):
    """Python 3.12 reads more levels, one inside the other, than it writes."""
    def too_deep(*args, **kwargs):
        raise RecursionError("maximum recursion depth exceeded")

    with monkeypatch.context() as patch:
        patch.setattr(config, "json", SimpleNamespace(loads=json.loads, dumps=too_deep))
        done = run([A_FILE, ANSWER, SUMMARY], "/tokens 900", "write it", answer="project")
    assert done.status == 0 and Path("n.txt").exists()
    assert [name for line in done.wrong for name in KEPT if names(line, name)] == [
        "config.json", "permissions.json", "memory/long_term.json", "memory/sessions.json",
    ]
    assert all(line.endswith(" holds something that is nested too deep to be written again") for line in done.wrong)


@pytest.fixture
def the_disk_is_full(monkeypatch):
    """The next write of a file of the project stops halfway: for lack of room, or for the error given."""
    write = tools._write_over

    def _full(error: BaseException = None):
        left = [error or OSError(28, "No space left on device")]

        def _write_over(f, data):
            if not left:
                return write(f, data)
            with f:
                f.write(data[:len(data) // 2])
            raise left.pop()

        monkeypatch.setattr(tools, "_write_over", _write_over)

    return _full


@contextlib.contextmanager
def no_file_beyond(size: int):
    """The system itself stops every write of this process there: a real failure, in the middle of a file."""
    import resource

    before = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (size, before[1]))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, before)


@pytest.mark.parametrize("name, change", [
    ("edit_file", {"old_string": "one", "new_string": "three"}), ("write_file", {"content": "other\n"}),
])
def test_a_file_that_could_not_be_changed_is_left_as_it_was(tmp_path, the_disk_is_full, name, change):
    (tmp_path / "a.txt").write_bytes(b"one\r\ntwo\r\n")
    box = ToolBox(tmp_path, Permissions(mode="auto"))
    the_disk_is_full()
    text, is_error = box.dispatch(name, {"path": "a.txt", **change})
    assert is_error and "No space left on device" in text
    assert (tmp_path / "a.txt").read_bytes() == b"one\r\ntwo\r\n" and box.changes.undo_last() == []


def test_a_new_file_that_could_not_be_written_whole_is_not_left_there(tmp_path, the_disk_is_full):
    box = ToolBox(tmp_path, Permissions(mode="auto"))
    the_disk_is_full()
    text, is_error = box.dispatch("write_file", {"path": "new.txt", "content": "one\ntwo\n"})
    assert is_error and "No space left on device" in text
    assert list(tmp_path.iterdir()) == [] and box.changes.undo_last() == []


def test_a_file_made_while_the_user_was_asked_is_not_written_over(tmp_path):
    def answer(request):
        (tmp_path / "new.txt").write_bytes(b"mine\n")
        return "yes"

    box = ToolBox(tmp_path, Permissions(prompt=answer))
    text, is_error = box.dispatch("write_file", {"path": "new.txt", "content": "the model's"})
    assert is_error and "File exists" in text and box.changes.undo_last() == []
    assert (tmp_path / "new.txt").read_bytes() == b"mine\n"


@pytest.mark.parametrize("error", [OSError(24, "Too many open files"), KeyboardInterrupt()])
def test_a_file_made_while_the_user_was_asked_is_not_removed_when_nothing_could_be_opened(tmp_path, monkeypatch, error):
    def fails(*args, **kwargs):
        raise error

    def answer(request):
        (tmp_path / "new.txt").write_bytes(b"mine\n")
        monkeypatch.setattr(tools, "open", fails, raising=False)
        return "yes"

    box = ToolBox(tmp_path, Permissions(prompt=answer))
    with contextlib.suppress(KeyboardInterrupt):
        box.dispatch("write_file", {"path": "new.txt", "content": "the model's"})
    assert (tmp_path / "new.txt").read_bytes() == b"mine\n"


def test_a_file_that_could_not_be_put_back_is_said_to_be_so(tmp_path, monkeypatch):
    """A disk that drops out in the middle: the write fails, and so does putting back what the file held."""
    def _write_over(f, data):
        with f:
            f.write(data[:3])
        raise OSError(5, "Input/output error")

    (tmp_path / "a.txt").write_bytes(b"one\ntwo\n")
    monkeypatch.setattr(tools, "_write_over", _write_over)
    box = ToolBox(tmp_path, Permissions(mode="auto"))

    def gone(*args):
        raise OSError(6, "Device not configured")

    opened = iter([open, open, open, gone])  # the second time, the file cannot even be opened again
    monkeypatch.setattr(tools, "open", lambda *args: next(opened)(*args), raising=False)
    for _ in range(2):
        text, is_error = box.dispatch("write_file", {"path": "a.txt", "content": "other\n"})
        assert is_error and "The file may be damaged: it could not be put back as it was" in text


def test_ctrl_c_in_the_middle_of_a_write_leaves_the_file_as_it_was(tmp_path, the_disk_is_full):
    (tmp_path / "a.txt").write_bytes(b"one\n")
    box = ToolBox(tmp_path, Permissions(mode="auto"))
    the_disk_is_full(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        box.dispatch("write_file", {"path": "a.txt", "content": "other\n"})
    assert (tmp_path / "a.txt").read_bytes() == b"one\n" and box.changes.undo_last() == []


def test_a_file_that_undo_could_not_put_back_is_left_as_it_was(tmp_path, the_disk_is_full):
    (tmp_path / "a.txt").write_bytes(b"one\n")
    box = ToolBox(tmp_path, Permissions(mode="auto"))
    box.dispatch("write_file", {"path": "a.txt", "content": "other\n"})
    the_disk_is_full()
    ((name, outcome),) = box.changes.undo_last()
    assert name == "a.txt" and outcome.startswith("failed: ") and (tmp_path / "a.txt").read_bytes() == b"other\n"


@needs_limits
@pytest.mark.parametrize("name, change", [
    ("write_file", {"content": "b" * 12_000}),
    ("edit_file", {"old_string": "a" * 10, "new_string": "b" * 12, "replace_all": True}),
])
def test_a_file_does_not_give_up_its_room_before_it_is_written_whole(tmp_path, name, change):
    """What it gave up could not be had back here: the limit is below the size it has. A full
    disk is like this when another program takes the room at once, or a snapshot keeps it."""
    (tmp_path / "a.txt").write_bytes(b"a" * 10_000)
    box = ToolBox(tmp_path, Permissions(mode="auto"))
    with no_file_beyond(4096):
        text, is_error = box.dispatch(name, {"path": "a.txt", **change})
    assert is_error and (tmp_path / "a.txt").read_bytes() == b"a" * 10_000


@needs_limits
def test_nor_does_undo(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"a" * 10_000)
    box = ToolBox(tmp_path, Permissions(mode="auto"))
    box.dispatch("write_file", {"path": "a.txt", "content": "b" * 12_000})
    with no_file_beyond(4096):
        ((_, outcome),) = box.changes.undo_last()
    assert outcome.startswith("failed: ") and (tmp_path / "a.txt").read_bytes() == b"b" * 12_000


def test_a_file_that_becomes_shorter_ends_where_it_should(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"a" * 10_000)
    box = ToolBox(tmp_path, Permissions(mode="auto"))
    box.dispatch("write_file", {"path": "a.txt", "content": "short\n"})
    assert (tmp_path / "a.txt").read_bytes() == b"short\n"
    assert box.changes.undo_last() == [("a.txt", "restored")]
    assert (tmp_path / "a.txt").read_bytes() == b"a" * 10_000


def test_half_a_character_from_the_model_does_not_empty_a_file(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"one\n")
    box = ToolBox(tmp_path, Permissions(mode="auto"))
    text, is_error = box.dispatch("write_file", {"path": "a.txt", "content": "caf\xe9 \ud83d\n"})
    assert not is_error and (tmp_path / "a.txt").read_bytes() == "caf\xe9 ?\n".encode()
