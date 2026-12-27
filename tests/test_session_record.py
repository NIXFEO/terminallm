"""A session is in the project's memory from its first turn on: one that never reaches its end
(its terminal was closed, the machine stopped) is not lost from it."""
import itertools
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from rich.console import Console

from terminallm import cli, config, memory, ui
from terminallm.config import DEFAULT_CONFIG

from .conftest import tool_use

ANSWER = ([{"text": "Done."}], "end_turn")
SUMMARY = ([{"text": "a summary"}], "end_turn")


@pytest.fixture(autouse=True)
def wide(monkeypatch):
    """What is printed does not depend on the width of the terminal the tests are run in."""
    monkeypatch.setattr(ui, "console", Console(width=200))


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    """Each save for --continue happens one second after the one before: which of two conversations is
    the most recent does not depend on how fast the test runs, nor on how fine the clock of the machine is."""
    start, ticks = datetime(2026, 12, 26, 10, 0, 0), itertools.count()
    monkeypatch.setattr(
        memory, "_stamp", lambda: (start + timedelta(seconds=next(ticks))).isoformat(timespec="microseconds")
    )


def recorded() -> list:
    """Each session on record: what the user said in it, its summary, and whether it has an end."""
    return [
        ([m["content"] for m in s["messages"] if m["role"] == "user"], s.get("summary"), s.get("ended_at") is not None)
        for s in memory._load(memory._sessions_file())
    ]


class Typed:
    """Stands in for the prompt: what the user types, line by line, then the end of input. Each time
    the input line is asked for, it notes what the project's memory holds at that moment: it is what
    would be left if the session ended there without its end (a closed terminal, a machine that stops)."""

    def __init__(self, *lines: str):
        self.lines, self.seen = list(lines), []

    def prompt(self, *args, **kwargs):
        self.seen.append(recorded())
        if not self.lines:
            raise EOFError
        return self.lines.pop(0)


def session(monkeypatch, make_client, script, *typed: str, resume: bool = False, **settings) -> tuple:
    """run_interactive in the current folder. Returns what the memory held at each input line, and the requests."""
    client, runtime = make_client(script)
    client.check_credentials = lambda: (True, "test credentials")
    prompt = Typed(*typed)
    monkeypatch.setattr(cli, "BedrockClient", lambda cfg: client)
    monkeypatch.setattr(ui, "get_prompt_session", lambda completer, **how: prompt)
    assert cli.run_interactive(dict(DEFAULT_CONFIG, **settings), {}, resume=resume) == 0
    return prompt.seen, runtime.requests


def test_a_session_is_in_the_projects_memory_from_its_first_turn_on(make_client, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen, asked = session(monkeypatch, make_client, [ANSWER, ANSWER, SUMMARY], "the migration plan", "the users table")
    assert seen == [
        [],                                                              # before anything is said
        [(["the migration plan"], None, False)],                         # after the first turn: no summary, no end
        [(["the migration plan", "the users table"], None, False)],      # the same record, as it is now
    ]
    # At its end the same record gets its summary and its end: one session, not two.
    assert recorded() == [(["the migration plan", "the users table"], "a summary", True)] and len(asked) == 3


def test_a_session_in_which_nothing_was_said_has_no_record_at_any_moment(make_client, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    workdir = str(tmp_path.resolve())
    memory.save_conversation(workdir, "aaaaaaaa", [
        {"role": "user", "content": [{"text": "the parser"}]}, {"role": "assistant", "content": [{"text": "Done."}]},
    ])
    client, runtime = make_client([])
    client.check_credentials = lambda: (True, "test credentials")
    prompt = Typed("/usage")
    monkeypatch.setattr(cli, "BedrockClient", lambda cfg: client)
    monkeypatch.setattr(ui, "get_prompt_session", lambda completer, **how: prompt)
    assert cli.run_interactive(dict(DEFAULT_CONFIG), {}, resume=True) == 0
    assert prompt.seen == [[], []] and recorded() == [] and runtime.requests == []


def test_what_was_cleared_is_no_longer_what_the_session_is_recorded_as(make_client, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen, _ = session(monkeypatch, make_client, [ANSWER, ANSWER, SUMMARY], "not to be kept", "/clear", "to be kept")
    assert seen == [
        [],
        [(["not to be kept"], None, False)],
        [],                                      # after /clear: the record went with what was said
        [(["to be kept"], None, False)],
    ]
    assert recorded() == [(["to be kept"], "a summary", True)]


def test_the_records_of_other_sessions_stay_as_they_are(make_client, tmp_path, monkeypatch):
    """Those of this folder and those of another one."""
    monkeypatch.chdir(tmp_path)
    memory.close_session(memory.new_session("/another/folder"), said("elsewhere", "ok"), "its summary")
    session(monkeypatch, make_client, [ANSWER, SUMMARY], "yesterday")
    seen, _ = session(monkeypatch, make_client, [ANSWER, SUMMARY], "today", "/clear")
    elsewhere, earlier = (["elsewhere"], "its summary", True), (["yesterday"], "a summary", True)
    assert seen == [[elsewhere, earlier], [elsewhere, earlier, (["today"], None, False)], [elsewhere, earlier]]
    assert recorded() == [elsewhere, earlier]


def test_with_memory_disabled_no_session_is_recorded_at_any_moment(make_client, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen, asked = session(monkeypatch, make_client, [ANSWER], "hello", memory_enabled=False)
    assert seen == [[], []] and recorded() == [] and len(asked) == 1


def test_the_print_mode_still_records_no_session(make_client, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client, _ = make_client([ANSWER, ANSWER])
    assert cli.run_print("hello", dict(DEFAULT_CONFIG), {}, auto_approve=False, resume=False, client=client) == 0
    assert recorded() == []
    assert cli.run_print("again", dict(DEFAULT_CONFIG), {}, auto_approve=False, resume=True, client=client) == 0
    assert recorded() == []


def test_a_record_that_cannot_be_written_does_not_stop_the_turn(make_client, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    state = cli.AppState(dict(DEFAULT_CONFIG), {}, tmp_path, cli.Permissions(mode="deny"))
    client, _ = make_client([ANSWER, ANSWER])
    state.client = state.agent.client = client
    state.recording = True
    real, failures = memory._save, [OSError(28, "No space left on device")]

    def fails_once(path, entries):
        if path == memory._sessions_file() and failures:
            raise failures.pop()
        real(path, entries)

    monkeypatch.setattr(memory, "_save", fails_once)
    assert cli.send("first", state, cli.PrintEvents()) is not None and recorded() == []
    # It is tried again at the next turn, with everything said so far.
    assert cli.send("second", state, cli.PrintEvents()) is not None
    assert recorded() == [(["first", "second"], None, False)]


# ── What is done with a session that is on record without its end ────────────

def said(*texts: str) -> list[dict]:
    """A conversation: the user and the model in turn."""
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": [{"text": t}]} for i, t in enumerate(texts)]


def test_a_session_that_was_cut_short_is_given_to_later_sessions_by_its_first_request(tmp_path):
    workdir = str(tmp_path.resolve())
    memory.keep_session(memory.new_session(workdir), said("the migration plan", "Done.", "the users table", "Done."))
    context = memory.build_memory_context(workdir)
    assert "Recent sessions without a summary (first request)" in context and "the migration plan" in context


def test_history_marks_the_session_in_progress_and_lists_one_that_was_cut_short(
    make_client, tmp_path, monkeypatch, capsys,
):
    monkeypatch.chdir(tmp_path)
    memory.keep_session(memory.new_session(str(tmp_path.resolve())), said("the migration plan", "Done."))
    session(monkeypatch, make_client, [ANSWER, SUMMARY], "today's work", "/history")
    shown = " ".join(capsys.readouterr().out.split())
    assert "today's work (in progress)" in shown and shown.count("(in progress)") == 1
    assert "the migration plan" in shown  # the one that never reached its end: listed by its first request


def test_history_marks_nothing_in_a_session_in_which_nothing_was_said_yet(make_client, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    memory.keep_session(memory.new_session(str(tmp_path.resolve())), said("the migration plan", "Done."))
    session(monkeypatch, make_client, [], "/history")
    shown = " ".join(capsys.readouterr().out.split())
    assert "the migration plan" in shown and "(in progress)" not in shown


def test_two_sessions_that_record_in_turn_keep_each_others_record(tmp_path):
    workdir = str(tmp_path.resolve())
    one, two = memory.new_session(workdir), memory.new_session(workdir)
    memory.keep_session(one, said("a first word", "ok"))
    memory.keep_session(two, said("from another terminal", "ok"))
    memory.keep_session(one, said("a first word", "ok", "a second word", "ok"))
    first = (["a first word", "a second word"], None, False)
    assert recorded() == [(["from another terminal"], None, False), first]
    memory.close_session(two, said("from another terminal", "ok"), "its summary")
    assert recorded() == [first, (["from another terminal"], "its summary", True)]


def test_a_session_that_has_no_record_is_dropped_without_a_write(tmp_path, monkeypatch):
    memory.keep_session(memory.new_session(str(tmp_path.resolve())), said("kept", "ok"))
    written = []
    monkeypatch.setattr(memory, "_save", lambda path, entries: written.append(path))
    memory.drop_session("no such session")
    assert written == [] and recorded() == [(["kept"], None, False)]


# ── The file itself ──────────────────────────────────────────────────────────

def test_a_file_is_written_under_a_name_of_its_own_and_nothing_is_left_beside_it(tmp_path, monkeypatch):
    target, names = tmp_path / "sessions.json", []
    replace = os.replace

    def watched(src, dst):
        names.append(Path(src).name)
        # It is whole before it is put in place.
        assert Path(src).read_text(encoding="utf-8") in ('[\n  "one"\n]', '[\n  "two"\n]')
        replace(src, dst)

    monkeypatch.setattr(os, "replace", watched)
    config.write_json_atomic(target, ["one"])
    config.write_json_atomic(target, ["two"])
    assert len(set(names)) == 2 and all(name.startswith("sessions.json.") and name.endswith(".tmp") for name in names)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["sessions.json"]
    assert target.read_text(encoding="utf-8") == '[\n  "two"\n]'


def test_a_file_that_cannot_be_put_in_place_leaves_the_one_before_and_nothing_beside_it(tmp_path, monkeypatch):
    target = tmp_path / "sessions.json"
    config.write_json_atomic(target, ["one"])

    def refuses(src, dst):
        raise PermissionError(13, "the file is in use")

    monkeypatch.setattr(os, "replace", refuses)
    with pytest.raises(PermissionError):
        config.write_json_atomic(target, ["two"])
    assert sorted(path.name for path in tmp_path.iterdir()) == ["sessions.json"]
    assert target.read_text(encoding="utf-8") == '[\n  "one"\n]'


def test_a_file_written_so_has_the_modes_any_file_gets(tmp_path):
    """Who may read these files is not this change's subject: they are written as before."""
    target, plain = tmp_path / "sessions.json", tmp_path / "plain.txt"
    config.write_json_atomic(target, ["one"])
    plain.write_text("x", encoding="utf-8")
    assert target.stat().st_mode == plain.stat().st_mode


# ── A turn that did not end well, /resume and --continue, a write that fails, a summary as it was written ──

def test_a_turn_interrupted_after_a_tool_call_is_on_record(make_client, tmp_path, monkeypatch):
    """The turn did not end well, but it was kept: it is part of what was said."""
    monkeypatch.chdir(tmp_path)
    script = [([tool_use("list_dir", {"path": "."})], "tool_use"), KeyboardInterrupt(), SUMMARY]
    seen, _ = session(monkeypatch, make_client, script, "list the files")
    assert seen == [[], [(["list the files"], None, False)]]


def test_after_clear_what_was_said_in_a_conversation_left_with_resume_stays_on_record(
    make_client, tmp_path, monkeypatch,
):
    monkeypatch.chdir(tmp_path)
    memory.save_conversation(str(tmp_path.resolve()), "bbbbbbbb", said("yesterday's subject", "yes"))
    seen, _ = session(monkeypatch, make_client, [ANSWER, SUMMARY], "today's work", "/resume 2", "/clear")
    today = (["today's work"], None, False)
    assert seen == [[], [today], [today], [today]]


def test_what_is_said_after_resume_is_recorded_with_what_was_said_before_it(make_client, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    memory.save_conversation(str(tmp_path.resolve()), "bbbbbbbb", said("yesterday's subject", "yes"))
    typed = ("today's work", "/resume 2", "a word on yesterday's")
    seen, _ = session(monkeypatch, make_client, [ANSWER, ANSWER, SUMMARY], *typed)
    assert seen[-1] == [(["today's work", "yesterday's subject", "a word on yesterday's"], None, False)]


def test_a_word_said_in_a_continued_conversation_is_on_record_from_that_turn_on(make_client, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    memory.save_conversation(str(tmp_path.resolve()), "aaaaaaaa", said("the parser", "Done."))
    seen, _ = session(monkeypatch, make_client, [ANSWER, SUMMARY], "and the tests?", resume=True)
    assert seen == [[], [(["the parser", "and the tests?"], None, False)]]


def test_a_write_that_fails_or_is_interrupted_leaves_nothing_beside_the_file(tmp_path, monkeypatch):
    target = tmp_path / "sessions.json"
    config.write_json_atomic(target, ["one"])
    with pytest.raises(UnicodeEncodeError):  # the text cannot be written: the temporary file was made already
        config.write_json_atomic(target, ["\udce9"])
    assert sorted(path.name for path in tmp_path.iterdir()) == ["sessions.json"]

    def interrupted(src, dst):
        assert Path(src).parent == tmp_path  # beside the file: putting it in place never crosses to another disk
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        config.write_json_atomic(target, ["two"])
    assert sorted(path.name for path in tmp_path.iterdir()) == ["sessions.json"]
    assert target.read_text(encoding="utf-8") == '[\n  "one"\n]'


def test_history_shows_a_summary_as_it_was_written_and_marks_a_long_one(capsys):
    ui.print_history_table([{
        "id": "aaaaaaaa", "date": "2026-12-26 10:00", "skill": "-", "messages": 2,
        "summary": "fix [bold]the[/bold] parser " + "x" * 80, "in_progress": True,
    }])
    shown = " ".join(capsys.readouterr().out.split())
    assert "fix [bold]the[/bold] parser" in shown and "... (in progress)" in shown


# ── What the five fixes are for (one test each) ──────────────────────────────

def test_a_record_whose_text_cannot_be_written_does_not_stop_the_turn_either(make_client, tmp_path, monkeypatch):
    """A byte that was no text, typed or pasted at the input line, reaches the program as a character that
    UTF-8 cannot write. The save for --continue takes it; the record is skipped, and the session goes on."""
    monkeypatch.chdir(tmp_path)
    state = cli.AppState(dict(DEFAULT_CONFIG), {}, tmp_path, cli.Permissions(mode="deny"))
    client, _ = make_client([ANSWER, ANSWER])
    state.client = state.agent.client = client
    state.recording = True
    assert cli.send("caf\udce9 au lait", state, cli.PrintEvents()) is not None and recorded() == []
    assert cli.send("and then?", state, cli.PrintEvents()) is not None and recorded() == []
    assert [path.name for path in config.memory_dir().iterdir() if path.is_file()] == []


def test_a_record_that_clear_could_not_remove_goes_when_the_session_ends(make_client, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    real, writes = memory._save, []

    def fails_at_clear(path, entries):
        if path == memory._sessions_file():
            writes.append(len(entries))
            if len(writes) == 2:
                raise OSError(28, "No space left on device")
        real(path, entries)

    monkeypatch.setattr(memory, "_save", fails_at_clear)
    seen, asked = session(monkeypatch, make_client, [ANSWER], "not to be kept", "/clear")
    cleared = (["not to be kept"], None, False)
    assert seen == [[], [cleared], [cleared]]  # at /clear the record could not be removed
    assert recorded() == [] and len(asked) == 1  # it is when the session ends, and no summary is asked for


def test_a_session_that_goes_on_takes_no_other_sessions_place(tmp_path):
    workdir = str(tmp_path.resolve())
    for number in range(memory.MAX_SESSIONS):
        memory.close_session(memory.new_session(workdir), said(f"session {number}", "ok"), "a summary")
    oldest = recorded()[0]
    going_on = memory.new_session(workdir)
    memory.keep_session(going_on, said("hello", "ok"))
    assert recorded()[0] == oldest and len(recorded()) == memory.MAX_SESSIONS + 1
    memory.drop_session(going_on["id"])  # /clear, and nothing more is said: it leaves no record after all
    assert recorded()[0] == oldest and len(recorded()) == memory.MAX_SESSIONS
    # A session that ends takes the place of the oldest one, as before.
    memory.close_session(memory.new_session(workdir), said("the last one", "ok"), "a summary")
    assert recorded()[0] == (["session 1"], "a summary", True) and len(recorded()) == memory.MAX_SESSIONS


def test_what_a_write_cut_short_left_beside_the_file_goes_at_a_later_write(tmp_path):
    target = tmp_path / "sessions.json"
    left, at_work, older_version, of_another_file, not_a_write = (tmp_path / name for name in (
        "sessions.json.123.0a1b2c3d.tmp", "sessions.json.456.4e5f6a7b.tmp", "sessions.json.tmp",
        "long_term.json.123.0a1b2c3d.tmp", "sessions.json.mine.tmp",
    ))
    for path in (left, at_work, older_version, of_another_file, not_a_write):
        path.write_text("[", encoding="utf-8")
    an_hour_ago = time.time() - 3600
    for path in (left, older_version, of_another_file, not_a_write):
        os.utime(path, (an_hour_ago, an_hour_ago))
    config.write_json_atomic(target, ["one"])
    # Old enough that no write is still at work on them: gone. One that may still be written stays; so
    # does what belongs to another file (it goes when that file is written), and a name no write makes.
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "long_term.json.123.0a1b2c3d.tmp", "sessions.json", "sessions.json.456.4e5f6a7b.tmp", "sessions.json.mine.tmp",
    ]


def test_a_file_that_cannot_be_read_at_a_turn_is_not_taken_for_an_empty_one(tmp_path, monkeypatch):
    """Writing the list back with this session alone would remove the records of every other one."""
    workdir = str(tmp_path.resolve())
    memory.close_session(memory.new_session(workdir), said("yesterday", "ok"), "its summary")
    mine, read_text = memory.new_session(workdir), Path.read_text

    def refuses(self, *args, **kwargs):
        if self == memory._sessions_file():
            raise PermissionError(13, "the file is in use")
        return read_text(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", refuses)
        with pytest.raises(PermissionError):
            memory.keep_session(mine, said("today", "ok"))
        with pytest.raises(PermissionError):
            memory.drop_session(mine["id"])
    earlier = (["yesterday"], "its summary", True)
    assert recorded() == [earlier]  # the records of the other sessions are as they were
    memory.keep_session(mine, said("today", "ok"))  # the next turn, the file readable again
    assert recorded() == [earlier, (["today"], None, False)]


# ── The same fixes, held more closely ────────────────────────────────────────

def test_the_file_never_holds_more_than_one_record_beyond_the_limit(tmp_path):
    """Sessions that go on at the same time, or that are cut short one after the other: one record more, not two."""
    workdir = str(tmp_path.resolve())
    for number in range(memory.MAX_SESSIONS):
        memory.close_session(memory.new_session(workdir), said(f"session {number}", "ok"), "a summary")
    for number in range(3):
        memory.keep_session(memory.new_session(workdir), said(f"cut short {number}", "ok"))
        assert len(recorded()) == memory.MAX_SESSIONS + 1
    assert recorded()[-1] == (["cut short 2"], None, False)


def test_what_a_write_that_was_really_cut_short_leaves_is_what_a_later_write_removes(tmp_path, monkeypatch):
    """The name the writer gives its file and the names the sweep takes are the same, and ten minutes is the age."""
    target = tmp_path / "sessions.json"
    config.write_json_atomic(target, ["one"])

    def ended(src, dst):
        raise KeyboardInterrupt

    with monkeypatch.context() as cut_short:  # the program ends between the write and the move: nothing more runs
        cut_short.setattr(os, "replace", ended)
        cut_short.setattr(Path, "unlink", lambda self, missing_ok=False: None)
        with pytest.raises(KeyboardInterrupt):
            config.write_json_atomic(target, ["two"])
    (left,) = [path for path in tmp_path.iterdir() if path != target]
    config.write_json_atomic(target, ["three"])
    assert left.exists()  # young: a write may still be at work on it
    nine_minutes_ago, eleven_minutes_ago = time.time() - 540, time.time() - 660
    os.utime(left, (nine_minutes_ago, nine_minutes_ago))
    config.write_json_atomic(target, ["four"])
    assert left.exists()
    os.utime(left, (eleven_minutes_ago, eleven_minutes_ago))
    config.write_json_atomic(target, ["five"])
    assert sorted(path.name for path in tmp_path.iterdir()) == ["sessions.json"]


def test_only_the_names_a_write_makes_are_removed_and_only_old_ones(tmp_path):
    target, an_hour_ago, in_an_hour = tmp_path / "sessions.json", time.time() - 3600, time.time() + 3600
    not_a_write = [
        "sessions.json.tmp.old", "sessions.json.12.0a1b2c3d.tmp.bak", "sessionsXjson.tmp", "my-sessions.json.tmp",
    ]
    for name in not_a_write:
        (tmp_path / name).write_text("mine", encoding="utf-8")
        os.utime(tmp_path / name, (an_hour_ago, an_hour_ago))
    ahead = tmp_path / "sessions.json.12.0a1b2c3d.tmp"  # written "in an hour": the clock was set back, it is not old
    ahead.write_text("[", encoding="utf-8")
    os.utime(ahead, (in_an_hour, in_an_hour))
    folder = tmp_path / "sessions.json.13.0a1b2c3d.tmp"  # cannot be removed as a file is: the write goes on
    folder.mkdir()
    os.utime(folder, (an_hour_ago, an_hour_ago))
    config.write_json_atomic(target, ["one"])
    left = sorted(path.name for path in tmp_path.iterdir())
    assert left == sorted([*not_a_write, ahead.name, folder.name, "sessions.json"])
    assert target.read_text(encoding="utf-8") == '[\n  "one"\n]'


@pytest.mark.parametrize("content", ["{not json", '{"a": 1}', ""])
def test_a_file_that_is_not_a_list_is_an_empty_list_at_a_turn(tmp_path, content):
    workdir = str(tmp_path.resolve())
    memory.keep_session(memory.new_session(workdir), said("before", "ok"))
    memory._sessions_file().write_text(content, encoding="utf-8")
    memory.drop_session("no such session")
    memory.keep_session(memory.new_session(workdir), said("today", "ok"))
    assert recorded() == [(["today"], None, False)]


def test_a_file_that_is_not_text_does_not_stop_the_turn(make_client, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state = cli.AppState(dict(DEFAULT_CONFIG), {}, tmp_path, cli.Permissions(mode="deny"))
    client, _ = make_client([ANSWER])
    state.client = state.agent.client = client
    state.recording = True
    config.ensure_dirs()
    memory._sessions_file().write_bytes(b'["caf\xe9"]')
    assert cli.send("hello", state, cli.PrintEvents()) is not None
    assert memory._sessions_file().read_bytes() == b'["caf\xe9"]'


def test_a_record_that_can_never_be_removed_does_not_stop_the_end_of_the_session(make_client, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    real, writes = memory._save, []

    def fails_from_clear_on(path, entries):
        if path == memory._sessions_file():
            writes.append(len(entries))
            if len(writes) >= 2:
                raise OSError(28, "No space left on device")
        real(path, entries)

    monkeypatch.setattr(memory, "_save", fails_from_clear_on)
    session(monkeypatch, make_client, [ANSWER], "not to be kept", "/clear")  # the helper wants it to return 0
    assert recorded() == [(["not to be kept"], None, False)] and len(writes) == 3


# ── A list that holds something else than sessions ───────────────────────────

def test_an_entry_of_the_file_that_is_not_a_session_is_kept_as_one_entry_of_the_list(tmp_path):
    """A list that holds something else than sessions, as another program may leave it: the record of a
    session is kept and dropped all the same, also at the end of a session in which nothing was said.
    Each such entry stays where it is, and goes when a record in its place would."""
    def on_file() -> list:
        return memory._load(memory._sessions_file())

    config.ensure_dirs()
    others = [1, {"id": "other"}, "x", None, [2], {"no": "id"}, 0.5]  # before, between and after a record
    memory._sessions_file().write_text('[1, {"id": "other"}, "x", null, [2], {"no": "id"}, 0.5]', encoding="utf-8")
    mine = memory.new_session(str(tmp_path.resolve()))
    memory.drop_session(mine["id"])  # it has no record: nothing is written
    assert on_file() == others
    memory.keep_session(mine, said("today", "ok"))
    assert on_file()[:-1] == others and on_file()[-1]["id"] == mine["id"]
    memory.drop_session(mine["id"])
    assert on_file() == others
    # Such entries count among the records kept: over the limit the first entries of the list go, whatever they are.
    memory._sessions_file().write_text(str([0] * memory.MAX_SESSIONS + [1, 2]), encoding="utf-8")
    memory.keep_session(mine, said("today", "ok"))
    assert on_file()[:-1] == [0] * (memory.MAX_SESSIONS - 2) + [1, 2] and on_file()[-1]["id"] == mine["id"]
