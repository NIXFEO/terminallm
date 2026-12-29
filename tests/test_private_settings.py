"""What TerminaLLM keeps in its settings folder is its owner's only (macOS, Linux): what it makes is
made so, and what an older version left with ordinary modes is made so at the start of a command."""
import json
import os
from pathlib import Path

import pytest
from rich.console import Console

from terminallm import cli, config, mcp_client, mcp_oauth, memory, skills, turnlog, ui
from terminallm.config import DEFAULT_CONFIG, config_dir
from terminallm.tools import Permissions, PermissionStore, ToolBox

posix_only = pytest.mark.skipif(os.name != "posix", reason="Windows has no owner-only mode bits")
SAID = [{"role": "user", "content": [{"text": "the parser"}]}, {"role": "assistant", "content": [{"text": "Done."}]}]
# What TerminaLLM itself writes in the folder, and what the user writes there.
ITS_FILES = ("config.json", "permissions.json", "memory/sessions.json", "memory/long_term.json", "mcp-tokens.json",
             "input_history", "logs/mcp-mine.log", "logs/turns.log")
ITS_LISTS = ("memory/sessions.json", "memory/long_term.json")
ITS_FOLDERS = ("memory", "memory/resume", "logs")
A_PROJECT = "memory/resume/0123456789abcdef"  # the conversations kept for one working directory
THE_USERS = ("mcp.json", "hooks.json", "TERMINALLM.md", "skills/mine/SKILL.md", "skills/mine/run.sh", "commands/fix.md")


def modes(path) -> str:
    return oct(os.stat(path).st_mode & 0o777)


@pytest.fixture(autouse=True)
def an_ordinary_umask():
    """New files and folders get the modes most systems give them, whatever the umask of the run."""
    before = os.umask(0o022)
    yield
    os.umask(before)


def an_older_settings_folder(home: Path) -> Path:
    """As a version before 0.19.1 left it, with the files the user wrote there: everything with the modes
    any new file or folder gets, but the tokens and the kept conversations, which were private already."""
    for folder in (A_PROJECT, "logs", "skills/mine", "commands"):
        (home / folder).mkdir(parents=True)
    for name in (*ITS_FILES, *THE_USERS, f"{A_PROJECT}/aaaaaaaa.json"):
        (home / name).write_text("[]" if name in ITS_LISTS else "{}", encoding="utf-8")
    (home / "skills/mine/run.sh").chmod(0o755)
    (home / A_PROJECT).chmod(0o700)
    for private_already in ("mcp-tokens.json", f"{A_PROJECT}/aaaaaaaa.json"):
        (home / private_already).chmod(0o600)
    return home


def modes_when_opened(patch) -> list:
    """The modes of each file at the moment it is opened, which makes it: before anything is written in it,
    and before anything could change them, by its name or through its descriptor."""
    opened, make = [], os.open

    def watched(path, flags, mode=0o777, **how):
        fd = make(path, flags, mode, **how)
        opened.append(oct(os.fstat(fd).st_mode & 0o777))
        return fd

    patch.setattr(os, "open", watched)
    return opened


def as_the_user_left_them(home: Path) -> bool:
    return ([modes(home / name) for name in THE_USERS] == ["0o644", "0o644", "0o644", "0o644", "0o755", "0o644"]
            and [modes(home / folder) for folder in ("skills", "skills/mine", "commands")] == ["0o755"] * 3)


# ── What TerminaLLM makes ────────────────────────────────────────────────────

@posix_only
def test_the_settings_folder_and_the_folders_made_in_it_are_made_for_their_owner_only(tmp_path):
    config.ensure_dirs()
    memory.save_conversation(str(tmp_path.resolve()), "aaaaaaaa", SAID)
    mcp_client.open_log("mine").close()
    made = [config_dir(), *(config_dir() / folder for folder in ITS_FOLDERS)]
    assert [modes(folder) for folder in made] == ["0o700"] * 4
    kept = memory._conversation_file(str(tmp_path.resolve()), "aaaaaaaa")
    assert modes(kept.parent) == "0o700" and modes(kept) == "0o600"  # as since they exist


@posix_only
def test_the_folder_is_made_for_its_owner_only_by_whatever_writes_in_it_first(tmp_path, monkeypatch):
    """Each of these can be the first: it makes the settings folder, the folder it needs and what lies
    between them, and all of it is for its owner only, like the file it writes."""
    project = tmp_path.resolve()
    writers = {
        "a sign-in": lambda: mcp_oauth._write({"https://example.test/mcp": {"tokens": {"access_token": "made-up"}}}),
        "a setting": lambda: config.save_config(dict(DEFAULT_CONFIG)),
        "an approval": lambda: PermissionStore(project).save({"shell:ls"}),
        "a session": lambda: memory.close_session(memory.new_session(str(project)), SAID, "a summary"),
        "a kept conversation": lambda: memory.save_conversation(str(project), "aaaaaaaa", SAID),
        "a log": lambda: mcp_client.open_log("mine").close(),
        "the log of the turns": lambda: turnlog.write("end_turn"),
        "the input line": lambda: ui.get_prompt_session(),
    }
    for first, write in writers.items():
        with monkeypatch.context() as elsewhere:
            elsewhere.setenv("TERMINALLM_HOME", str(tmp_path / first))
            write()
            made = [config_dir(), *config_dir().rglob("*")]
            assert [modes(path) for path in made] == ["0o700" if path.is_dir() else "0o600" for path in made], first


def test_what_lies_above_the_settings_folder_is_made_as_any_folder(tmp_path, monkeypatch):
    with monkeypatch.context() as elsewhere:
        elsewhere.setenv("TERMINALLM_HOME", str(tmp_path / "tllm-home" / "deeper" / "settings"))
        config.ensure_dirs()
        assert config.memory_dir().is_dir()
        if os.name == "posix":
            assert modes(tmp_path / "tllm-home" / "deeper") == "0o755" and modes(config_dir()) == "0o700"


@posix_only
def test_a_folder_that_is_there_keeps_its_modes_when_one_is_made_in_it():
    config_dir().mkdir(parents=True)  # the user's own, named with TERMINALLM_HOME
    config.ensure_dirs()
    assert modes(config_dir()) == "0o755" and modes(config.memory_dir()) == "0o700"


@pytest.mark.parametrize("in_the_way", ["the settings folder", "its memory folder"])
def test_a_file_where_a_folder_should_be_is_an_error_as_before(in_the_way):
    found = config_dir() if in_the_way == "the settings folder" else config.memory_dir()
    found.parent.mkdir(parents=True, exist_ok=True)
    found.write_text("not a folder", encoding="utf-8")
    with pytest.raises(OSError):
        config.ensure_dirs()
    assert found.read_text(encoding="utf-8") == "not a folder"


@pytest.mark.parametrize("answer", [PermissionError(13, "Permission denied"), OSError(30, "Read-only file system")])
def test_a_folder_that_is_there_is_no_error_whatever_the_system_says_of_it(monkeypatch, answer):
    """Asked to make a folder that is there, a system can say something else first: the root of a disk
    on Windows, a disk that is read-only. One that is missing and cannot be made is an error, as before."""
    config.memory_dir().mkdir(parents=True)

    def refuses(path, *mode):
        raise answer

    monkeypatch.setattr(os, "mkdir", refuses)
    config.ensure_dirs()
    with pytest.raises(type(answer)):
        config.private_dir(config_dir() / "logs")


@posix_only
def test_the_files_of_the_settings_folder_are_written_for_their_owner_only(tmp_path):
    config.save_config(dict(DEFAULT_CONFIG))
    PermissionStore(tmp_path).save({"shell:ls"})
    session = memory.new_session(str(tmp_path.resolve()))
    memory.close_session(session, SAID, "a summary")
    memory.add_long_term_entry("a summary", str(tmp_path.resolve()), None)
    written = [config_dir() / name for name in ITS_FILES[:4]]
    assert [modes(path) for path in written] == ["0o600"] * 4
    assert [path.name for path in config_dir().iterdir() if path.name.endswith(".tmp")] == []


@posix_only
def test_a_file_written_again_is_its_owners_only_whatever_it_was(tmp_path):
    """What is put in place is a new file each time: the modes of the one it replaces do not last."""
    target = tmp_path / "sessions.json"
    for before in (0o644, 0o666, 0o600, 0o400):
        target.write_text("[]", encoding="utf-8")
        target.chmod(before)
        config.write_json_atomic(target, ["one"])
        assert modes(target) == "0o600" and target.read_text(encoding="utf-8") == '[\n  "one"\n]'


@posix_only
def test_a_file_is_its_owners_only_from_the_moment_it_is_made(tmp_path, monkeypatch):
    """Made so, not changed afterwards: there is no moment when it holds something and others can read it."""
    seen, changed, put = [], [], os.replace

    def watched(src, dst):
        seen.append(modes(src))
        put(src, dst)

    monkeypatch.setattr(os, "replace", watched)
    monkeypatch.setattr(os, "chmod", lambda path, mode, **how: changed.append(mode))
    opened = modes_when_opened(monkeypatch)
    config.write_json_atomic(tmp_path / "sessions.json", ["one"])
    assert opened == ["0o600"] and seen == ["0o600"] and changed == []


@posix_only
def test_what_is_found_under_the_name_a_write_takes_is_not_written_into(tmp_path, monkeypatch):
    """The name is new each time. A file or a link that is there all the same is nobody's to write
    into: the write fails, and what the link points to is as it was."""
    target, theirs = tmp_path / "sessions.json", tmp_path / "theirs.txt"
    theirs.write_text("theirs", encoding="utf-8")
    monkeypatch.setattr(config.secrets, "token_hex", lambda size: "0a0b0c0d")
    (tmp_path / f"sessions.json.{os.getpid()}.0a0b0c0d.tmp").symlink_to(theirs)
    with pytest.raises(FileExistsError):
        config.write_json_atomic(target, ["one"])
    assert theirs.read_text(encoding="utf-8") == "theirs" and not target.exists()


@posix_only
def test_the_log_of_a_local_server_is_its_owners_only_and_is_added_to(monkeypatch):
    changed = []
    with monkeypatch.context() as watching:
        watching.setattr(os, "chmod", lambda path, mode, **how: changed.append(mode))
        opened = modes_when_opened(watching)
        with mcp_client.open_log("my server") as log:
            log.write("first\n")
    kept = config_dir() / "logs" / "mcp-my_server.log"
    assert opened == ["0o600"] and modes(kept) == "0o600" and changed == []  # made so, not changed afterwards
    kept.chmod(0o644)  # as an older version made it
    with mcp_client.open_log("my server") as log:
        log.write("second\n")
    assert modes(kept) == "0o600" and kept.read_text(encoding="utf-8") == "first\nsecond\n"


# ── What an older version left ───────────────────────────────────────────────

@posix_only
@pytest.mark.parametrize("variable", ["not set", "empty", "that very folder"])
def test_in_the_default_folder_what_terminallm_keeps_is_made_its_owners_only(tmp_path, monkeypatch, variable):
    """The default one, also when TERMINALLM_HOME is set but empty, and when it names that very folder, here by
    way of a link: the folder counts, not the words."""
    with monkeypatch.context() as default:
        default.setenv("HOME", str(tmp_path))
        (tmp_path / "me").symlink_to(tmp_path, target_is_directory=True)
        default.setenv("TERMINALLM_HOME", str(tmp_path / "me/.terminallm") if variable == "that very folder" else "")
        if variable == "not set":
            default.delenv("TERMINALLM_HOME")
        home = an_older_settings_folder(tmp_path / ".terminallm")
        assert config_dir().samefile(home) and modes(home) == "0o755"
        config.keep_private()
    assert modes(home) == "0o700"
    assert [modes(home / folder) for folder in ITS_FOLDERS] == ["0o700"] * 3
    assert [modes(home / name) for name in ITS_FILES] == ["0o600"] * 8
    assert as_the_user_left_them(home)  # behind the folder now, and theirs to set


@posix_only
def test_in_a_folder_named_by_the_user_the_files_are_made_so_and_the_folders_keep_their_modes():
    """It is the user's choice, and may hold other things: its modes and those of the folders already
    in it are theirs."""
    home = an_older_settings_folder(config_dir())
    config.keep_private()
    assert modes(home) == "0o755" and [modes(home / folder) for folder in ITS_FOLDERS] == ["0o755"] * 3
    assert [modes(home / name) for name in ITS_FILES] == ["0o600"] * 8
    assert as_the_user_left_them(home)
    for name in ITS_FILES:
        (home / name).chmod(0o666)  # opened up since, by another program: each is closed again, the tokens too
    config.keep_private()
    assert [modes(home / name) for name in ITS_FILES] == ["0o600"] * 8


@posix_only
@pytest.mark.parametrize("default_folder", [True, False])
def test_the_kept_conversations_opened_since_by_another_program_are_closed_again(tmp_path, monkeypatch, default_folder):
    """A copy or a restore that lost the modes. Those of a project are behind a folder of their own, and a
    version before 0.17 kept one file for each project: TerminaLLM has always made both for their owner
    only, and they are closed again wherever the settings are. What else is there is not TerminaLLM's."""
    with monkeypatch.context() as here:
        if default_folder:
            here.delenv("TERMINALLM_HOME")
            here.setenv("HOME", str(tmp_path))
        home = an_older_settings_folder(config_dir())
        memory.save_conversation("/a", "aaaaaaaa", SAID)
        kept = [home / A_PROJECT, memory._conversation_file("/a", "aaaaaaaa").parent, memory._legacy_file("/b")]
        others = [home / "memory/resume/notes", home / "memory/resume/notes.json"]
        others[0].mkdir()
        for path in (kept[2], others[1]):
            path.write_text("{}", encoding="utf-8")
        for path in (*kept, *others):
            path.chmod(0o755)
        config.keep_private()
        assert [modes(path) for path in kept] == ["0o700", "0o700", "0o600"]
        assert [modes(path) for path in others] == ["0o755"] * 2


@posix_only
def test_nobody_gets_a_right_more_and_the_owner_keeps_what_they_had(tmp_path, monkeypatch):
    """Whatever the modes were: read-only stays read-only, and what is private already is not set again."""
    change, set_again = os.chmod, []

    def watched(path, mode, **how):
        set_again.append(mode)
        change(path, mode, **how)

    with monkeypatch.context() as default:
        default.delenv("TERMINALLM_HOME")
        default.setenv("HOME", str(tmp_path))
        home = an_older_settings_folder(tmp_path / ".terminallm")
        for before in (0o644, 0o664, 0o666, 0o640, 0o604, 0o602, 0o601, 0o600, 0o400, 0o200, 0o444, 0o044):
            (home / "memory/sessions.json").chmod(before)
            config.keep_private()
            assert modes(home / "memory/sessions.json") == oct(before & 0o600), oct(before)
            # Read-only is no reason to refuse the command: only what its owner cannot read is (root reads all).
            assert config.closed_to_us() is (os.geteuid() != 0 and not before & 0o400), oct(before)
        for before in (0o755, 0o775, 0o777, 0o750, 0o705, 0o711, 0o700, 0o500, 0o555, 0o2775, 0o1777, 0o077):
            (home / "logs").chmod(before)
            config.keep_private()
            assert modes(home / "logs") == oct(before & 0o700), oct(before)
        (home / "logs").chmod(0o700)
        default.setattr(os, "chmod", watched)
        config.keep_private()  # everything is private by now
    assert set_again == []


@posix_only
def test_a_file_kept_elsewhere_and_linked_from_the_folder_is_made_its_owners_only_too(tmp_path):
    elsewhere = tmp_path / "dotfiles" / "config.json"
    elsewhere.parent.mkdir()
    elsewhere.write_text("{}", encoding="utf-8")
    config_dir().mkdir(parents=True)
    config.config_file().symlink_to(elsewhere)
    config.keep_private()
    assert modes(elsewhere) == "0o600" and config.config_file().is_symlink()
    if os.geteuid() != 0:  # root enters every folder
        elsewhere.parent.chmod(0)
        try:
            assert config.closed_to_us()  # it is there, and cannot be read
        finally:
            elsewhere.parent.chmod(0o700)


@posix_only
def test_the_default_folder_kept_elsewhere_and_linked_is_closed_too(tmp_path, monkeypatch):
    with monkeypatch.context() as default:
        default.delenv("TERMINALLM_HOME")
        default.setenv("HOME", str(tmp_path))
        home = an_older_settings_folder(tmp_path / "dotfiles" / "terminallm")
        config_dir().symlink_to(home, target_is_directory=True)
        config.keep_private()
        assert config_dir().is_symlink() and modes(home) == "0o700" and modes(home.parent) == "0o755"


@posix_only
@pytest.mark.parametrize("linked", ["logs", "memory", "memory/resume", A_PROJECT])
def test_a_folder_elsewhere_that_a_link_in_the_settings_folder_leads_to_keeps_its_modes(tmp_path, monkeypatch, linked):
    """TerminaLLM did not make it, and others may use it, as they may use what else is in it. The files
    TerminaLLM keeps there are closed all the same."""
    with monkeypatch.context() as default:
        default.delenv("TERMINALLM_HOME")
        default.setenv("HOME", str(tmp_path))
        elsewhere = tmp_path / "of everyone"
        (elsewhere / "of another").mkdir(parents=True)
        for folder in (elsewhere, elsewhere / "of another"):
            folder.chmod(0o777)
        name = {"logs": "mcp-mine.log", "memory/resume": f"{Path(A_PROJECT).name}.json"}.get(linked, "sessions.json")
        kept, others = elsewhere / name, [elsewhere / "server.log", elsewhere / "notes.json"]
        for path in (kept, *others):
            path.write_text("[]", encoding="utf-8")
        link = config_dir() / linked
        link.parent.mkdir(parents=True)
        link.symlink_to(elsewhere, target_is_directory=True)
        config.keep_private()
        assert modes(elsewhere) == modes(elsewhere / "of another") == "0o777" and modes(config_dir()) == "0o700"
        assert modes(kept) == ("0o644" if linked == A_PROJECT else "0o600")
        assert [modes(path) for path in others] == ["0o644"] * 2


@posix_only
def test_what_another_account_put_in_the_folder_of_the_logs_is_left_as_it_is(tmp_path, monkeypatch):
    """That folder can be a link to one that others write in. A link they made there can lead to any file of ours: a
    script would no longer run. And their own logs are theirs to close, also when root could do it."""
    shared, script, look = tmp_path / "of everyone", tmp_path / "deploy.sh", os.lstat
    shared.mkdir()
    config_dir().mkdir()
    (config_dir() / "logs").symlink_to(shared, target_is_directory=True)
    for path in (script, shared / "mcp-mine.log", shared / "mcp-theirs.log"):
        path.write_text("", encoding="utf-8")
        path.chmod(0o755)
    (shared / "mcp-their_link.log").symlink_to(script)

    def theirs(path, **how):
        found = look(path, **how)
        return os.stat_result((*found[:4], found.st_uid + 1, *found[5:])) if "their" in Path(path).name else found

    with monkeypatch.context() as another_account:
        another_account.setattr(os, "lstat", theirs)
        config.keep_private()
    assert modes(script) == modes(shared / "mcp-theirs.log") == "0o755" and modes(shared / "mcp-mine.log") == "0o600"


@posix_only
def test_what_a_write_that_was_cut_short_left_is_closed_too():
    """It holds what the file would have held, and stays there until that file is written again: for the
    tokens, the next ones are written into it. A name that no write gives is somebody else's file."""
    home = an_older_settings_folder(config_dir())
    left = [home / name for name in (
        "config.json.tmp", "permissions.json.4242.0a0b0c0d.tmp", "memory/sessions.json.tmp",
        "memory/sessions.json.4242.0a0b0c0d.tmp", "memory/long_term.json.4242.0a0b0c0d.tmp", "mcp-tokens.json.tmp",
    )]
    theirs = [home / name for name in ("mcp.json.tmp", "config.json.mine.tmp", "config.jsonl.tmp")]
    for path in (*left, *theirs):
        path.write_text("{}", encoding="utf-8")
    config.keep_private()
    assert [modes(path) for path in left] == ["0o600"] * 6 and [modes(path) for path in theirs] == ["0o644"] * 3
    mcp_oauth._write({"https://example.test/mcp": {"tokens": {"access_token": "made-up"}}})
    assert not left[-1].exists() and modes(mcp_oauth.tokens_file()) == "0o600"


# ── The folder of someone else, and Windows ──────────────────────────────────

USER, ANOTHER, ROOT, NONE_YET = 501, 502, 0, None


def owners(monkeypatch, me: int, folder, above) -> None:
    """The account that runs the command, the one the settings folder belongs to, and the one of what lies above it."""
    monkeypatch.setattr(os, "geteuid", lambda: me)
    monkeypatch.setattr(config, "_owner", lambda path: folder if path == config_dir() else above)


@posix_only
@pytest.mark.parametrize("me, folder, above, ours", [
    (USER, USER, USER, True), (USER, NONE_YET, USER, True),
    (USER, USER, ROOT, True), (USER, NONE_YET, ROOT, True),     # in a folder of the system, /tmp for instance
    (USER, NONE_YET, ANOTHER, True),                            # wherever it is made
    (USER, ANOTHER, USER, False), (USER, ROOT, USER, False),    # someone else's, or left by a first run with sudo
    (ROOT, ROOT, ROOT, True), (ROOT, NONE_YET, ROOT, True),     # root's own
    (ROOT, USER, USER, False), (ROOT, NONE_YET, USER, False),   # sudo, where the home folder stays the user's
    (ROOT, USER, ROOT, False),                                  # the user's own, in a folder of the system
    (ROOT, ROOT, USER, False),                                  # the same, once root has made the folder there
])
def test_the_settings_folder_is_closed_only_by_the_account_it_is_the_folder_of(monkeypatch, me, folder, above, ours):
    owners(monkeypatch, me, folder, above)
    assert config.ours() is ours and config.file_mode() == (0o600 if ours else 0o666)


@posix_only
def test_whose_a_folder_is_is_asked_of_the_folder_itself(tmp_path, monkeypatch):
    """The other tests give made-up owners. This one needs no second account: the root of the disk is another's."""
    of_the_disk = os.stat("/").st_uid
    assert config._owner(Path("/")) == of_the_disk and config._owner(tmp_path) == os.geteuid()
    assert config._owner(tmp_path / "not there") is None
    if of_the_disk != os.geteuid():
        with monkeypatch.context() as elsewhere:
            elsewhere.setenv("TERMINALLM_HOME", "/")
            assert not config.ours()


@posix_only
@pytest.mark.parametrize("home_folder_of, ours", [(USER, False), (ROOT, True)])
def test_for_root_the_first_folder_that_is_there_says_whose_the_settings_folder_will_be(
    tmp_path, monkeypatch, home_folder_of, ours,
):
    with monkeypatch.context() as elsewhere:
        elsewhere.setenv("TERMINALLM_HOME", str(tmp_path / "not" / "there" / "settings"))
        elsewhere.setattr(os, "geteuid", lambda: ROOT)
        elsewhere.setattr(config, "_owner", lambda path: home_folder_of if path.exists() else None)
        assert config.ours() is ours


@posix_only
@pytest.mark.parametrize("folder", [USER, NONE_YET])
def test_what_sudo_leaves_in_the_folder_of_the_user_is_not_closed_to_them(tmp_path, monkeypatch, folder):
    """In the default folder: on macOS the home folder stays the user's under sudo. What root writes belongs
    to root: closed to all but its owner, the settings and the sessions could no longer be read by the user.
    What is there is left as it is, and these are made as any file, as before. The next command of the user
    closes what is still theirs: the folder, and a file that root only added to."""
    monkeypatch.delenv("TERMINALLM_HOME")
    monkeypatch.setenv("HOME", str(tmp_path))
    if folder is not NONE_YET:
        an_older_settings_folder(config_dir())
    with monkeypatch.context() as sudo:
        owners(sudo, ROOT, folder, USER)
        config.keep_private()
        config.save_config(dict(DEFAULT_CONFIG))
        PermissionStore(tmp_path).save({"shell:ls"})
        session = memory.new_session(str(tmp_path.resolve()))
        memory.close_session(session, SAID, "a summary")
        memory.add_long_term_entry("a summary", str(tmp_path.resolve()), None)
        mcp_client.open_log("mine").close()
        turnlog.write("end_turn")
        memory.save_conversation(str(tmp_path.resolve()), "aaaaaaaa", SAID)
        if folder is NONE_YET:
            ui.get_prompt_session().history.append_string("typed as root")
    kept = memory._conversation_file(str(tmp_path.resolve()), "aaaaaaaa")
    assert [modes(config_dir()), *(modes(config_dir() / each) for each in ITS_FOLDERS)] == ["0o755"] * 4
    assert [modes(config_dir() / name) for name in (*ITS_FILES[:4], *ITS_FILES[-2:])] == ["0o644"] * 6
    assert modes(kept.parent) == "0o700" and modes(kept) == "0o600"  # as they have always been made
    if folder is NONE_YET:
        assert modes(config_dir() / "input_history") == "0o600"  # as since 0.19.1, whoever types
    else:
        config.keep_private()  # the user's next command: what root put in place is root's, this is still theirs
        assert modes(config_dir()) == "0o700" and modes(config_dir() / "logs/mcp-mine.log") == "0o600"


@pytest.mark.parametrize("default_folder", [True, False])
def test_on_windows_no_mode_is_set(tmp_path, monkeypatch, default_folder):
    """A mode only says whether a file is read-only there, and every file reads as open to all. And
    0o700 given to a new folder sets who may enter it: the settings folder made by a command started
    as an administrator would be closed to the user. Only the folders of the kept conversations are
    made with it, as they have always been."""
    changed, made, make = [], {}, os.mkdir

    def watched(path, mode=0o777, **how):
        made[Path(path).name] = mode
        make(path, mode, **how)

    with monkeypatch.context() as there:
        if default_folder:
            there.delenv("TERMINALLM_HOME")
            there.setenv("HOME", str(tmp_path))
            there.setenv("USERPROFILE", str(tmp_path))
        there.setattr(config, "ON_WINDOWS", True)
        there.setattr(os, "mkdir", watched)
        there.setattr(os, "chmod", lambda path, mode, **how: changed.append(mode))
        config.save_config(dict(DEFAULT_CONFIG))
        mcp_client.open_log("mine").close()
        memory.save_conversation(str(tmp_path.resolve()), "aaaaaaaa", SAID)
        config.keep_private()
        folders = {config_dir().name: 0o777, "memory": 0o777, "logs": 0o777, "resume": 0o777}
        folders[memory._conversation_file(str(tmp_path.resolve()), "aaaaaaaa").parent.name] = 0o700
        assert changed == [] and {name: made[name] for name in folders} == folders


def test_what_cannot_be_changed_is_left_and_nothing_is_raised(tmp_path, monkeypatch):
    """In the default folder, where the folders are closed as well as the files: what belongs to another
    account refuses, and a folder may not even be listed. The command goes on."""
    monkeypatch.delenv("TERMINALLM_HOME")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    home, refused = an_older_settings_folder(config_dir()), []

    def refuses(path, mode, **how):
        refused.append(Path(path).name)
        raise PermissionError(1, "not the owner")

    with monkeypatch.context() as not_the_owner:
        not_the_owner.setattr(os, "chmod", refuses)
        config.keep_private()
    assert (home / "config.json").read_text(encoding="utf-8") == "{}"
    if os.name == "posix":
        assert {".terminallm", "memory", "resume", "logs", "config.json"} <= set(refused)
        for folder, closed in (("memory/resume", 0), ("memory", 0o300)):  # 0o300: it can be entered, and not listed
            (home / "memory/sessions.json").chmod(0o644)
            (home / folder).chmod(closed)
            try:
                config.keep_private()
            finally:
                (home / folder).chmod(0o700)
            assert modes(home) == "0o700" and modes(home / "memory/sessions.json") == "0o600"  # the rest is closed


def test_nothing_is_made_where_there_is_no_settings_folder(tmp_path, monkeypatch):
    config.keep_private()
    assert not config_dir().exists()
    with monkeypatch.context() as default:
        default.delenv("TERMINALLM_HOME")
        default.setenv("HOME", str(tmp_path))
        default.setenv("USERPROFILE", str(tmp_path))
        config.keep_private()
        assert not config_dir().exists() and config_dir() == tmp_path / ".terminallm"
    config_dir().mkdir(parents=True)  # nor in one that holds the settings file alone
    config.config_file().write_text("{}", encoding="utf-8")
    config.keep_private()
    assert sorted(path.name for path in config_dir().iterdir()) == ["config.json"]


# ── A folder that is closed to the account that runs the command ─────────────

@pytest.fixture
def nothing_may_run(monkeypatch):
    if os.geteuid() == 0:
        pytest.skip("root enters every folder and reads every file")
    for runs in ("run_interactive", "run_print", "run_doctor", "run_update"):
        monkeypatch.setattr(cli, runs, lambda *args, **kwargs: pytest.fail("the command was run"))
    monkeypatch.setattr(ui, "console", Console(width=400))


@posix_only
@pytest.mark.parametrize("argv", [[], ["doctor"], ["update"], ["-p", "hello"], ["-p", "hello", "--json"]])
def test_a_settings_folder_that_cannot_be_entered_stops_the_command_with_one_message(nothing_may_run, capsys, argv):
    """The folder of another account, which has closed it. Nothing kept there can be read, not even the
    user's own guards: the command says so, where each kind of command says why it was not run."""
    config.ensure_dirs()
    config_dir().chmod(0)
    try:
        assert config.closed_to_us() and cli.main(argv) == 2
    finally:
        config_dir().chmod(0o700)
    captured = capsys.readouterr()
    said, other = (captured.err, captured.out) if "-p" in argv else (captured.out, captured.err)
    words = " ".join(said.split())
    reason = "Your account cannot read what is kept in the settings folder"
    assert words.count(reason) == 1 and "TERMINALLM_HOME" in words
    if "-p" not in argv:  # the console of print mode has its own width, and may cut the path
        assert f"{reason} {config_dir()}: " in words
    if "--json" in argv:
        report = json.loads(other)
        assert report["ok"] is False and report["error"].startswith(f"{reason} {config_dir()}: ")
    else:
        assert other == ""


@posix_only
@pytest.mark.parametrize("closed", [*ITS_FILES[:4], "memory"])
def test_what_cannot_be_read_there_stops_the_command_and_is_not_written_over(
    nothing_may_run, monkeypatch, capsys, closed,
):
    """The folder of another account that this one may enter and write in: what the first one keeps there is
    closed to it, and nothing is saved in its place. One such file is enough: the others may not be there yet.
    The same in a folder of one's own, where the refused command closes nothing."""
    home = an_older_settings_folder(config_dir())
    for name in ITS_FILES[:4]:
        if name != closed:
            (home / name).unlink()
    there = {home / name: (home / name).read_bytes() for name in ITS_FILES if (home / name).exists()}
    (home / closed).chmod(0)
    try:
        assert config.closed_to_us() and cli.main([]) == cli.main(["-p", "hello", "--json"]) == 2  # in one's own
        owners(monkeypatch, USER, ANOTHER, USER)
        assert cli.main(["-p", "hello", "--json"]) == 2
    finally:
        (home / closed).chmod(0o755)
    assert capsys.readouterr().out.count("Your account cannot read what is kept") == 3
    assert {path: path.read_bytes() for path in there} == there
    assert modes(home / "input_history") == "0o644" and not config.closed_to_us()
    if closed != "memory":  # another account's file is at 0600: only the system can say that this one may not read it
        (home / closed).chmod(0o600)
        monkeypatch.setattr(os, "access", lambda path, how: Path(path) != home / closed)
        assert config.closed_to_us()


@posix_only
def test_what_sudo_made_for_root_only_does_not_stop_the_user():
    """The tokens, the lines typed and the kept conversations are made for whoever writes them only, whatever the
    folder. The user signs in again."""
    home = an_older_settings_folder(config_dir())
    for name in ("mcp-tokens.json", "input_history", f"{A_PROJECT}/aaaaaaaa.json"):
        (home / name).chmod(0)
    assert not config.closed_to_us()


def test_a_settings_folder_that_is_not_there_or_holds_no_settings_yet_is_not_closed():
    assert not config.closed_to_us()
    config.ensure_dirs()
    assert not config.closed_to_us()
    config.save_config(dict(DEFAULT_CONFIG))
    assert not config.closed_to_us()


@posix_only
def test_a_project_that_is_the_home_folder_of_another_account_can_be_worked_in(tmp_path, monkeypatch):
    """Its .terminallm is the settings folder of that account, which is closed. No skill and no command come
    from it, and the tools that go through the project pass over it, also when git lists a file of it."""
    if os.geteuid() == 0:
        pytest.skip("root enters every folder")
    project = tmp_path / "app"
    files = [project / ".terminallm/skills/one/SKILL.md", project / ".terminallm/commands/one.md", project / "main.py"]
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("needle", encoding="utf-8")
    toolbox = ToolBox(project, Permissions(mode="deny"))
    assert skills.SkillRegistry(project).get("one") and skills.load_commands(project)
    for listed in (None, files):  # without git, then with it
        monkeypatch.setattr(ToolBox, "_git_files", lambda self, base, listed=listed: listed)
        assert len(toolbox.list_files()) == 3
        (project / ".terminallm").chmod(0)
        try:
            assert skills.SkillRegistry(project).get("one") is None and skills.load_commands(project) == {}
            assert toolbox.list_files() == ["main.py"]
            found, is_error = toolbox.dispatch("search_files", {"pattern": "needle"})
        finally:
            (project / ".terminallm").chmod(0o700)
        assert not is_error and "main.py:1: needle" in found and "SKILL.md" not in found


# ── When ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("argv, runs", [
    ([], "run_interactive"), (["-p", "hello"], "run_print"), (["doctor"], "run_doctor"), (["update"], "run_update"),
])
def test_every_command_starts_by_making_private_what_an_older_version_left(monkeypatch, argv, runs):
    home, order = an_older_settings_folder(config_dir()), []

    def command(*args, **kwargs):
        order.append("private" if os.name != "posix" or modes(home / "memory/sessions.json") == "0o600" else "not yet")
        return 0

    monkeypatch.setattr(cli, runs, command)
    assert cli.main(argv) == 0
    assert order == ["private"]
