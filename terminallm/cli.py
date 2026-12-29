"""TerminaLLM command line: arguments, REPL and slash commands."""

from __future__ import annotations

import argparse
import atexit
import json
import sys
import time
from pathlib import Path
from typing import Optional

from botocore.exceptions import BotoCoreError, ClientError
from rich.console import Console
from rich.prompt import Prompt
from rich.text import Text

from . import __version__, export, hooks, memory, pricing, turnlog, ui
from .agent import USAGE_KEYS, Agent, AgentEvents, CompactError, TurnResult
from .bedrock import PROFILE_IS_A_NAME, BedrockClient, describe_error, profiles_found, visible_text
from .config import (
    DEFAULT_CONFIG,
    closed_to_us,
    config_dir,
    config_file,
    damage_report,
    keep_private,
    load_config,
    save_config,
)
from .skills import (
    Skill,
    SkillRegistry,
    build_system_prompt,
    load_commands,
    load_instructions,
    make_custom_skill,
    render_command,
)
from .tools import ApprovalRequest, PermissionStore, Permissions, ToolBox


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="terminallm",
        description="Agent CLI for Amazon Bedrock. Run it from the folder you want to work in.",
    )
    p.add_argument("command", nargs="?", choices=["doctor", "update"],
                   help="doctor: check AWS access, the model and your settings, then exit. "
                        "update: say whether a newer version exists and how to get it (asks pypi.org), then exit")
    p.add_argument("-p", "--print", dest="prompt", metavar="PROMPT",
                   help="run one prompt non-interactively, print the answer and exit")
    p.add_argument("-c", "--continue", dest="resume", action="store_true",
                   help="continue the last conversation held in this folder")
    p.add_argument("--resume", dest="pick", action="store_true",
                   help="choose which saved conversation of this folder to continue")
    p.add_argument("--yes", action="store_true",
                   help="with --print: allow file changes and shell commands without asking")
    p.add_argument("--json", dest="as_json", action="store_true",
                   help="with --print: write one JSON object (answer, usage, tools used) instead of text")
    p.add_argument("--model", help="Bedrock model or inference profile ID (this run only)")
    p.add_argument("--profile", help="AWS profile name (this run only)")
    p.add_argument("--region", help="AWS region (this run only)")
    p.add_argument("--no-tools", action="store_true", help="disable file and shell tools")
    p.add_argument("--plan", action="store_true",
                   help="start in plan mode: the model explores and proposes, files stay untouched")
    p.add_argument("--version", action="version", version=f"terminallm {__version__}")
    return p.parse_args(argv)


# ── Session state ────────────────────────────────────────────────────────────

# Who the file changes of a conversation belong to once that conversation was kept
# nowhere (nothing is being saved, or its save failed) and can no longer be continued.
# Not a conversation id: those are eight hexadecimal digits.
DROPPED = "dropped"


class AppState:
    def __init__(
        self,
        saved_cfg: dict,
        overrides: dict,
        workdir: Path,
        permissions: Permissions,
        resume: bool = False,
        persist_resume: bool = True,
        plan: bool = False,
    ):
        self.cfg = {**saved_cfg, **overrides}  # what is in effect for this run
        self.workdir = workdir.resolve()
        self.tools_enabled: bool = bool(self.cfg.get("tools_enabled", True))
        self.prices, self.price_problems = pricing.parse_prices(self.cfg.get("prices"))
        self.last_error = ""  # why the last message failed, for --json
        self.interrupted = False  # Ctrl+C ended the last message: the print mode then ends as an interruption does
        # False after a turn that failed, was interrupted or cut short: what was typed
        # meanwhile is then not sent by itself (ui.TypedAhead.collect).
        self.ended_well = True
        self.undo_note = ""  # told to the model with the next message, after /undo
        self.memory_enabled: bool = bool(self.cfg.get("memory_enabled", True))
        self.persist_resume = persist_resume and self.memory_enabled
        self.current_skill: Optional[Skill] = None
        self.custom_system = ""

        self.skills = SkillRegistry(self.workdir)
        self.instructions = load_instructions(self.workdir)
        self.commands = load_commands(self.workdir)
        self.permissions = permissions
        self.permissions.plan_mode = plan
        self.sub_events: AgentEvents = AgentEvents()
        self.mcp = None
        self.on_mcp_login = None  # set in interactive mode: shows where to sign in
        self.toolbox = ToolBox(
            self.workdir, permissions, int(self.cfg.get("shell_timeout") or 120), skills=self.skills
        )
        self.toolbox.subagent_runner = self.run_subagent
        found = hooks.load_hooks()  # HookConfigError stops the start: see main
        self.hooks = found
        if found:
            self.toolbox.hooks = hooks.HookRunner(found, self.workdir)
        self.client = BedrockClient(self.cfg)
        self.agent = Agent(
            self.client, self.toolbox.specs(), self.toolbox.dispatch,
            max_turns=int(self.cfg.get("max_turns") or 50),
            streaming=bool(self.cfg.get("streaming", True)),
        )
        self.agent.compact_threshold = int(self.cfg.get("compact_threshold") or 0)
        self.session = memory.new_session(str(self.workdir))
        self.recording = False  # an interactive session is recorded as it goes; the print mode records none
        self.on_record = False  # it has a record in the project's memory
        self.unrecorded = False  # its record could not be written when it ended
        self.log_failed = False  # the log of the turns could not be written: that was said
        self.memory_context = memory.build_memory_context(str(self.workdir)) if self.memory_enabled else ""
        # The conversation in progress is saved under an id of its own, so that
        # several of them can be kept for this folder (--continue, /resume).
        self.conversation_id = memory.new_conversation_id()
        self.conversation_title = ""
        self.conversation_mark: Optional[tuple] = None  # the saved copy this session last read or wrote
        self.undo_notes: dict[str, str] = {}  # notes waiting for conversations that are not in progress
        self.said_here = False  # something was said in the conversation in progress during this session
        # Conversations left with /resume after something was said in them: id -> their messages.
        self.left: dict[str, list[dict]] = {}
        self.just_continued = False  # no answer yet since the conversation was continued: its size is not known
        # The last save of the conversation in progress failed: one is owed. And whether
        # something said since is only on screen (a save may fail with nothing new in it).
        self.unsaved = self.unsaved_words = False
        self.resumed = 0
        if resume:
            saved = memory.list_conversations(str(self.workdir))
            if saved:
                self.resume_conversation(saved[0]["id"], already_last=True)

        skill = self.skills.get(self.cfg.get("current_skill") or "")
        if skill:
            self.set_skill(skill, persist=False)

    def set_option(self, key: str, value) -> None:
        self.set_options({key: value})

    def set_options(self, changed: dict) -> None:
        """Change settings for this run and persist them: what else the file holds stays as
        it is there. Where it cannot be written, or holds what a save would lose, they last
        for the session."""
        self.cfg.update(changed)
        try:
            save_config(changed)
        except (OSError, ValueError) as e:
            ui.print_warning(f"Not saved, so it holds for this session only: {e}")

    def rebuild_client(self) -> None:
        self.client = BedrockClient(self.cfg)
        self.agent.client = self.client

    def set_skill(self, skill: Optional[Skill], persist: bool = True) -> None:
        self.current_skill = skill
        self.session["skill"] = skill.name if skill else None
        if persist and (skill is None or skill.source != "custom"):
            self.set_option("current_skill", skill.name if skill else None)

    @property
    def skill_name(self) -> Optional[str]:
        return self.current_skill.name if self.current_skill else None

    def build_system(self) -> str:
        return build_system_prompt(
            self.current_skill, self.memory_context, self.custom_system,
            workdir=self.workdir, tools_enabled=self.tools_enabled,
            skills_index=self.skills.index(), instructions=self.instructions,
            plan_mode=self.permissions.plan_mode,
        )

    # ── MCP servers ──────────────────────────────────────────────────────────

    def start_mcp(self) -> list[str]:
        """Start configured MCP servers and expose their tools. Returns messages
        for the user (problems, refusals). Project servers need approval, and
        Ctrl+C at the question about one is a no for that server."""
        from . import mcp_client

        configs, notes = mcp_client.load_server_configs(self.workdir)
        approved = []
        for cfg in configs:
            if cfg.source == "project":
                request = ApprovalRequest(
                    kind="mcp-server",
                    title=f"Start the MCP server '{cfg.name}' proposed by this project (.mcp.json)",
                    preview=cfg.summary(), lexer="bash",
                    reason="It runs on your machine with your rights. Approve only if you trust this project.",
                    always_key=cfg.approval_key(), always_label="this server",
                )
                try:
                    allowed = self.permissions.approve(request)
                except KeyboardInterrupt:
                    # This question comes before the first input line, where no turn is there to
                    # be interrupted: Ctrl+C refuses the server, as the end of input does.
                    allowed = False
                if not allowed:
                    notes.append(f"MCP server '{cfg.name}' from .mcp.json was not started (not approved).")
                    continue
            approved.append(cfg)
        if not approved:
            return notes
        try:
            self.mcp = mcp_client.McpManager(self.workdir, on_login=self.on_mcp_login)
            atexit.register(self.close_mcp)  # before they start: servers whose start is interrupted are ended too
            self.mcp.start(approved)
        except ImportError:
            self.mcp = None
            return notes + ["MCP servers are configured but the 'mcp' package is missing: pip install mcp"]
        for name, _, error, _ in self.mcp.status():
            if error:
                notes.append(f"MCP server '{name}' failed to start: {error}")
        for tool in self.mcp.tools():
            self.toolbox.external_specs.append(tool.spec())
            self.toolbox.external_handlers[tool.full_name] = self._mcp_handler(tool)
        self.agent.tool_specs = self.toolbox.specs()
        return notes

    def _mcp_handler(self, tool):
        def call(arguments: dict) -> tuple[str, bool]:
            request = ApprovalRequest(
                kind="mcp", title=f"Use the MCP tool {tool.server} / {tool.name}",
                preview=json.dumps(arguments, indent=2, ensure_ascii=False)[:2000] or "{}", lexer="json",
                always_key=f"mcp:{tool.server}/{tool.name}", always_label="this tool",
            )
            if not self.permissions.approve(request):
                return f"Error: {self.permissions.denial_message()} The tool was not called.", True
            return self.mcp.call(tool, arguments)

        return call

    def mcp_logout(self, name: str) -> str:
        """Forget the sign-in of one of the user's OAuth servers. Returns what to tell the user."""
        from . import mcp_client, mcp_oauth

        configs, _ = mcp_client.load_server_configs(None)
        cfg = next((c for c in configs if c.name == name), None)
        if cfg is None or cfg.auth != "oauth":
            return f"No server named '{name}' with \"auth\": \"oauth\" in your mcp.json."
        if not mcp_oauth.sign_out(cfg.resolved_url()):
            return f"'{name}' was not signed in."
        return f"Signed out of '{name}'. Restart to sign in again; this session keeps its connection until then."

    def close_mcp(self) -> None:
        if self.mcp is not None:
            self.mcp.close()
            self.mcp = None

    def run_subagent(self, task: str) -> str:
        """Run a task in a separate conversation and return its final report."""
        sub = Agent(
            self.client, self.toolbox.specs(for_subagent=True), self.toolbox.dispatch,
            max_turns=min(25, self.agent.max_turns), streaming=False,
        )
        sub.compact_threshold = self.agent.compact_threshold
        sub.within_a_turn = True
        system = build_system_prompt(
            workdir=self.workdir, tools_enabled=True, skills_index=self.skills.index(),
            instructions=self.instructions, plan_mode=self.permissions.plan_mode, subagent=True,
        )
        try:
            result = sub.send(task, system=system, events=self.sub_events)
        finally:
            # What it used counts for the message it works for: the figures under the answer, at
            # the limit of model calls and in the log are those of the whole work.
            turn = self.agent.turn
            for key, n in sub.total_usage.items():
                for usage in (self.agent.total_usage, turn.usage):
                    usage[key] = usage.get(key, 0) + n
            for model, usage in sub.usage_by_model.items():
                merged = self.agent.usage_by_model.setdefault(model, {})
                for key, n in usage.items():
                    merged[key] = merged.get(key, 0) + n
            if sub.turn.tries_again:
                turn.tries_again += sub.turn.tries_again
                turn.again_after = sub.turn.again_after
        report = result.text.strip() or "(the sub-agent returned no text)"
        if result.hit_turn_limit:
            report += "\n\n[The sub-agent stopped at its step limit; this report may be incomplete.]"
        return report

    def checkpoint(self) -> None:
        """Keep the conversation on disk so `terminallm --continue` or /resume can pick it up."""
        if not self.persist_resume:
            return
        workdir = str(self.workdir)
        try:
            if not self.conversation_title and self.agent.messages:
                self.conversation_title = memory.conversation_title(self.agent.messages)
            on_disk = memory.conversation_mark(workdir, self.conversation_id)
            if on_disk is not None and on_disk != self.conversation_mark:
                # Another session saved this conversation since this one read it. That
                # copy holds what was said there: it is neither written over nor,
                # when nothing is left here (after /clear), removed.
                if not self.agent.messages:
                    self.unsaved = False
                    return
                self._goes_its_own_way()
                on_disk = None  # no copy is expected under the new id
            saved = self.agent.messages, self.conversation_title
            try:
                memory.save_conversation(workdir, self.conversation_id, *saved, expect=on_disk)
            except memory.SavedElsewhere:  # by another session, while this save was being written
                self._goes_its_own_way()
                memory.save_conversation(workdir, self.conversation_id, *saved)
            self.conversation_mark = memory.conversation_mark(workdir, self.conversation_id)
            self.unsaved = self.unsaved_words = False
        except (OSError, ValueError, TypeError, RecursionError) as e:
            self.unsaved = bool(self.agent.messages)
            if self.unsaved:
                ui.print_warning(f"Could not save the conversation for --continue: {e}")
            else:  # after /clear there was nothing to save: it is the removal of the saved copy that failed
                ui.print_warning(
                    f"The saved copy of the conversation just cleared could not be removed ({e}): /resume still "
                    "lists it. To remove it, continue it with /resume, then type /clear again."
                )

    def _goes_its_own_way(self) -> None:
        """What is on screen goes on under an id of its own: the copy saved under the
        id it had is another session's from now on. The file changes made here
        follow. The other copy holds the turns they share, tool calls included, but
        an undo made here is told to this conversation only: if that copy is
        continued here later, it is not told again."""
        previous, self.conversation_id = self.conversation_id, memory.new_conversation_id()
        self.toolbox.changes.rename_owner(previous, self.conversation_id)
        ui.print_warning(
            "This conversation was continued in another session: what is said here "
            "is now kept as a conversation of its own."
        )

    def resume_conversation(self, conversation_id: str, already_last: bool = False) -> int:
        """Put a saved conversation in place of the one in progress, which stays
        saved under its own id. Returns the number of messages it holds; 0 when
        it is not there or cannot be read, and then nothing changes.
        `already_last`: it is the most recent conversation of the folder as it is."""
        workdir = str(self.workdir)
        mark = memory.conversation_mark(workdir, conversation_id)
        messages, title = memory.load_conversation(workdir, conversation_id)
        if not messages:
            return 0
        if self.unsaved:
            # A save is owed to the conversation that is left: one more try before it leaves the screen.
            self.checkpoint()
            if not self.unsaved:
                already_last = False  # saved just now, the one that is left is the most recent: not the one chosen
        if self.unsaved_words:
            ui.print_warning(
                "The conversation in progress could not be saved: what was said in it "
                "since its last save is dropped."
            )
        if self.unsaved_words or (self.said_here and not self.persist_resume):
            # What was said in it is kept nowhere: the model that made its file changes is
            # gone with it, and no note about them waits for a copy that may not hold them.
            # (All its changes are counted so, those of turns that were saved before too.)
            self.toolbox.changes.rename_owner(self.conversation_id, DROPPED)
        elif self.undo_note:
            # What belongs to the conversation that is left stays with it.
            self.undo_notes[self.conversation_id] = self.undo_note
        if self.said_here:
            self.left[self.conversation_id] = self.agent.messages
        self.agent.messages = messages
        self.agent.context_tokens = 0  # not known before the next answer
        self.conversation_id, self.conversation_title, self.conversation_mark = conversation_id, title, mark
        self.undo_note = self.undo_notes.pop(conversation_id, "")
        # Back in a conversation of this session: it is in progress again, no longer one
        # that was left. (With nothing saved, what comes back is the copy from before.)
        self.said_here = self.left.pop(conversation_id, None) is not None and self.persist_resume
        self.just_continued, self.unsaved, self.unsaved_words = True, False, False
        self.resumed = len(messages)
        if not already_last:
            # It is the conversation in use from now on: saved again, it becomes the most
            # recent one, the one --continue goes on with. One that already is the most
            # recent is left as it is on disk: only continuing it for real changes it.
            self.checkpoint()
        return self.resumed

    def new_conversation(self) -> None:
        """What follows is another conversation (after /clear)."""
        self.conversation_id, self.conversation_title = memory.new_conversation_id(), ""
        self.conversation_mark, self.said_here, self.just_continued = None, False, False
        self.unsaved = self.unsaved_words = False

    def note_undo(self, owner: str, files: list[str]) -> None:
        """Remember to tell a model that its file changes were undone. The note
        goes to the conversation whose model made them: at once if it is the one
        in progress, when it is continued otherwise. A model that only shares the
        files is told that they changed."""
        files_said = ", ".join(files)
        yours = (
            "[Note from TerminaLLM: the user undid your file changes. These files are back "
            f"to what they were before (files you had created are gone): {files_said}. "
            "Read them again before relying on their content.]"
        )
        if owner in ("", self.conversation_id):
            if self.agent.messages:
                self.undo_note = f"{self.undo_note}\n{yours}".strip()
            return
        if owner != DROPPED:  # a conversation that was kept nowhere is never continued: no note waits for it
            self.undo_notes[owner] = f"{self.undo_notes.get(owner, '')}\n{yours}".strip()
        if self.agent.messages:
            theirs = (
                "[Note from TerminaLLM: the user undid file changes made in another conversation. "
                f"These files are back to an earlier content, or gone if they had just been created: {files_said}. "
                "Read them again before relying on their content.]"
            )
            self.undo_note = f"{self.undo_note}\n{theirs}".strip()

    def _said(self) -> list[dict]:
        """What the session was about: the conversations left with /resume after
        something was said in them, each one once, then the one in progress when
        something was said in it. A conversation that was only continued, with
        nothing said, is not this session's work: when there is nothing else the
        session leaves no record, and no summary is asked of the model, whether
        or not an earlier session recorded that conversation.
        (Two conversations that were one until another session continued it are
        two here as well: the beginning they share is recorded with each.)"""
        said = [message for messages in self.left.values() for message in messages]
        if self.said_here:
            said += self.agent.messages
        return said

    def record_session(self) -> None:
        """Keep in the project's memory what was said in this session so far, with
        no summary. A session that never reaches its end (its terminal was
        closed, the machine stopped) is then not lost from it: the summary is
        what comes with the end (save_session). When nothing said is left, after
        /clear, the record goes too. Like the save for --continue, a record that
        cannot be written, read or encoded does not stop the session: it is
        tried again at the next turn that is kept, and when the session ends."""
        self._put_on_record()

    def _put_on_record(self) -> Optional[Exception]:
        """The work of record_session. Returns what stopped it, for the end of the session to say."""
        said = self._said()
        if not (self.recording and self.memory_enabled and (said or self.on_record)):
            return None
        # Said before the write: Ctrl+C may come right after it, and the record is there then.
        before, self.on_record = self.on_record, True
        try:
            if said:
                memory.keep_session(self.session, said)
            else:
                memory.drop_session(self.session["id"])
        except (OSError, ValueError, TypeError, RecursionError) as e:  # as for the save for --continue: see checkpoint
            self.on_record = before
            return e
        self.on_record = bool(said)
        return None

    def save_session(self, summarize: bool) -> Optional[str]:
        """Record the session at its end, with its summary. Returns why it has none, when
        it was to have one. What cannot be written is said here and stops nothing
        else; `unrecorded` then tells that the session is not on record as it ended."""
        said = self._said()
        if not said or not self.memory_enabled:
            return None
        summary, skipped, reason = None, False, ""
        if summarize:
            try:
                summary = self.client.complete_text(memory.build_summary_prompt(said))
                reason = "" if summary else "the model returned no text"
            except KeyboardInterrupt:
                skipped = True
            except Exception as e:  # noqa: BLE001 - saving must not fail because of the summary
                reason = describe_error(e, self.client.model_id, profile=self.client.profile or "")
        if summary:
            self._remember("The summary of this session", memory.add_long_term_entry,
                           summary, str(self.workdir), self.skill_name)
        # On record from an earlier turn on, it stays there as it was then, without its summary.
        what = "The end of this session" if self.on_record else "This session"
        self.unrecorded = not self._remember(what, memory.close_session, self.session, said, summary or None)
        if reason:
            return f"{'No summary was written' if self.unrecorded else 'Session saved without a summary'}: {reason}"
        return "Summary skipped." if skipped else None

    def _remember(self, what: str, write, *args) -> bool:
        """One of the writes at the end of a session. Returns whether it was done; the user is told when it was not."""
        try:
            write(*args)
        except (OSError, ValueError, TypeError, RecursionError) as e:
            ui.print_warning(f"{what} could not be added to this project's memory: {e}")
            return False
        return True

    def log_turn(self, started: float, failure: Optional[BaseException]) -> None:
        """Add to the log of the turns how the one that was in progress ended. Only for an
        interactive session with memory on: with memory off nothing is kept of a session,
        and the print mode says how it ended where it runs. A line that cannot be
        written stops nothing, and is said once in a session."""
        if not (self.recording and self.memory_enabled):
            return
        turn = self.agent.turn
        if isinstance(failure, KeyboardInterrupt):
            end, why = "interrupted", {}
        elif failure is not None:
            end, why = "error", turnlog.about(failure)
        else:
            end = "limit" if turn.hit_turn_limit else turn.stop_reason or "unknown"
            why = {} if turn.text.strip() else {"text": "none"}
        tokens = {key: int(turn.usage.get(key, 0) or 0) for key in USAGE_KEYS}
        try:
            turnlog.write(
                end, **why, calls=turn.model_calls,
                seconds=max(0, round(time.time() - started)),  # the clock of the machine can be set back meanwhile
                tokens_in=sum(tokens.values()) - tokens["outputTokens"], tokens_out=tokens["outputTokens"],
                tries_again=turn.tries_again, after=turn.again_after, went_on=turn.went_on,
                compactions=turn.compactions, model=self.client.model_id, conversation=self.conversation_id,
                version=__version__,
            )
        except OSError as e:
            if not self.log_failed:
                ui.print_warning(
                    f"The log of how messages end could not be written in {turnlog.log_file()}: {e.strerror or e}"
                )
            self.log_failed = True


# ── Sending a message ────────────────────────────────────────────────────────

# What Bedrock gives as the reason for the end of an answer, when the model was not done.
ENDED_EARLY = {
    "max_tokens": "Response cut off at the output limit. Raise it with /tokens <n>.",
    "model_context_window_exceeded": (
        "The conversation is too long for this model, and its answer was cut off. /compact shortens it; "
        "then send another message to let it continue."
    ),
    "tool_use": (  # as the end of a turn: the call would have been run, and the turn gone on
        "The model ended its answer to call a tool, and there was no call to run. "
        "Send another message to let it continue."
    ),
    "malformed_tool_use": (
        "The model wrote a tool call that cannot be read, and its answer ended there. "
        "Send another message to let it continue."
    ),
    "malformed_model_output": (
        "The model wrote something that cannot be read, and its answer ended there. "
        "Send another message to let it continue."
    ),
    "guardrail_intervened": "A Bedrock guardrail stopped this answer.",
    "content_filtered": "Bedrock's content filter stopped this answer.",
}


def _describe(e: BaseException, state: AppState) -> str:
    return describe_error(e, state.client.model_id, str(state.cfg.get("region")), state.client.profile or "")


def compact(state: AppState, focus: str = "", automatic: bool = False) -> bool:
    """Summarise the conversation to free context. Returns True if it was compacted."""
    before = state.agent.context_tokens
    try:
        with ui.status("Compacting the conversation..."):
            done = state.agent.compact(focus)
    except KeyboardInterrupt:
        ui.print_warning("Compaction cancelled; the conversation is unchanged.")
        return False
    except CompactError as e:
        ui.print_warning(f"Compaction failed; the conversation is unchanged. {e}")
        return False
    except Exception as e:  # noqa: BLE001 - as in send: whatever stops it, the session goes on
        ui.print_warning(f"Compaction failed; the conversation is unchanged. {_describe(e, state)}")
        return False
    finally:
        show_client_notices(state)
    if not done:
        if not automatic:
            ui.print_info("Nothing to compact yet.")
        return False
    state.checkpoint()
    size = f" (was about {before:,} tokens)" if before else ""
    ui.print_success(f"Conversation compacted into a summary{size}.")
    return True


def export_conversation(state: AppState, name: str = "") -> None:
    """Write the conversation to a Markdown file in the working directory."""
    if not state.agent.messages:
        ui.print_info("Nothing to export yet.")
        return
    try:
        path = export.save(state.agent.messages, state.toolbox, name, model=state.client.model_id)
    except export.ExportError as e:
        ui.print_error(str(e))
        return
    ui.print_success(f"Conversation exported to {path.relative_to(state.workdir)}")
    ui.print_info(
        "It holds what the model read and ran (file contents, command output): "
        "look it over before you share or commit it."
    )


def resume_command(state: AppState, argument: str = "") -> None:
    """/resume: show the conversations saved for this folder and continue the one
    chosen. /resume <number> chooses at once; /resume clear forgets the others."""
    workdir, argument, saving = str(state.workdir), argument.strip(), state.persist_resume
    if argument.lower() == "clear":
        # Forgetting is not saving: it is done with the memory turned off too, and
        # then nothing is kept, since the conversation in progress is not being saved.
        if state.unsaved:
            state.checkpoint()  # a save is owed to the one in progress: it is the one to keep
        removed, stayed = memory.delete_conversations(workdir, keep=state.conversation_id if saving else "")
        forgotten = f"Saved conversations of this folder forgotten: {removed}."
        if stayed:
            ui.print_warning(
                f"{forgotten} Still there: {stayed}, which could "
                "not be removed (a file in use by another program?). /resume clear tries again."
            )
        elif not removed:
            ui.print_info("No other saved conversation in this folder.")
        elif state.unsaved:
            ui.print_warning(f"{forgotten} The one in progress could not be saved.")
        elif saving and state.agent.messages:
            ui.print_success(f"{forgotten} The one in progress is kept.")
        else:
            ui.print_success(forgotten)
        return
    # The list is read as it is on disk: looking at it changes nothing there, so
    # the numbers shown stay true until a conversation is chosen or something is said.
    saved = memory.list_conversations(workdir)
    off = '"memory_enabled" is false in your settings'
    if not saved:
        ui.print_info(
            "No saved conversation in this folder." if saving
            else f"No saved conversation in this folder, and none is being saved: {off}."
        )
        return
    if not saving:
        # What was said on screen is kept nowhere: say what choosing another conversation does to it.
        lost = " Continuing one of them drops the conversation in progress." if state.said_here else ""
        ui.print_info(f"{off}: these conversations were saved before, and nothing said now is being saved.{lost}")
    # The conversation on screen is the one saved under its id only while that copy
    # is the one this session last read or wrote. Saved since by another session, it
    # holds what was said there: a conversation to continue, like the others.
    ours = memory.conversation_mark(workdir, state.conversation_id) == state.conversation_mark
    current, elsewhere = (state.conversation_id, "") if ours else ("", state.conversation_id)
    if argument:
        number = ui.conversation_number(argument)
    else:
        ui.print_conversations(saved, current, elsewhere)
        number = ui.ask_conversation()
        if number is None:
            ui.print_info("Nothing changed.")
            return
    if not 1 <= number <= len(saved):
        ui.print_error(f"No conversation has that number. /resume lists them, from 1 to {len(saved)}.")
        return
    chosen = saved[number - 1]
    if chosen["id"] == current:
        ui.print_info("That is the conversation in progress.")
        return
    if state.resume_conversation(chosen["id"], already_last=number == 1):
        ui.print_success(f"Continuing: {chosen['title']} ({ui.count_messages(state.resumed)}).")
    else:
        ui.print_error("That conversation can no longer be read.")


def show_client_notices(state: AppState) -> None:
    notices = getattr(state.agent.client, "notices", None)
    while notices:
        ui.print_warning(notices.pop(0))


def send(
    text: str, state: AppState, events: AgentEvents, attachments: Optional[list[dict]] = None
) -> Optional[TurnResult]:
    """Run one user message through the agent. Returns None on failure."""
    threshold = int(state.cfg.get("compact_threshold") or 0)
    if threshold and state.agent.context_tokens > threshold:
        ui.print_info(f"Context is large ({state.agent.context_tokens:,} tokens): compacting first.")
        compact(state, automatic=True)

    # How the conversation starts is what it is known by in a list. It is taken
    # from what the user typed, now: a first turn long enough to be compacted
    # no longer holds it at the end.
    typed, starts_it = text, not state.agent.messages and not state.conversation_title
    if state.undo_note:
        text = f"{state.undo_note}\n\n{text}"
    state.last_error, state.interrupted = "", False
    state.toolbox.changes.begin_turn(state.conversation_id)
    before = list(state.agent.messages)
    result: Optional[TurnResult] = None
    started, failure = time.time(), None
    state.agent.turn = TurnResult()  # until the agent begins this one, no other turn is told in its place
    try:
        result = state.agent.send(
            text, system=state.build_system(), events=events, use_tools=state.tools_enabled,
            attachments=attachments,
        )
    except KeyboardInterrupt as e:
        failure = e
        state.last_error, state.interrupted = "Interrupted.", True
        ui.print_warning(state.last_error)
    except Exception as e:  # noqa: BLE001 - whatever stops a turn, the session and what was done go on
        failure = e
        state.last_error = _describe(e, state)
        ui.print_error(state.last_error)
    finally:
        # A message that fails before any answer is taken back and the history is as it
        # was. In every other case the conversation went on, whatever its length now.
        kept = result is not None or state.agent.messages != before
        if kept:
            state.said_here, state.just_continued = True, False
            state.undo_note = ""  # it went with the message
            if starts_it:
                state.conversation_title = memory.conversation_title([{"role": "user", "content": [{"text": typed}]}])
        # A message taken back left nothing new to save. Saving all the same would
        # make a conversation of its own out of one that another session continued,
        # with nothing said here. An earlier save that failed is still tried again.
        if kept or state.unsaved:
            state.checkpoint()
            if kept and state.unsaved:
                state.unsaved_words = True
        if kept:
            state.record_session()  # the session is in the project's memory from its first turn on
        show_client_notices(state)
        state.log_turn(started, failure)
    if result is None:
        return None

    if result.hit_turn_limit:
        ui.print_warning(
            f"Stopped after {result.model_calls} model calls (max_turns). "
            "Send another message to let it continue."
        )
        return result
    if not result.text.strip():
        ui.print_warning("The model returned no text.")
    if result.stop_reason in ENDED_EARLY:
        ui.print_warning(ENDED_EARLY[result.stop_reason])
    elif result.stop_reason not in ("end_turn", "stop_sequence", ""):  # one that is not known here yet
        ui.print_warning(f"Bedrock ended this answer early ({result.stop_reason}).")
    return result


def may_go_on(state: AppState, result: TurnResult) -> bool:
    """At the limit of model calls for one message, in an interactive session: the user says. When
    the input is not a terminal, what comes next in it is a message, not an answer."""
    if not sys.stdin.isatty():
        return False
    price = state.prices.get(state.client.model_id)
    cost = pricing.cost(result.usage, price) if price else None
    return ui.ask_to_go_on(result.model_calls, state.agent.max_turns, result.usage, cost)


# ── Slash commands ───────────────────────────────────────────────────────────

def handle_command(cmd: str, state: AppState, events: AgentEvents) -> bool:
    """Run a slash command. Returns False when the user asked to quit."""
    parts = cmd.strip().split(maxsplit=2)
    verb = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else ""
    rest = cmd.strip()[len(parts[0]):].strip()

    if verb in ("/exit", "/quit"):
        return False

    elif verb == "/help":
        ui.print_help()

    elif verb == "/clear":
        ui.console.clear()
        state.agent.clear()
        state.undo_note = ""
        state.checkpoint()  # nothing left: the saved copy of this conversation is removed
        # With no copy left to continue, the model that made its file changes is gone:
        # an undo of them is not told to it later (see DROPPED).
        if not state.persist_resume or memory.conversation_mark(str(state.workdir), state.conversation_id) is None:
            state.toolbox.changes.rename_owner(state.conversation_id, DROPPED)
        state.new_conversation()
        state.record_session()  # what was cleared is no longer what the session is recorded as
        ui.print_info("Conversation cleared.")

    elif verb == "/compact":
        compact(state, focus=rest)

    elif verb == "/export":
        export_conversation(state, rest)

    elif verb == "/resume":
        resume_command(state, rest)

    elif verb == "/usage":
        total, unpriced = pricing.session_cost(state.agent.usage_by_model, state.prices)
        ui.print_usage(state.agent.total_usage, prefix="Session: ", cost=total)
        ui.print_info(f"Current context: about {state.agent.context_tokens:,} tokens")
        ui.print_cost_notes(unpriced, state.price_problems, total is not None, str(config_file()))

    elif verb == "/skill":
        if not arg:
            state.skills.reload()
            ui.print_skills_table(state.skills.all(), state.skill_name)
        elif arg.lower() == "off":
            state.set_skill(None)
            ui.print_info("Skill deactivated.")
        elif arg.lower() == "custom":
            if len(parts) < 3:
                ui.print_error("Usage: /skill custom <system prompt>")
            else:
                state.set_skill(make_custom_skill(parts[2]))
                ui.print_success("Custom skill active for this session.")
        else:
            state.skills.reload()
            skill = state.skills.get(arg)
            if skill:
                state.set_skill(skill)
                ui.print_success(f"Skill active: {skill.icon} {skill.name} ({skill.source})")
            else:
                ui.print_error(f"Unknown skill. Available: {', '.join(state.skills.names())}")

    elif verb == "/system":
        if not rest:
            if state.custom_system:
                ui.print_panel(state.custom_system, "System prompt")
            else:
                ui.print_info("No custom system prompt.")
        elif rest.lower() == "off":
            state.custom_system = ""
            ui.print_info("System prompt removed.")
        else:
            state.custom_system = rest
            ui.print_success("System prompt set for this session.")

    elif verb == "/tools":
        if arg.lower() in ("on", "off"):
            state.tools_enabled = arg.lower() == "on"
        status = "on" if state.tools_enabled else "off"
        ui.print_info(f"Tools: {status} · working directory: {state.workdir}")

    elif verb == "/plan":
        state.permissions.plan_mode = arg.lower() != "off"
        if state.permissions.plan_mode:
            ui.print_success(
                "Plan mode on: the model can look around and propose a plan, but not change files. "
                "/plan off when you want it carried out."
            )
        else:
            ui.print_success("Plan mode off: changes are possible again, with your approval.")

    elif verb == "/undo":
        outcomes = state.toolbox.changes.undo_last()
        ui.print_undo(outcomes)
        undone = [name for name, outcome in outcomes if outcome in ("restored", "removed")]
        if undone:
            state.note_undo(state.toolbox.changes.last_owner, undone)

    elif verb == "/doctor":
        run_doctor(state.cfg, state.workdir, state.client)

    elif verb == "/todos":
        if state.toolbox.todos:
            ui.print_todos(state.toolbox.todos)
        else:
            ui.print_info("No task list yet. The model creates one for work with several steps.")

    elif verb == "/permissions":
        if arg.lower() == "clear":
            try:
                state.permissions.clear()
            except (OSError, ValueError) as e:
                ui.print_warning(
                    "The \"always allow\" rules no longer apply in this session, but those saved for this project "
                    f"could not be removed, and may apply again in the next one: {e}"
                )
            else:
                ui.print_success("All \"always allow\" rules removed for this project.")
        else:
            saved = state.permissions.saved
            ui.print_permission_rules(sorted(state.permissions.always - saved), sorted(saved))

    elif verb == "/mcp":
        if arg.lower() == "logout":
            if len(parts) > 2:
                name = parts[2].strip()
                try:
                    ui.print_info(state.mcp_logout(name))
                except OSError as e:
                    ui.print_error(f"Could not sign out of '{name}': {e}")
            else:
                ui.print_error("Usage: /mcp logout <server>")
        else:
            ui.print_mcp_status(state.mcp.status() if state.mcp else [])

    elif verb == "/hooks":
        ui.print_hooks(state.hooks, str(hooks.hooks_file()))

    elif verb == "/memory":
        if arg.lower() == "clear":
            everything = len(parts) > 2 and parts[2].lower() == "all"
            try:
                n = memory.clear_long_term(None if everything else str(state.workdir))
            except (OSError, ValueError) as e:
                ui.print_error(f"The long-term memory could not be cleared: {e}")
            else:
                state.memory_context = ""
                scope = "all projects" if everything else "this project"
                ui.print_success(f"Long-term memory cleared ({n} entries, {scope}).")
        elif state.memory_context:
            ui.print_panel(state.memory_context, "Memory for this project")
        else:
            ui.print_info("No memory for this project yet.")

    elif verb == "/history":
        try:
            sessions = memory.format_history_display(str(state.workdir), current=state.session["id"])
        except (OSError, ValueError) as e:
            ui.print_error(f"The sessions on record cannot be read: {e}")
        else:
            ui.print_history_table(sessions)

    elif verb == "/file":
        if not rest:
            ui.print_error("Usage: /file <path>")
        else:
            loaded = ui.load_file_content(rest)
            if loaded:
                content, ext, resolved = loaded
                ui.print_info(f"Sending {resolved} ({len(content):,} characters)")
                run_turn(ui.format_file_message(resolved, content, ext), state, events)

    elif verb == "/setup":
        run_setup(state)

    elif verb == "/config":
        ui.print_config_table(state.cfg)

    elif verb == "/model":
        if not arg:
            ui.print_info(f"Model: {state.cfg['model_id']} · /models lists what is available")
        else:
            state.set_option("model_id", arg)
            state.rebuild_client()
            ui.print_success(f"Model: {arg}")

    elif verb == "/models":
        try:
            with ui.status("Listing models..."):
                models = state.client.list_models()
        except (ClientError, BotoCoreError) as e:
            ui.print_error(_describe(e, state))
        else:
            needle = rest.lower()
            shown = [m for m in models if needle in f"{m['id']} {m['name']} {m['provider']}".lower()]
            ui.print_models_table(shown, state.cfg["model_id"])

    elif verb == "/tokens":
        if not arg:
            ui.print_info(f"Max output tokens: {state.cfg['max_tokens']}")
        else:
            try:
                n = int(arg)
                if n < 1:
                    raise ValueError
            except ValueError:
                ui.print_error("A positive number is required.")
            else:
                state.set_option("max_tokens", n)
                state.rebuild_client()
                ui.print_success(f"Max output tokens: {n}")

    else:
        state.commands = load_commands(state.workdir)
        command = state.commands.get(verb[1:])
        if command:
            run_turn(render_command(command, rest), state, events)
        else:
            ui.print_error(f"Unknown command: {verb}. Type /help for the list.")

    return True


def run_setup(state: AppState) -> None:
    """Pick AWS profile, region and model. Credentials themselves stay with AWS tooling."""
    ui.print_info(
        "TerminaLLM never stores credentials. It uses the AWS credential chain "
        "(SSO, profiles, environment variables, roles)."
    )
    ui.print_info(
        f"{PROFILE_IS_A_NAME} "
        + (profiles_found() or "No profile was found here: `aws configure --profile <name>` makes one.")
    )
    current = state.cfg
    saved = current.get("profile") or ""
    # Enter keeps what is saved, so going back to no profile needs an answer of its own: a dash,
    # unless the saved profile is itself called "-" (a space then does it, as it always did).
    dash_is_none = saved != "-"
    ui.before_question()
    try:
        profile = Prompt.ask(
            # As text, not as markup: a name is shown as it is, whatever signs it holds.
            Text(
                f"AWS profile (Enter keeps {saved}, {'-' if dash_is_none else 'a space'} for none: "
                "the default credential chain)" if saved
                else "AWS profile (Enter for none: the default credential chain)"
            ),
            default=saved, show_default=False, console=ui.console,
        ).strip()
        if profile == "-" and dash_is_none:
            profile = ""
        region = Prompt.ask(
            "AWS region", default=current.get("region") or DEFAULT_CONFIG["region"], console=ui.console,
        ).strip()
        model = Prompt.ask(
            "Bedrock model or inference profile ID",
            default=current.get("model_id") or DEFAULT_CONFIG["model_id"], console=ui.console,
        ).strip()
    except (KeyboardInterrupt, EOFError):
        ui.console.print()  # the line of the question ends here
        ui.print_info("Nothing changed.")
        return
    state.set_options({
        "profile": profile or None,
        "region": region or DEFAULT_CONFIG["region"],
        "model_id": model or DEFAULT_CONFIG["model_id"],
    })
    state.rebuild_client()
    report_credentials(state)


def report_credentials(state: AppState) -> bool:
    ok, msg = state.client.check_credentials()
    if ok:
        ui.print_success(f"AWS credentials: {msg} · model: {state.cfg['model_id']}")
    else:
        ui.print_warning(msg)
    return ok


# ── Interactive mode ─────────────────────────────────────────────────────────

def make_completer(state: AppState) -> ui.InputCompleter:
    cache: dict = {"at": 0.0, "files": []}

    def commands() -> dict[str, str]:
        custom = {f"/{c.name}": c.description for c in state.commands.values()}
        return {**custom, **ui.BUILTIN_COMMANDS}

    def files() -> list[str]:
        if time.monotonic() - cache["at"] > 5:  # the project changes while we work
            try:
                cache["files"] = state.toolbox.list_files()
            except OSError:
                cache["files"] = []
            cache["at"] = time.monotonic()
        return cache["files"]

    return ui.InputCompleter(commands, state.skills.names, files)


def status_bar(state: AppState) -> str:
    cost, _ = pricing.session_cost(state.agent.usage_by_model, state.prices)
    return ui.status_bar_text(
        state.client.model_id, state.agent.context_tokens,
        int(state.cfg.get("compact_threshold") or 0), cost,
        state.permissions.plan_mode, state.tools_enabled,
        messages=len(state.agent.messages) if state.just_continued else 0,
    )


def ended_normally(result: Optional[TurnResult]) -> bool:
    """The answer came to its end by itself, with something said: no failure, no
    interruption, nothing cut or withheld. A turn stopped at the step limit ends
    on a tool call, not on an answer."""
    return result is not None and result.stop_reason in ("end_turn", "stop_sequence") and bool(result.text.strip())


def run_turn(text: str, state: AppState, events: AgentEvents) -> None:
    ui.console.print()
    text, attached, images = state.toolbox.expand_mentions(text)
    for path in attached:
        ui.print_info(f"Attached {path}")
    ui.console.print(Text(f"● {state.cfg['model_id']}", style="bold cyan"))  # as text: a name is shown as it is
    result = send(text, state, events, attachments=images)
    state.ended_well = ended_normally(result)
    if result is not None:
        price = state.prices.get(state.client.model_id)
        ui.print_usage(result.usage, cost=pricing.cost(result.usage, price) if price else None)
    elif state.agent.turn.model_calls and not state.interrupted:
        ui.print_info("What was done before that is kept: send another message to let it continue.")
    elif not state.interrupted:
        ui.print_info("Your message got no answer and is not kept: send it again (the up-arrow key brings it back).")
    ui.console.print()


def run_interactive(
    saved_cfg: dict, overrides: dict, resume: bool, plan: bool = False, pick: bool = False,
) -> int:
    """`resume` continues the last conversation of the folder; `pick` shows the saved ones and asks which.
    Ctrl+C pressed before the first input line ends the command: there is no turn
    to interrupt yet and nothing to save. Three places of the start-up take it
    themselves, and the start goes on: the question about a server proposed by
    the project (a no for that server), the wait for a server that is slow to
    start (that server is given up) and the list of `--resume` (none is chosen)."""
    state: Optional[AppState] = None
    try:
        permissions = Permissions(
            prompt=ui.ask_permission, store=PermissionStore(Path.cwd()), on_not_saved=ui.print_rule_not_saved,
        )
        state = AppState(saved_cfg, overrides, Path.cwd(), permissions, resume=resume and not pick, plan=plan)
        state.recording = True
        state.agent.may_go_on = lambda result: may_go_on(state, result)
        state.toolbox.on_todos = ui.print_todos
        state.sub_events = ui.SubagentEvents()
        events = ui.TerminalEvents()
        state.on_mcp_login = ui.print_mcp_login

        ui.print_banner()
        for problem in damage_report(state.memory_enabled):
            ui.print_warning(problem)
        for note in state.start_mcp():
            ui.print_warning(note)
        if state.mcp:
            ui.print_info(f"MCP tools available: {len(state.mcp.tools())}  (/mcp for details)")
        if state.hooks:
            ui.print_info(f"Hooks active: {len(state.hooks)}  (/hooks for details)")
        ui.print_info(f"Working directory: {state.workdir}")
        for label, _ in state.instructions:
            ui.print_info(f"Loaded {label}")
        custom = [s.name for s in state.skills.all() if s.source != "builtin"]
        if custom:
            ui.print_info(f"Skills from your files: {', '.join(custom)}")
        if state.current_skill:
            ui.print_info(f"Active skill: {state.current_skill.icon} {state.current_skill.name}")
        if pick:
            resume_command(state)
        elif resume:
            if state.resumed:
                ui.print_success(f"Continuing the last conversation ({ui.count_messages(state.resumed)}).")
            else:
                ui.print_info("No earlier conversation to continue in this folder.")
        report_credentials(state)
        ui.print_info("Type /help for commands, or start writing.")
        ui.print_rule()

        # What is typed at the prompt is kept for later sessions only where memory is enabled.
        prompt_session = ui.get_prompt_session(make_completer(state), remember=state.memory_enabled)
    except KeyboardInterrupt:
        ui.print_interrupted("Interrupted before the first input line: no session was started.")
        if state is not None:
            state.close_mcp()  # the servers that were started are ended with the command: a few seconds at most
        return INTERRUPTED
    try:
        while True:
            try:
                # What was typed while the tool was busy: one plain line is sent, anything else waits for Enter.
                typed, send_now, why = ui.typed_ahead.collect(may_send=state.ended_well)
                state.ended_well = True  # a command leaves it so; a turn says how it ended
                ui.print_typed_ahead(why)
                user_input = prompt_session.prompt(
                    ui.get_prompt_text(state.skill_name, state.permissions.plan_mode),
                    bottom_toolbar=lambda: status_bar(state),
                    default=typed, accept_default=send_now,
                )
            except KeyboardInterrupt:
                ui.typed_ahead.forget()  # what was typed ahead and still waited goes with the line
                ui.print_warning("Ctrl+C: type /exit (or Ctrl+D) to quit.")
                continue
            except EOFError:
                break

            user_input = ui.typed_ahead.first_line(user_input).strip()
            if not user_input:
                continue
            try:
                if user_input == "/paste":
                    pasted = ui.read_multiline_input(prompt_session)
                    if pasted.strip():
                        run_turn(pasted, state, events)
                elif user_input.startswith("/"):
                    if not handle_command(user_input, state, events):
                        break
                else:
                    run_turn(user_input, state, events)
            except Exception as e:  # noqa: BLE001 - a command that fails, or what goes round a turn, ends no session
                state.ended_well = False
                ui.print_error(_describe(e, state))
    finally:
        if state.unsaved:
            state.checkpoint()  # a save is owed to the conversation on screen: the last occasion
        if not state.memory_enabled:
            pass  # nothing is kept of a session
        elif not (state.said_here or state.left):
            # Nothing was said: the session leaves no record. The conversation on screen is on
            # disk as it is here, unless the save owed to it failed (said just above).
            left = state._put_on_record()  # a record that /clear could not remove goes now: the last occasion
            if left is not None:
                ui.print_warning(f"What was said before /clear is still on record, and could not be removed: {left}")
            if state.agent.messages and not state.unsaved:
                ui.print_rule()
                ui.print_info(
                    "Nothing was said in this conversation: nothing new to save. Continue it later with: "
                    "terminallm --continue (or --resume to choose among the conversations of this folder)"
                )
        else:
            ui.print_rule()
            ui.print_info("Saving session...")
            try:
                warning = state.save_session(summarize=True)
            except KeyboardInterrupt:
                warning = state.save_session(summarize=False) or "Summary skipped."
            if warning:
                ui.print_warning(warning)
            # What could not be saved was said just above: the record of the session, or the conversation,
            # which --continue would then not find as it was left.
            saved = "The conversation is saved." if state.unrecorded else "Session saved."
            if not state.unsaved:
                ui.print_success(
                    f"{saved} Continue it later with: terminallm --continue "
                    "(or --resume to choose among the conversations of this folder)"
                )
            elif not state.unrecorded:
                ui.print_success(saved)
    return 0


# ── Non-interactive mode ─────────────────────────────────────────────────────

class PrintEvents(AgentEvents):
    """Answer text on stdout, tool activity on stderr."""

    def __init__(self, prefix: str = "[tool] ", show_text: bool = True) -> None:
        self._text = ""
        self.prefix = prefix
        self.show_text = show_text

    def on_compact(self, tokens_before: int, done: bool, reason: str = "") -> None:
        ui.print_info(self._who() + ui.compact_note(tokens_before, done, reason))

    def on_try_again(self, reason: str, wait: float, tried: int, tries: int) -> None:
        self._text = ""  # what came of a broken answer does not go to stdout: the whole one is asked for
        ui.print_warning(self._who() + ui.try_again_note(reason, wait, tried, tries))

    def _who(self) -> str:
        return self.prefix if self.prefix != "[tool] " else ""  # only a sub-agent needs naming

    def on_stream_start(self) -> None:
        self._text = ""

    def on_text(self, chunk: str) -> None:
        self._text += chunk

    def on_stream_end(self) -> None:
        shown = visible_text(self._text).strip()
        # Nor does what came of an answer that an error stops for good: that error passes here, on its way out.
        if self.show_text and shown and not isinstance(sys.exception(), Exception):
            print(shown, flush=True)
        self._text = ""

    def on_tool_call(self, name: str, tool_input: dict) -> None:
        if name == "update_todos":
            for todo in tool_input.get("todos") or []:
                if isinstance(todo, dict):
                    print(f"[todo] {todo.get('status', '?')}: {todo.get('content', '')}", file=sys.stderr, flush=True)
            return
        print(f"{self.prefix}{name} {ui._tool_summary(tool_input)}".rstrip(), file=sys.stderr, flush=True)

    def on_tool_result(self, name: str, result: str, is_error: bool) -> None:
        if is_error:
            first = result.splitlines()[0] if result else "error"
            print(f"{self.prefix}{first}", file=sys.stderr, flush=True)


class JsonEvents(PrintEvents):
    """For --json: nothing on stdout until the end; remembers the tools that were called."""

    def __init__(self) -> None:
        super().__init__(show_text=False)
        self.tools: list[dict] = []

    def on_tool_call(self, name: str, tool_input: dict) -> None:
        super().on_tool_call(name, tool_input)
        self.tools.append({"name": name, "error": False})

    def on_tool_result(self, name: str, result: str, is_error: bool) -> None:
        super().on_tool_result(name, result, is_error)
        if self.tools and self.tools[-1]["name"] == name:
            self.tools[-1]["error"] = is_error


def json_report(state: Optional[AppState], result: Optional[TurnResult], tools: list[dict], error: str) -> str:
    """The one object written on stdout by --print --json."""
    usage = result.usage if result is not None else {}
    price = state.prices.get(state.client.model_id) if state is not None else None
    if result is not None and result.hit_turn_limit:
        error = f"Stopped after {state.agent.max_turns} model calls (max_turns)."
    return json.dumps({
        "ok": result is not None and not result.hit_turn_limit,
        "result": result.text.strip() if result is not None else "",
        "error": error or None,
        "model": state.client.model_id if state is not None else None,
        "stop_reason": result.stop_reason if result is not None else None,
        "model_calls": result.model_calls if result is not None else 0,
        "usage": {
            "input_tokens": int(usage.get("inputTokens", 0) or 0),
            "output_tokens": int(usage.get("outputTokens", 0) or 0),
            "cache_read_tokens": int(usage.get("cacheReadInputTokens", 0) or 0),
            "cache_write_tokens": int(usage.get("cacheWriteInputTokens", 0) or 0),
        },
        "cost_usd": round(pricing.cost(usage, price), 6) if price and result is not None else None,
        "tools": tools,
    }, ensure_ascii=False)


_report_written = False  # the JSON object of this run is on stdout: it is never written twice


def write_report(report: str) -> None:
    """The one object of a --json run. Marked as written before it is: Ctrl+C that falls while it
    is written, or right after, does not add a second one (main)."""
    global _report_written
    _report_written = True
    try:
        report.encode(getattr(sys.stdout, "encoding", None) or "utf-8")  # there may be no stdout at all
    except UnicodeEncodeError:
        report = json.dumps(json.loads(report))  # JSON has a way to write what this output cannot: nothing is lost
    print(report, flush=True)


def run_print(
    prompt: str, saved_cfg: dict, overrides: dict, auto_approve: bool, resume: bool, plan: bool = False,
    as_json: bool = False, client: Optional[BedrockClient] = None,
) -> int:
    ui.set_console(Console(stderr=True))
    if not prompt.strip():
        ui.print_error("Empty prompt.")
        if as_json:
            write_report(json_report(None, None, [], "Empty prompt."))
        return 2
    # Rules saved for this project still apply; anything else is refused without --yes.
    permissions = Permissions(mode="auto" if auto_approve else "deny", store=PermissionStore(Path.cwd()))
    # A one-off prompt only touches the saved conversation when asked to continue it.
    state = AppState(
        saved_cfg, overrides, Path.cwd(), permissions, resume=resume, persist_resume=resume, plan=plan,
    )
    if client is not None:
        state.client = state.agent.client = client
    state.sub_events = PrintEvents(prefix="[subagent] ", show_text=False)
    for problem in damage_report(state.memory_enabled):
        ui.print_warning(problem)
    for note in state.start_mcp():
        ui.print_warning(note)
    prompt, _, images = state.toolbox.expand_mentions(prompt)
    events = JsonEvents() if as_json else PrintEvents()
    try:
        result = send(prompt, state, events, attachments=images)
    finally:
        state.close_mcp()
    if as_json:
        write_report(json_report(state, result, events.tools, state.last_error))
    if state.interrupted:
        return INTERRUPTED  # Ctrl+C during the request: the same code as Ctrl+C anywhere else in the command
    return 0 if result is not None and not result.hit_turn_limit else 1


def run_doctor(cfg: dict, workdir: Path, client: Optional[BedrockClient] = None) -> int:
    """Show every check as it completes. Returns 1 when something essential fails."""
    from . import doctor

    ui.print_info(
        f"TerminaLLM {__version__} · checking your set-up. "
        "The model checks send three small requests."
    )
    checks = []
    steps = doctor.run(cfg, workdir, client or BedrockClient(cfg))
    while True:
        with ui.status("Checking..."):
            check = next(steps, None)
        if check is None:
            break
        checks.append(check)
        ui.print_check(check)
    ui.print_doctor_summary(checks)
    return 1 if doctor.failed(checks) else 0


def run_update(fetch=None) -> int:
    """Say whether PyPI has a newer version, and how to get it. Nothing is
    installed. Returns 1 when PyPI could not be asked, and the code of an
    interruption when Ctrl+C ended the asking."""
    from . import update

    try:
        with ui.status("Asking pypi.org for the latest version..."):
            report = update.check(fetch)
    except update.UpdateError as e:
        ui.print_error(f"Could not ask pypi.org for the latest version: {e}. You have TerminaLLM {__version__}.")
        return 1
    except KeyboardInterrupt:
        ui.print_warning("Cancelled.")
        return INTERRUPTED
    ui.print_update(report)
    return 0


# ── Entry point ──────────────────────────────────────────────────────────────

INTERRUPTED = 130  # the exit status a shell gives for a command ended by Ctrl+C


def main(argv: Optional[list[str]] = None) -> int:
    """The command, once it is loaded (`__main__.py` loads it). Ctrl+C that nothing
    else took ends it here with one line and the status of an interruption. With
    --json the object of an interruption is written unless the run already wrote
    its own: there is never a second one."""
    global _report_written
    _report_written = False
    args = None
    try:
        for stream in (sys.stdout, sys.stderr):
            # A character that the terminal, or the file the output goes to, cannot take is shown as "?": the
            # command does not end for it. What Python sets by itself for stdout raises there: "strict", or
            # "surrogateescape" (on Windows; elsewhere in a C or C.UTF-8 locale, or with PYTHONUTF8=1). Any other
            # way is kept: "backslashreplace", which Python sets for stderr, or one that was chosen for stdout
            # (PYTHONIOENCODING=utf-8:backslashreplace, for instance).
            if getattr(stream, "errors", None) in ("strict", "surrogateescape") and hasattr(stream, "reconfigure"):
                try:
                    stream.reconfigure(errors="replace")
                except (OSError, ValueError):
                    pass  # closed, or read from, by the program that calls this function: left as it is
        args = parse_args(argv)
        return dispatch(args)
    except KeyboardInterrupt:
        if args is None:
            # The arguments are not read yet: the mode is not known and nothing was started, as while
            # the command loads. The same line, on stderr, and no JSON object.
            ui.set_console(Console(stderr=True))
            ui.print_interrupted("Interrupted while TerminaLLM was loading: nothing was started.")
            return INTERRUPTED
        # The mode is read here, from the arguments: a key can fall right after they are read.
        printing = args.prompt is not None
        as_json = printing and bool(args.as_json)
        if printing:
            # As for any failure in print mode: the reason on stderr, and the JSON object when asked for.
            ui.set_console(Console(stderr=True))
        ui.print_interrupted("Interrupted.")
        if as_json and not _report_written:
            write_report(json_report(None, None, [], "Interrupted."))
        return INTERRUPTED


def refuse(args: argparse.Namespace, reason: str) -> int:
    """A command that is not run: the reason, and the exit code 2. In print mode the
    reason goes to stderr, with the JSON object on stdout when it was asked for."""
    if args.prompt is not None:
        ui.set_console(Console(stderr=True))
    ui.print_error(reason)
    if args.prompt is not None and args.as_json:
        write_report(json_report(None, None, [], reason))
    return 2


def dispatch(args: argparse.Namespace) -> int:
    if closed_to_us():
        return refuse(args, (
            f"Your account cannot read what is kept in the settings folder {config_dir()}: the folder, or something "
            "in it, belongs to another account or had its permissions changed. Name a folder of your own with "
            "TERMINALLM_HOME, or give this one back to your account, with all that is in it."
        ))
    keep_private()  # what an older version left in the settings folder with ordinary modes is its owner's only
    saved_cfg = load_config()
    overrides: dict = {}
    if args.model:
        overrides["model_id"] = args.model
    if args.profile:
        overrides["profile"] = args.profile
    if args.region:
        overrides["region"] = args.region
    if args.no_tools:
        overrides["tools_enabled"] = False

    try:
        if args.command == "doctor":
            return run_doctor({**saved_cfg, **overrides}, Path.cwd())
        if args.command == "update":
            return run_update()
        if args.prompt is not None:
            if args.pick:
                return refuse(args, "--resume asks which conversation to continue: with --print, use --continue.")
            return run_print(
                args.prompt, saved_cfg, overrides, args.yes, args.resume, args.plan, args.as_json,
            )
        if args.as_json:
            ui.print_error("--json goes with --print.")
            return 2
        return run_interactive(saved_cfg, overrides, args.resume, args.plan, args.pick)
    except hooks.HookConfigError as e:
        # A guard that cannot be read is never skipped: nothing runs until it is fixed.
        return refuse(args, f"{str(e).rstrip('.')}. Fix or remove it, then start again.")


if __name__ == "__main__":
    sys.exit(main())
