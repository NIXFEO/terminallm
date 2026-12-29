"""The agent loop: send the conversation, run requested tools, repeat.

The conversation is kept as native Converse messages, so tool calls and their
results stay in context from one user message to the next.

Invariant: whenever send() returns or raises, `messages` is a valid Converse
history (every toolUse has its toolResult). It may end with a user message
(after an interruption or the turn limit); the next send() merges into it.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from itertools import count
from typing import Callable, Optional

from botocore.exceptions import BotoCoreError, ClientError

from .bedrock import BedrockClient, BrokenAnswer, ModelResponse, describe_error, passing, visible_text

EMPTY_RESPONSE = "(empty response)"
INTERRUPTED = "Interrupted by the user before this tool ran."
# Cached prompt tokens are reported apart from inputTokens by Bedrock.
USAGE_KEYS = ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheWriteInputTokens")

COMPACT_PREFIX = (
    "[The earlier part of this conversation was compacted to save context. "
    "Summary of what happened so far:]\n\n"
)
COMPACT_RESUME = (
    "\n\n[You were in the middle of this work when the conversation was compacted. "
    "Continue from where it stopped; do not start over or repeat steps already done.]"
)
COMPACT_SYSTEM = (
    "You compress a conversation between a user and an AI coding assistant so the "
    "assistant can continue the work without the original messages."
)
COMPACT_PROMPT = (
    "Write a summary of the conversation below that lets the work continue. Include: "
    "the user's goals and explicit instructions; decisions made; files read, created or "
    "changed, with the important details of each change; commands run and their outcome; "
    "errors met and how they were resolved; and what remains to be done, with the user's "
    "most recent request stated precisely. Keep exact names, paths and values. "
    "Do not invent anything. Reply with the summary only.\n\n<conversation>\n"
)

# Output limits tried for the summary, in order. Models that think before they
# answer spend part of the limit on that: a small limit can be used up before
# the first word of the summary. The second value is tried when that happens.
SUMMARY_MAX_TOKENS = (6_000, 16_000)
SUMMARY_MAX_TOKENS_SMALL = 2_500  # for models whose own output limit is below the first value

# Seconds waited before each new try, when an answer broke off, or when Bedrock can no longer be
# reached or does not answer now. With the tries the AWS library makes each time, what is over
# within a minute or so does not stop the work.
RETRY_WAITS = (2, 10, 30)

Dispatch = Callable[[str, dict], "tuple[str, bool]"]


class CompactError(Exception):
    """The model was asked for a summary and gave none."""


class AgentEvents:
    """Override what you need; every hook is optional."""

    def on_stream_start(self) -> None: ...
    def on_text(self, chunk: str) -> None: ...
    def on_stream_end(self) -> None: ...
    def on_tool_call(self, name: str, tool_input: dict) -> None: ...
    def on_tool_result(self, name: str, result: str, is_error: bool) -> None: ...
    def on_compact(self, tokens_before: int, done: bool, reason: str = "") -> None: ...

    def on_try_again(self, reason: str, wait: float, tried: int, tries: int) -> None:
        """An answer broke off, or Bedrock gave none for now: the same request is sent again in
        `wait` seconds. Called before on_stream_end: what came of that answer is not part of
        the conversation."""


@dataclass
class TurnResult:
    text: str = ""
    stop_reason: str = ""
    usage: dict = field(default_factory=lambda: {"inputTokens": 0, "outputTokens": 0})
    model_calls: int = 0
    hit_turn_limit: bool = False
    # What happened on the way, for the log of the turns.
    tries_again: int = 0
    again_after: str = ""  # the kind of error the last of these tries came after
    went_on: int = 0  # times the user let it go on at the limit of model calls
    compactions: int = 0


class Agent:
    def __init__(
        self,
        client: BedrockClient,
        tool_specs: Optional[list[dict]] = None,
        dispatch: Optional[Dispatch] = None,
        max_turns: int = 50,
        streaming: bool = True,
    ):
        self.client = client
        self.tool_specs = tool_specs
        self.dispatch = dispatch
        self.max_turns = max(1, int(max_turns))
        self.streaming = streaming
        self.messages: list[dict] = []
        self.total_usage = {"inputTokens": 0, "outputTokens": 0}
        self.usage_by_model: dict[str, dict] = {}  # the same tokens, per model ID, for costs
        self.context_tokens = 0  # size of the conversation at the last model call
        # Context tokens above which the conversation is compacted between two
        # model calls of the same turn; 0 = never.
        self.compact_threshold = 0
        self._compact_failed = False  # a compaction failed during the current turn
        # Asked when a message has used up its model calls and the work is not finished: True
        # gives it as many again. Without it, the turn stops there.
        self.may_go_on: Optional[Callable[[TurnResult], bool]] = None
        self.turn = TurnResult()  # the turn in progress, or the last one, whether or not it failed
        self.within_a_turn = False  # a sub-agent: its first request is in the middle of the work already

    def clear(self) -> None:
        self.messages.clear()
        self.context_tokens = 0

    # ── Compaction ───────────────────────────────────────────────────────────

    def compact(self, focus: str = "", mid_turn: bool = False, turn_usage: Optional[dict] = None) -> bool:
        """Replace the conversation with a model-written summary.
        Returns False when there is nothing worth compacting, and raises
        CompactError when the model gives no summary. The tokens of the
        summary calls are counted in the session's usage (and in `turn_usage`
        when given)."""
        if len(self.messages) < 2:
            return False
        prompt = COMPACT_PROMPT + render_conversation(self.messages) + "\n</conversation>"
        if focus:
            prompt += f"\n\nPay particular attention to: {focus}"
        summary = self._summarise(prompt, turn_usage)
        if mid_turn:
            summary += COMPACT_RESUME
        self.messages[:] = [{"role": "user", "content": [{"text": COMPACT_PREFIX + summary}]}]
        self.context_tokens = 0
        return True

    def _summarise(self, prompt: str, turn_usage: Optional[dict]) -> str:
        request = [{"role": "user", "content": [{"text": prompt}]}]
        stop_reason = ""
        for attempt, limit in enumerate(SUMMARY_MAX_TOKENS):
            try:
                resp = self.client.converse(request, system=COMPACT_SYSTEM, max_tokens=limit)
            except ClientError as e:
                message = (e.response.get("Error", {}).get("Message") or "").lower()
                if attempt or not ("max" in message and "token" in message):
                    raise
                # The model's own output limit is lower than what was asked.
                resp = self.client.converse(request, system=COMPACT_SYSTEM, max_tokens=SUMMARY_MAX_TOKENS_SMALL)
            self._count(resp.usage, turn_usage)
            summary = visible_text(resp.text).strip()
            stop_reason = resp.stop_reason
            if summary or stop_reason != "max_tokens":
                break
        if not summary:
            why = " (it used up its output limit before writing it)" if stop_reason == "max_tokens" else ""
            raise CompactError(f"The model returned no summary{why}.")
        return summary

    def _count(self, usage: dict, turn_usage: Optional[dict] = None) -> None:
        for key in USAGE_KEYS:
            n = int(usage.get(key, 0) or 0)
            for target in (self.total_usage, turn_usage):
                if target is not None and (n or key in target):
                    target[key] = target.get(key, 0) + n
            if n:
                per_model = self.usage_by_model.setdefault(getattr(self.client, "model_id", ""), {})
                per_model[key] = per_model.get(key, 0) + n

    def _compact_if_large(self, events: AgentEvents, result: TurnResult) -> bool:
        """Between two model calls of a turn. A failure leaves the conversation as it
        was, and is not tried again during the turn: every try is a large request."""
        if not self.compact_threshold or self.context_tokens <= self.compact_threshold:
            return False
        if self._compact_failed:
            return False
        before = self.context_tokens
        done, reason = False, ""
        try:
            done = self.compact(mid_turn=True, turn_usage=result.usage)
        except (ClientError, BotoCoreError) as e:
            reason = describe_error(
                e, getattr(self.client, "model_id", ""), getattr(self.client, "region", "") or "",
                getattr(self.client, "profile", "") or "",
            )
        except Exception as e:  # noqa: BLE001 - the turn goes on with the full conversation
            reason = str(e)
        self._compact_failed = not done
        result.compactions += done
        events.on_compact(before, done, reason)
        return done

    # ── One user message → final answer ──────────────────────────────────────

    def send(
        self,
        user_text: str,
        system: str = "",
        events: Optional[AgentEvents] = None,
        use_tools: bool = True,
        attachments: Optional[list[dict]] = None,
    ) -> TurnResult:
        """`attachments` are extra content blocks (images) sent with the text."""
        events = events or AgentEvents()
        tools_on = bool(use_tools and self.tool_specs and self.dispatch)
        restore = self._append_user(user_text, attachments or [])
        self._compact_failed = False
        result = self.turn = TurnResult()
        try:
            self._loop(system, events, tools_on, result)
        except BaseException:
            # Nothing came back from the model: undo the user message so the
            # user can simply retry. Otherwise keep the (valid) partial turn.
            if result.model_calls == 0:
                restore()
            raise
        return result

    def _append_user(self, text: str, attachments: list[dict]) -> Callable[[], None]:
        blocks = [*attachments, {"text": text}]
        if self.messages and self.messages[-1]["role"] == "user":
            last = self.messages[-1]
            previous = copy.copy(last["content"])
            last["content"] = previous + blocks

            def restore() -> None:
                last["content"] = previous
        else:
            length = len(self.messages)
            self.messages.append({"role": "user", "content": blocks})

            def restore() -> None:
                del self.messages[length:]

        return restore

    def _loop(self, system: str, events: AgentEvents, tools_on: bool, result: TurnResult) -> None:
        specs = self.tool_specs if tools_on else None
        texts: list[str] = []

        compacted_at = -2
        allowed = self.max_turns
        for step in count():
            if step == allowed:
                if not (self.may_go_on and self.may_go_on(result)):
                    break
                result.went_on += 1
                allowed += self.max_turns
            # Not twice in a row: if a summary alone is over the threshold, compacting again cannot help.
            if step and step - compacted_at > 1 and self._compact_if_large(events, result):
                compacted_at = step
            resp = self._ask(system, specs, events, result)

            result.model_calls += 1
            result.stop_reason = resp.stop_reason
            if resp.usage:  # missing when the connection was cut right behind the answer: the size known before stays
                self.context_tokens = sum(int(resp.usage.get(k, 0) or 0) for k in USAGE_KEYS)
            self._count(resp.usage, result.usage)

            content = list(resp.content)
            tool_uses = [b["toolUse"] for b in content if "toolUse" in b]
            if not tools_on or resp.stop_reason != "tool_use":
                # e.g. cut off by max_tokens mid tool call: never keep a
                # toolUse that will not get a toolResult.
                content = [b for b in content if "toolUse" not in b]
                tool_uses = []
            if not any("text" in b or "toolUse" in b for b in content):
                content.append({"text": EMPTY_RESPONSE})
            else:
                shown = (visible_text(b["text"]) for b in content if "text" in b)
                texts.extend(t for t in shown if t.strip())
                result.text = "\n\n".join(texts)

            self.messages.append({"role": "assistant", "content": content})

            if not tool_uses:
                return
            self._run_tools(tool_uses, events)

        result.hit_turn_limit = True

    def _ask(
        self, system: str, specs: Optional[list[dict]], events: AgentEvents, result: TurnResult,
    ) -> ModelResponse:
        """One answer of the model. When it breaks off, the same request is sent again: nothing
        of a broken answer is kept, so the conversation is what it was. The same goes when
        Bedrock can no longer be reached or does not answer now, in the middle of the work. At
        the first request of a message, the user has just typed it and is told at once: the
        settings may be what is wrong. After the last try, the error is raised.
        When nothing came any more, it is asked again once only: that wait was long already, and
        a model that needs longer would need it each time."""
        tries, silences = len(RETRY_WAITS), 0
        for tried in count(1):
            events.on_stream_start()
            try:
                if self.streaming:
                    return self.client.converse_stream(self.messages, system, specs, on_text=events.on_text)
                resp = self.client.converse(self.messages, system, specs)
                if resp.text:
                    events.on_text(resp.text)
                return resp
            except (BotoCoreError, ClientError) as e:
                broke_off = isinstance(e, BrokenAnswer)
                silences += broke_off and e.silent
                at_work = broke_off or tried > 1 or result.model_calls > 0 or self.within_a_turn
                why = passing(e) if at_work and tried <= tries and silences < 2 else None
                if why is None:
                    raise
                reason, result.again_after = why
                result.tries_again += 1
                wait = RETRY_WAITS[tried - 1]
                events.on_try_again(reason, wait, tried, tries)
            finally:
                events.on_stream_end()
            time.sleep(wait)

    def _run_tools(self, tool_uses: list[dict], events: AgentEvents) -> None:
        results: list[dict] = []
        try:
            for tu in tool_uses:
                name, tool_input = tu.get("name", ""), tu.get("input") or {}
                events.on_tool_call(name, tool_input)
                text, is_error = self.dispatch(name, tool_input)  # type: ignore[misc]
                events.on_tool_result(name, text, is_error)
                results.append(_tool_result(tu["toolUseId"], text))
        finally:
            # On interruption, answer the remaining calls so history stays valid.
            for tu in tool_uses[len(results):]:
                results.append(_tool_result(tu["toolUseId"], INTERRUPTED))
            self.messages.append({"role": "user", "content": results})


def _tool_result(tool_use_id: str, text: str) -> dict:
    # No "status" field: Bedrock only accepts it for some model families.
    # Failures are reported in the text itself ("Error: ...").
    return {"toolResult": {"toolUseId": tool_use_id, "content": [{"text": text or "(no output)"}]}}


def render_conversation(messages: list[dict], per_block: int = 2_000, total: int = 150_000) -> str:
    """Plain-text rendering of a conversation for summarising. Long tool
    calls and results are shortened; if it is still too long, the oldest
    part is dropped."""

    def clip(text: str) -> str:
        if len(text) <= per_block:
            return text
        return text[:per_block] + f"... [{len(text) - per_block} more characters]"

    lines: list[str] = []
    for m in messages:
        role = str(m.get("role", "?")).upper()
        for block in m.get("content", []):
            if "text" in block:
                lines.append(f"{role}: {block['text']}")
            elif "toolUse" in block:
                tu = block["toolUse"]
                args = clip(json.dumps(tu.get("input"), ensure_ascii=False))
                lines.append(f"{role} called tool {tu.get('name')}: {args}")
            elif "toolResult" in block:
                text = " ".join(c.get("text", "") for c in block["toolResult"].get("content", []))
                lines.append(f"TOOL RESULT: {clip(text)}")
            elif "image" in block:
                lines.append(f"{role}: [attached an image]")
    rendered = "\n".join(lines)
    if len(rendered) > total:
        rendered = "[earlier part omitted]\n" + rendered[-total:]
    return rendered
