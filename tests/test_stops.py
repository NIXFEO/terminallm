"""What stops the work before its end: an answer that breaks off, the limit of model calls, an
error nobody expected. The session goes on, the user is told why, and the log of the turns says it."""
import contextlib
import io
import itertools
import json
import os
import re
import socket
import struct
import sys
import threading
import types
import zlib
from datetime import datetime, timedelta

import boto3
import pytest
import urllib3
from botocore.config import Config
from botocore.eventstream import ChecksumMismatch
from botocore.exceptions import (
    ClientError,
    ConnectionClosedError,
    ConnectTimeoutError,
    EndpointConnectionError,
    EventStreamError,
    ProxyConnectionError,
    ReadTimeoutError,
    SSLError,
)
from rich.console import Console
from rich.prompt import Prompt

from terminallm import agent as agent_module
from terminallm import cli, config, doctor, memory, turnlog, ui
from terminallm.agent import Agent, AgentEvents
from terminallm.bedrock import READ_TIMEOUT, BedrockClient, BrokenAnswer, describe_error, rejects_cache_point
from terminallm.config import DEFAULT_CONFIG, config_dir
from terminallm.tools import ApprovalRequest

from .conftest import Broken, tool_use
from .test_agent import SPECS, assert_valid_history, echo
from .test_typed_ahead import InputLine

POSIX = pytest.mark.skipif(os.name != "posix", reason="Windows has no owner-only mode bits")
ANSWER = ([{"text": "Done."}], "end_turn")
SUMMARY = ([{"text": "A summary."}], "end_turn")
A_CALL = ([tool_use("echo", {"v": 1})], "tool_use")
HALF = [{"text": "Reading the fi"}]
HI = [{"role": "user", "content": [{"text": "hi"}]}]
UNREACHABLE = EndpointConnectionError(endpoint_url="https://bedrock-runtime.test")


def cut():
    return urllib3.exceptions.ProtocolError("Connection broken", ConnectionResetError(54, "Connection reset by peer"))


def silence():
    return urllib3.exceptions.ReadTimeoutError(None, None, "Read timed out.")


def given_up(code, message="made up"):
    return EventStreamError({"Error": {"Code": code, "Message": message}}, "ConverseStream")


def refused(code, status=400, message="made up"):
    return ClientError(
        {"Error": {"Code": code, "Message": message}, "ResponseMetadata": {"HTTPStatusCode": status}}, "ConverseStream",
    )


@pytest.fixture(autouse=True)
def what_is_printed(monkeypatch):
    monkeypatch.setattr(ui, "console", Console(file=io.StringIO(), width=300))


@pytest.fixture(autouse=True)
def waits(monkeypatch):
    """The seconds waited before each new try, which are not waited here."""
    waited = []
    monkeypatch.setattr(agent_module, "time", types.SimpleNamespace(sleep=waited.append))
    return waited


def shown() -> str:
    return ui.console.file.getvalue()


# ── An answer that breaks off ────────────────────────────────────────────────

@pytest.mark.parametrize("error, kind, reason", [
    (cut(), "ProtocolError", "the connection was cut (ProtocolError)"),
    (ConnectionResetError(54, "reset"), "ConnectionResetError", "the connection was cut (ConnectionResetError)"),
    (ChecksumMismatch(1, 2), "ChecksumMismatch", "the connection was cut (ChecksumMismatch)"),
    (silence(), "ReadTimeoutError", "nothing came for 5 minutes"),
    (None, "NoEnd", "the connection was closed"),
    (given_up("internalServerException"), "internalServerException",
     "Bedrock gave it up (internalServerException: made up)"),
    (given_up("modelStreamErrorException"), "modelStreamErrorException",
     "Bedrock gave it up (modelStreamErrorException: made up)"),
    (given_up("serviceUnavailableException"), "serviceUnavailableException",
     "Bedrock gave it up (serviceUnavailableException: made up)"),
    (given_up("throttlingException"), "throttlingException", "Bedrock gave it up (throttlingException: made up)"),
    # An error that the AWS library has no description of: it gives the name it was sent, or nothing.
    (given_up("InternalFailure"), "InternalFailure", "Bedrock gave it up (InternalFailure: made up)"),
    (given_up("", ""), "Unknown", "Bedrock gave it up (Unknown)"),
])
@pytest.mark.parametrize("content", [HALF, []])
def test_an_answer_that_stops_before_its_end_is_not_taken_for_a_whole_one(make_client, error, kind, reason, content):
    client, _ = make_client([Broken(content, error)])
    with pytest.raises(BrokenAnswer) as broken:
        client.converse_stream(HI)
    assert broken.value.kind == kind and broken.value.silent == (kind == "ReadTimeoutError")
    assert str(broken.value) == f"The answer of the model stopped before its end: {reason}"
    assert describe_error(broken.value) == f"{broken.value}. Try again in a moment."


def test_a_request_that_is_refused_once_the_answer_has_begun_is_an_ordinary_error(make_client):
    """Sent again, the same request would be refused again."""
    client, _ = make_client([Broken(HALF, given_up("validationException"))])
    with pytest.raises(EventStreamError) as raised:
        client.converse_stream(HI)
    # The words of the same error when it is the whole answer: its name then starts with a capital.
    assert describe_error(raised.value).startswith("Bedrock rejected the request: made up")


def raw(client, runtime, *events, error=None):
    def arriving():
        yield from events
        if error is not None:
            raise error

    runtime.converse_stream = lambda **request: {"stream": arriving()}
    return client.converse_stream(HI)


@pytest.mark.parametrize("error", [
    None, cut(), silence(), given_up("internalServerException"), given_up("validationException"),
])
def test_an_answer_cut_right_behind_its_end_is_whole(make_client, error):
    """Only the count of its tokens is missing, which comes last."""
    text = {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "Done."}}}
    answer = raw(*make_client([]), text, {"messageStop": {"stopReason": "end_turn"}}, error=error)
    assert (answer.text, answer.stop_reason, answer.usage) == ("Done.", "end_turn", {})


def test_an_answer_that_says_how_many_tokens_it_took_has_ended(make_client):
    """A model that would give no reason for the end is not asked again for ever."""
    text = {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "Done."}}}
    answer = raw(*make_client([]), text, {"metadata": {"usage": {"inputTokens": 3}}})
    assert (answer.text, answer.stop_reason, answer.usage) == ("Done.", "", {"inputTokens": 3})


@pytest.mark.parametrize("error", [OSError("the terminal is gone"), ValueError("a defect"), KeyboardInterrupt()])
def test_an_error_of_whoever_shows_the_answer_is_not_the_connections(make_client, error):
    def show(chunk):
        raise error

    client, _ = make_client([ANSWER])
    with pytest.raises(type(error)) as raised:
        client.converse_stream(HI, on_text=show)
    assert raised.value is error


@pytest.mark.parametrize("error, kind", [(cut(), "ProtocolError"), (silence(), "ReadTimeoutError")])
def test_a_refusal_that_breaks_off_while_its_text_is_read_is_a_broken_answer_too(make_client, error, kind):
    """The AWS library reads that text itself, and lets the errors of the library below it through."""
    client, _ = make_client([error])
    with pytest.raises(BrokenAnswer) as broken:
        client.converse_stream(HI)
    assert broken.value.kind == kind


@pytest.mark.parametrize("error", [
    None, given_up("modelStreamErrorException"), given_up("validationException"), KeyboardInterrupt(),
])
def test_the_connection_of_an_answer_that_is_not_whole_is_closed(make_client, error):
    """It would stay open during the waits, one more for each new try, and behind Ctrl+C."""
    class Stream:
        closed = 0

        def __iter__(self):
            return Broken(HALF, error).events()

        def close(self):
            self.closed += 1

    client, runtime = make_client([])
    stream = Stream()
    runtime.converse_stream = lambda **request: {"stream": stream}
    with pytest.raises(type(error) if isinstance(error, KeyboardInterrupt) else Exception):
        client.converse_stream(HI)
    assert stream.closed == 1


def test_an_answer_that_is_not_streamed_and_has_nothing_in_it_broke_off(make_client, waits):
    """Closed within its headers, it is no error for the AWS library."""
    client, runtime = make_client([ANSWER])
    whole, empty = runtime.converse, [{}, {}]
    runtime.converse = lambda **request: empty.pop() if empty else whole(**request)
    result = Agent(client, streaming=False).send("go")
    assert result.text == "Done." and (result.tries_again, result.again_after, waits) == (2, "NoEnd", [2, 10])


# A server of the test's own, on the loopback address, with the real AWS library in front of it.

def frame(kind, payload):
    """One event as Bedrock sends it."""
    def header(name, value):
        return bytes([len(name)]) + name.encode() + b"\x07" + struct.pack(">H", len(value)) + value.encode()

    headers = b"".join([
        header(":message-type", "exception" if kind.endswith("Exception") else "event"),
        header(":exception-type" if kind.endswith("Exception") else ":event-type", kind),
        header(":content-type", "application/json"),
    ])
    body = json.dumps(payload).encode()
    prelude = struct.pack(">II", 16 + len(headers) + len(body), len(headers))
    message = prelude + struct.pack(">I", zlib.crc32(prelude)) + headers + body
    return message + struct.pack(">I", zlib.crc32(message))


BEGINNING = frame("messageStart", {"role": "assistant"}) + frame(
    "contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "Reading the fi"}})
END = frame("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "le."}}) + frame(
    "contentBlockStop", {"contentBlockIndex": 0}) + frame("messageStop", {"stopReason": "end_turn"}) + frame(
    "metadata", {"usage": {"inputTokens": 7, "outputTokens": 3, "totalTokens": 10}, "metrics": {"latencyMs": 1}})


def chunk(data):
    return f"{len(data):x}\r\n".encode() + data + b"\r\n"


ALL_SAID = b"0\r\n\r\n"  # the end of the pieces: the answer of the server is whole
RESET, SILENCE = object(), object()


@pytest.fixture
def bedrock():
    """What gives a client that waits so many seconds for something to read, the answers to give it,
    one for each request, and the event it sets once it has read something. An answer is a list of
    pieces: bytes to send, SILENCE for nothing more until the test is over, RESET to reset the
    connection once what came before was read. The connection is closed behind the last one."""
    answers, was_read, over = [], threading.Event(), threading.Event()
    server = socket.create_server(("127.0.0.1", 0))

    def answer(connection):
        with connection, contextlib.suppress(OSError):  # the other side may have gone
            received = b""
            while not (length := re.search(rb"(?is)content-length: *(\d+).*?\r\n\r\n", received)) or (
                len(received) < length.end() + int(length[1])
            ):
                more = connection.recv(65536)
                if not more:
                    return
                received += more
            connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/vnd.amazon.eventstream\r\n"
                               b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n")
            for piece in answers.pop(0):
                if piece is SILENCE:
                    over.wait(60)
                elif piece is RESET:
                    was_read.wait(60)
                    connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                else:
                    connection.sendall(piece)

    def serve():
        while True:
            connection, _ = server.accept()
            if over.is_set():
                return connection.close()
            threading.Thread(target=answer, args=[connection], daemon=True).start()

    serving = threading.Thread(target=serve, daemon=True)
    serving.start()
    session = boto3.Session(aws_access_key_id="test", aws_secret_access_key="test", region_name="us-east-1")

    def connect(read_timeout):
        return BedrockClient({"model_id": "test.model"}, client=session.client(
            "bedrock-runtime", endpoint_url=f"http://127.0.0.1:{server.getsockname()[1]}",
            config=Config(retries={"max_attempts": 0}, read_timeout=read_timeout, proxies={}),
        ))

    yield connect, answers, was_read
    over.set()
    socket.create_connection(server.getsockname()).close()  # the server waits for a connection: it ends with this one
    serving.join(60)
    server.close()


@pytest.mark.parametrize("broken, kind", [
    ([chunk(BEGINNING)], ("ProtocolError", "InvalidChunkLength", "IncompleteRead")),  # closed in the middle
    ([chunk(BEGINNING), RESET], ("ProtocolError",)),
    ([chunk(BEGINNING), SILENCE], ("ReadTimeoutError",)),
    ([chunk(BEGINNING), ALL_SAID], ("NoEnd",)),  # closed as if that was the whole answer
    ([chunk(BEGINNING + END[:40]), ALL_SAID], ("NoEnd",)),  # in the middle of an event
    ([chunk(BEGINNING + b"\0" * 200), ALL_SAID], ("ChecksumMismatch",)),  # not an event
    ([chunk(BEGINNING + frame("modelStreamErrorException", {"message": "made up"})), ALL_SAID],
     ("modelStreamErrorException",)),
])
def test_with_the_real_aws_library_a_broken_answer_is_asked_for_again(bedrock, waits, broken, kind):
    connect, answers, was_read = bedrock
    answers += [broken, [chunk(BEGINNING + END), ALL_SAID]]
    agent, pieces = Agent(connect(read_timeout=3 if SILENCE in broken else 60)), []

    class Events(AgentEvents):
        def on_text(self, piece):
            pieces.append(piece)
            was_read.set()

    result = agent.send("go", events=Events())
    assert pieces == ["Reading the fi", "Reading the fi", "le."]  # what came of the first one was shown
    assert result.text == "Reading the file." and result.usage == {"inputTokens": 7, "outputTokens": 3}
    assert result.tries_again == 1 and result.again_after in kind and waits == [2] and answers == []
    assert_valid_history(agent.messages)
    assert agent.messages[-1] == {"role": "assistant", "content": [{"text": "Reading the file."}]}


# ── Asking again ─────────────────────────────────────────────────────────────

class Heard(AgentEvents):
    """What the terminal is told, in order."""

    def __init__(self):
        self.said = []

    def on_stream_start(self):
        self.said.append("start")

    def on_text(self, chunk):
        self.said.append(chunk)

    def on_stream_end(self):
        self.said.append("end")

    def on_try_again(self, reason, wait, tried, tries):
        self.said.append((reason.partition(": ")[2] or reason, wait, tried, tries))


def test_the_same_request_is_sent_again_and_nothing_of_the_broken_answer_is_kept(make_client, waits):
    half_a_call = [{"text": "Let me look. "}, tool_use("echo", {"v": "not this one"})]
    client, runtime = make_client([
        Broken(half_a_call, cut()), ([tool_use("echo", {"v": 1}, "t2")], "tool_use"), Broken([], None), ANSWER,
    ])
    calls, events = [], Heard()
    agent = Agent(client, SPECS, lambda name, given: calls.append(given) or echo(name, given))
    result = agent.send("go", events=events)

    assert calls == [{"v": 1}] and result.text == "Done."  # the call of the broken answer was not made
    assert_valid_history(agent.messages)
    assert [m["role"] for m in agent.messages] == ["user", "assistant", "user", "assistant"]
    assert "Let me look" not in str(agent.messages)
    assert runtime.requests[1] == runtime.requests[0] and runtime.requests[3] == runtime.requests[2]
    assert result.model_calls == 2 and result.usage == {"inputTokens": 20, "outputTokens": 10}
    assert (result.tries_again, result.again_after) == (2, "NoEnd") and waits == [2, 2]
    # What came is on screen before the reason it stops there.
    assert events.said == [
        "start", "Let me", " look. ", ("the connection was cut (ProtocolError)", 2, 1, 3), "end", "start", "end",
        "start", ("the connection was closed", 2, 1, 3), "end", "start", "Do", "ne.", "end",
    ]


@pytest.mark.parametrize("work_before", [[], [A_CALL]])
def test_an_answer_that_breaks_off_each_time_stops_the_turn_after_the_last_try(make_client, waits, work_before):
    client, runtime = make_client([*work_before, *(Broken(HALF, cut()) for _ in range(4)), ANSWER])
    agent = Agent(client, SPECS, echo)
    with pytest.raises(BrokenAnswer):
        agent.send("go")
    assert waits == [2, 10, 30] and agent.turn.tries_again == 3
    assert_valid_history(agent.messages)
    # Nothing came back: the message is taken back. Otherwise what was done is kept, and it goes on from there.
    assert [m["role"] for m in agent.messages] == (["user", "assistant", "user"] if work_before else [])
    assert agent.send("go on").text == "Done."
    assert_valid_history(agent.messages)


def test_a_model_that_stays_silent_is_asked_again_once_only(make_client, waits):
    client, runtime = make_client([Broken([], silence()), Broken([], cut()), Broken([], silence()), ANSWER])
    with pytest.raises(BrokenAnswer, match="nothing came for 5 minutes"):
        Agent(client).send("go")
    assert waits == [2, 10] and len(runtime.requests) == 3
    client, _ = make_client([Broken([], silence()), A_CALL, Broken([], silence()), ANSWER])
    assert Agent(client, SPECS, echo).send("go").text == "Done."  # once for each request, not for the whole message


@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("error, reason", [
    (UNREACHABLE, "Bedrock cannot be reached (EndpointConnectionError)"),
    (ConnectTimeoutError(endpoint_url="https://bedrock-runtime.test"),
     "Bedrock cannot be reached (ConnectTimeoutError)"),
    (ConnectionClosedError(endpoint_url="https://bedrock-runtime.test"),
     "Bedrock cannot be reached (ConnectionClosedError)"),
    (ProxyConnectionError(proxy_url="http://proxy.test:8080"), "Bedrock cannot be reached (ProxyConnectionError)"),
    (SSLError(endpoint_url="https://bedrock-runtime.test", error="EOF occurred in violation of protocol"),
     "Bedrock cannot be reached (SSLError)"),
    (refused("ThrottlingException"), "Bedrock does not answer now (ThrottlingException)"),
    (refused("ServiceUnavailableException"), "Bedrock does not answer now (ServiceUnavailableException)"),
    (refused("InternalServerException"), "Bedrock does not answer now (InternalServerException)"),
    (refused("ModelNotReadyException"), "Bedrock does not answer now (ModelNotReadyException)"),
    # Under another name, or without one: the AWS library then gives the status in its place.
    (refused("TooManyRequestsException", 429), "Bedrock does not answer now (TooManyRequestsException)"),
    (refused("InternalFailure", 500), "Bedrock does not answer now (InternalFailure)"),
    *((refused(str(status), status), f"Bedrock does not answer now ({status})") for status in (429, 500, 502, 503)),
])
def test_what_may_pass_is_waited_for_only_once_bedrock_has_answered(make_client, waits, error, reason, streaming):
    # At the first request of a turn, the settings may be what is wrong: the user is told at once.
    client, runtime = make_client([error, ANSWER])
    agent = Agent(client, SPECS, echo, streaming=streaming)
    with pytest.raises(type(error)):
        agent.send("go")
    assert agent.messages == [] and waits == [] and len(runtime.requests) == 1
    # Later in the turn, the work waits for it.
    client, runtime = make_client([A_CALL, error, error, ANSWER])
    agent, events = Agent(client, SPECS, echo, streaming=streaming), Heard()
    result = agent.send("go", events=events)
    assert result.text == "Done." and waits == [2, 10] and f"({result.again_after})" in reason
    assert [said for said in events.said if isinstance(said, tuple)] == [(reason, 2, 1, 3), (reason, 10, 2, 3)]
    assert_valid_history(agent.messages)
    # And not for ever: when the last try fails too, the turn ends with the reason.
    client, runtime = make_client([A_CALL, *[error] * 4, ANSWER])
    with pytest.raises(type(error)):
        Agent(client, SPECS, echo, streaming=streaming).send("go")
    assert waits == [2, 10, 2, 10, 30] and len(runtime.requests) == 5


def test_a_network_that_goes_away_during_the_first_answer_is_waited_for(make_client, waits):
    client, _ = make_client([Broken(HALF, cut()), UNREACHABLE, UNREACHABLE, ANSWER])
    told, events = [], AgentEvents()
    events.on_try_again = lambda reason, wait, *how: told.append((wait, list(waits)))
    assert Agent(client).send("go", events=events).text == "Done." and waits == [2, 10, 30]
    assert told == [(2, []), (10, [2]), (30, [2, 10])]  # said before each wait, not after it


@pytest.mark.parametrize("error", [
    refused("ValidationException"), refused("AccessDeniedException"), refused("ServiceQuotaExceededException"),
    refused("ModelTimeoutException", 408), refused("504", 504),  # asked again, the answer would take as long
    refused("ModelErrorException", 424), ClientError({}, "ConverseStream"),
    ReadTimeoutError(endpoint_url="https://bedrock-runtime.test"),  # the AWS library asked again, for long enough
    RuntimeError("a defect"),
])
def test_any_other_error_stops_the_turn_at_once(make_client, waits, error):
    client, runtime = make_client([A_CALL, error, ANSWER])
    agent = Agent(client, SPECS, echo)
    with pytest.raises(type(error)):
        agent.send("go")
    assert waits == [] and len(runtime.requests) == 2 and agent.turn.tries_again == 0
    assert_valid_history(agent.messages)


@pytest.mark.parametrize("work_before", [[], [A_CALL]])
def test_ctrl_c_during_the_wait_interrupts_the_turn(make_client, monkeypatch, work_before):
    def pressed(seconds):
        raise KeyboardInterrupt

    client, runtime = make_client([*work_before, Broken(HALF, cut()), ANSWER])
    agent = Agent(client, SPECS, echo)
    monkeypatch.setattr(agent_module, "time", types.SimpleNamespace(sleep=pressed))
    with pytest.raises(KeyboardInterrupt):
        agent.send("go")
    assert len(runtime.requests) == len(work_before) + 1 and len(agent.messages) == 3 * len(work_before)
    assert_valid_history(agent.messages)


def test_the_size_of_the_conversation_stays_known_when_the_count_did_not_come(make_client):
    client, runtime = make_client([ANSWER])
    agent = Agent(client)
    agent.send("go")
    assert agent.context_tokens == 15
    text = {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "Yes."}}}
    runtime.converse_stream = lambda **request: {"stream": [text, {"messageStop": {"stopReason": "end_turn"}}]}
    assert agent.send("again").text == "Yes." and agent.context_tokens == 15


# ── The limit of model calls ─────────────────────────────────────────────────

def test_at_the_limit_the_work_goes_on_for_as_many_calls_each_time_the_user_says_so(make_client):
    client, _ = make_client([*[A_CALL] * 5, ANSWER])
    agent, asked = Agent(client, SPECS, echo, max_turns=2), []
    agent.may_go_on = lambda result: asked.append((result.model_calls, dict(result.usage))) or True
    result = agent.send("go")
    assert asked == [
        (2, {"inputTokens": 20, "outputTokens": 10}), (4, {"inputTokens": 40, "outputTokens": 20}),
    ]
    # Six calls: the last one ended the work as the limit was reached again, and there was nothing to ask.
    assert result.model_calls == 6 and result.went_on == 2 and result.text == "Done." and not result.hit_turn_limit
    assert_valid_history(agent.messages)


def test_the_limit_stops_the_work_when_the_user_says_no_or_cannot_be_asked(make_client):
    for may_go_on, calls in ((None, 2), (lambda result: False, 2), (lambda result: result.model_calls < 4, 4)):
        client, runtime = make_client([A_CALL] * 5)
        agent = Agent(client, SPECS, echo, max_turns=2)
        agent.may_go_on = may_go_on
        result = agent.send("go")
        assert result.hit_turn_limit and result.model_calls == len(runtime.requests) == calls
        assert_valid_history(agent.messages)


def answering(monkeypatch, *letters) -> list:
    """What is typed at each question, in turn, in a terminal: the questions themselves are noted."""
    left, asked = list(letters), []
    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(ui, "discard_typed_ahead", lambda: None)  # on Windows it would empty the real console

    def ask(label, **how):
        asked.append(re.sub(r"\[[^\]]*\]", "", label))
        answer = left.pop(0)
        if isinstance(answer, type):
            raise answer
        return answer

    monkeypatch.setattr(Prompt, "ask", ask)
    return asked


def session(monkeypatch, make_client, folder, script, *lines, **settings):
    """An interactive session in a folder, with memory on: what is typed at each input line, then the
    end of input. Returns the state it ended with, and the requests that were sent."""
    monkeypatch.chdir(folder)
    client, runtime = make_client([*script, SUMMARY])
    client.check_credentials = lambda: (True, "test credentials")
    states, real, line = [], cli.AppState, InputLine(*lines)
    monkeypatch.setattr(cli, "BedrockClient", lambda cfg: client)
    monkeypatch.setattr(ui, "get_prompt_session", lambda completer=None, **how: line)
    monkeypatch.setattr(cli, "AppState", lambda *a, **k: states.append(real(*a, **k)) or states[-1])
    assert cli.run_interactive(dict(DEFAULT_CONFIG, model_id="test.model", **settings), {}, resume=False) == 0
    assert_valid_history(states[0].agent.messages)
    return states[0], runtime.requests


LOOK = ([tool_use("list_dir", {"path": "."})], "tool_use")
DELEGATE = ([tool_use("run_subagent", {"task": "look around"})], "tool_use")


def test_the_question_says_what_the_message_used_so_far(monkeypatch, make_client, tmp_path):
    asked = answering(monkeypatch, "y", "y")
    prices = {"test.model": {"input": 1_000_000, "output": 0}}
    # A message before it: what that one used is not counted.
    session(monkeypatch, make_client, tmp_path, [ANSWER, LOOK, LOOK, ANSWER], "hi", "go", max_turns=1, prices=prices)
    assert asked == ["Go on? y = yes, for up to 1 more model calls, n = no, stop here"] * 2
    limit = r"(\d+) model calls for this message \(max_turns\), and the work is not finished\."
    assert re.findall(limit, shown()) == ["1", "2"]
    assert re.findall(r"So far: (.*)", shown()) == [
        "10 tokens in · 5 out · about $10.00", "20 tokens in · 10 out · about $20.00",
    ]
    assert "Done." in shown() and "Stopped after" not in shown()


def test_what_a_sub_agent_used_is_in_the_figures_of_the_message(monkeypatch, make_client, tmp_path):
    """Of the question, of the line under the answer and of the log, as it is in those of the session."""
    answering(monkeypatch, "y")
    used = {"inputTokens": 500, "outputTokens": 40, "cacheReadInputTokens": 9}
    session(
        monkeypatch, make_client, tmp_path,
        [DELEGATE, UNREACHABLE, ([{"text": "All is there."}], "end_turn", used), ANSWER], "go", "/usage",
        max_turns=1, prices={"test.model": {"input": 1_000_000, "output": 0, "cache_read": 0}},
    )
    figures = "529 tokens in (9 cached) · 50 out · about $520.00"
    assert "So far: 519 tokens in (9 cached) · 45 out · about $510.00\n" in shown()
    assert f"\n{figures}\n" in shown() and f"Session: {figures}\n" in shown()
    line, = logged()
    assert (line["tokens_in"], line["tokens_out"], line["calls"]) == ("529", "50", "2")
    assert (line["tries_again"], line["after"]) == ("1", "EndpointConnectionError")


def test_what_a_sub_agent_used_counts_when_it_fails_too(monkeypatch, make_client, tmp_path):
    """And when Ctrl+C stops it. Its new tries are added to those of the message."""
    session(monkeypatch, make_client, tmp_path, [
        Broken([], None), DELEGATE, LOOK, *[UNREACHABLE] * 4, ANSWER,  # it works, then the network stays away
        Broken([], None), DELEGATE, ANSWER, ANSWER,  # one that needs no new try
        DELEGATE, LOOK, KeyboardInterrupt(),
    ], *["go"] * 3, "/usage", prices={"test.model": {"input": 1_000_000, "output": 0}})
    failed, went, stopped = logged()
    assert (failed["calls"], failed["tokens_in"], failed["tokens_out"]) == ("2", "30", "15")
    assert (failed["tries_again"], failed["after"]) == ("4", "EndpointConnectionError")
    assert (went["tries_again"], went["after"]) == ("1", "NoEnd")
    assert (stopped["calls"], stopped["tokens_in"], stopped["tokens_out"]) == ("1", "20", "10")
    assert "Session: 80 tokens in · 40 out · about $80.00\n" in shown()


@pytest.mark.parametrize("typed, goes_on", [("\ny\n", True), ("\nn\n", False), ("\n", False)])
def test_enter_alone_is_not_an_answer_at_the_limit_either(monkeypatch, typed, goes_on):
    monkeypatch.setattr(sys, "stdin", io.StringIO(typed))
    assert ui.ask_to_go_on(2, 2, {}) is goes_on
    assert shown().count("Enter alone is not an answer: type y or n.") == 1 and shown().count("Go on?") == 2
    assert "about $" not in shown()  # no price is set


@pytest.mark.parametrize("question", [
    lambda: ui.ask_to_go_on(2, 2, {}),
    lambda: ui.ask_permission(ApprovalRequest(kind="shell", title="Run a command", preview="ls")) != "no",
])
@pytest.mark.parametrize("ends", [EOFError, KeyboardInterrupt])
def test_the_line_of_a_question_ends_with_the_input_and_with_ctrl_c(monkeypatch, question, ends):
    """What is said next, the reason why the work stopped, begins a line of its own."""
    def ask(label, **how):
        ui.console.print("[y/n]: ", end="", markup=False)
        raise ends

    monkeypatch.setattr(Prompt, "ask", ask)
    with pytest.raises(KeyboardInterrupt) if ends is KeyboardInterrupt else contextlib.nullcontext():
        assert question() is False
    ui.print_warning("Stopped")
    assert shown().endswith("[y/n]: \n! Stopped\n")


@pytest.mark.parametrize("letters, calls", [(["n"], 1), (["y", "n"], 2), ([EOFError], 1)])
def test_a_no_at_the_limit_stops_the_work_and_the_next_message_continues_it(
    monkeypatch, make_client, tmp_path, letters, calls,
):
    answering(monkeypatch, *letters)
    state, requests = session(
        monkeypatch, make_client, tmp_path, [*[LOOK] * calls, ANSWER], "go", "continue", max_turns=1,
    )
    assert f"Stopped after {calls} model calls (max_turns). Send another message to let it continue." in shown()
    assert requests[calls]["messages"][-1]["content"][-1] == {"text": "continue"} and "Done." in shown()
    assert "The model returned no text." not in shown()  # the limit is the reason
    assert "So far: " in shown() and "about $" not in shown()  # no price is set: a cost is never guessed


def test_ctrl_c_at_the_question_interrupts_the_turn_and_not_the_session(monkeypatch, make_client, tmp_path):
    answering(monkeypatch, KeyboardInterrupt)
    state, requests = session(monkeypatch, make_client, tmp_path, [LOOK, ANSWER], "go", "continue", max_turns=1)
    assert "Interrupted." in shown() and "Stopped after" not in shown() and "Done." in shown()
    assert "What was done before that is kept" not in shown()  # it is the user who stopped it
    assert len(requests) == 3  # with the summary of the session


def test_ctrl_c_during_the_first_answer_of_a_message_needs_no_advice(monkeypatch, make_client, tmp_path):
    session(monkeypatch, make_client, tmp_path, [Broken(HALF, KeyboardInterrupt()), ANSWER], "go", "another thing")
    assert "Interrupted." in shown() and "Your message got no answer" not in shown() and "Done." in shown()


def test_an_input_that_is_not_a_terminal_is_not_asked(monkeypatch, make_client, tmp_path):
    """What comes next in it is a message, as it was before there was a question."""
    asked = answering(monkeypatch)
    monkeypatch.setattr(sys, "stdin", io.StringIO("y\n"))
    _, requests = session(monkeypatch, make_client, tmp_path, [LOOK, ANSWER], "go", "continue", max_turns=1)
    assert asked == [] and sys.stdin.read() == "y\n"
    assert "Stopped after 1 model calls (max_turns)." in shown() and "Done." in shown() and len(requests) == 3


@pytest.mark.parametrize("max_turns, calls", [(2, 2), (50, 25)])
def test_a_sub_agent_is_given_its_own_limit_and_asks_nothing(monkeypatch, make_client, tmp_path, max_turns, calls):
    asked = answering(monkeypatch)
    script = [DELEGATE, *[LOOK] * calls, ANSWER]
    state, requests = session(monkeypatch, make_client, tmp_path, script, "go", max_turns=max_turns)
    assert asked == []
    result = state.agent.messages[2]["content"][0]["toolResult"]["content"][0]["text"]
    assert "stopped at its step limit" in result and len(requests) == calls + 3 and state.agent.turn.model_calls == 2


@pytest.mark.parametrize("as_json", [True, False])
def test_the_print_mode_asks_nothing_and_stops_at_the_limit(monkeypatch, make_client, tmp_path, capsys, as_json):
    asked = answering(monkeypatch)
    monkeypatch.chdir(tmp_path)
    client, _ = make_client([LOOK, ANSWER])
    settings = dict(DEFAULT_CONFIG, max_turns=1)
    assert cli.run_print("go", settings, {}, True, False, as_json=as_json, client=client) == 1
    said = capsys.readouterr()
    text = " ".join((said.out if as_json else said.err).split())
    assert asked == [] and "Stopped after 1 model calls (max_turns)" in text


# ── The session goes on ──────────────────────────────────────────────────────

@pytest.mark.parametrize("error, said", [
    (cut(), "The answer of the model stopped before its end: the connection was cut (ProtocolError). Try again in a"),
    (None, "The answer of the model stopped before its end: the connection was closed. Try again in a moment."),
])
def test_an_answer_that_keeps_breaking_off_ends_the_turn_and_not_the_session(
    monkeypatch, make_client, tmp_path, error, said,
):
    script = [LOOK, *(Broken(HALF, error) for _ in range(4)), ANSWER]
    state, requests = session(monkeypatch, make_client, tmp_path, script, "go", "continue")
    text = shown()
    assert f"✗ {said}" in text and text.count("Reading the fi") == 4
    assert re.findall(r"Asking again in (\d+) s \((\d) of 3\)\.", text) == [("2", "1"), ("10", "2"), ("30", "3")]
    # Each part of an answer is above the line that says it stopped there.
    assert text.index("Reading the fi") < text.index("Asking again in 2 s") < text.rindex("Reading the fi")
    assert "What was done before that is kept: send another message to let it continue." in text
    assert "Done." in text and len(requests) == 7
    assert memory.load_conversation(str(tmp_path.resolve()), state.conversation_id)[0] == state.agent.messages


def test_an_error_nobody_expected_ends_the_turn_and_not_the_session(monkeypatch, make_client, tmp_path):
    state, _ = session(
        monkeypatch, make_client, tmp_path, [RuntimeError("a [defect]"), LOOK, KeyError("stream"), ANSWER],
        "one", "two", "three",
    )
    text = shown()
    assert "✗ Unexpected error (RuntimeError): a [defect]" in text and "✗ Unexpected error (KeyError): 'stream'" in text
    # What to do next: nothing was done before the first one, and its message is not in the conversation.
    again, go_on = "Your message got no answer and is not kept: send it again", "What was done before that is kept"
    assert text.count(again) == text.count(go_on) == 1 and text.index(again) < text.index(go_on)
    assert "Done." in text and "Session saved." in text
    assert [m["role"] for m in state.agent.messages] == ["user", "assistant", "user", "assistant"]


def test_an_error_nobody_expected_in_a_compaction_does_not_end_the_session_either(monkeypatch, make_client, tmp_path):
    large, defect = {"inputTokens": 900, "outputTokens": 1}, RuntimeError("a [defect]")
    script = [(*ANSWER, large), defect, defect, ANSWER]  # once for /compact, once before the message
    session(monkeypatch, make_client, tmp_path, script, "one", "/compact", "two", compact_threshold=100)
    said = "! Compaction failed; the conversation is unchanged. Unexpected error (RuntimeError): a [defect]"
    assert shown().count(said) == 2 and shown().count("Done.") == 2 and "Session saved." in shown()
    assert [line["end"] for line in logged()] == ["end_turn", "end_turn"]


def test_nor_does_one_in_a_command_or_around_a_turn(monkeypatch, make_client, tmp_path):
    monkeypatch.setattr(BedrockClient, "list_models", lambda self: 1 / 0)
    monkeypatch.setattr(ui, "print_usage", lambda *a, **how: {}["a [defect]"])  # under each answer, and by /usage
    typed = "/models", "one", "/usage", "/paste", "two", "lines", "@@"
    state, _ = session(monkeypatch, make_client, tmp_path, [ANSWER, ANSWER], *typed)
    assert "✗ Unexpected error (ZeroDivisionError): division by zero" in shown()
    assert shown().count("✗ Unexpected error (KeyError): 'a [defect]'") == 3 and shown().count("Done.") == 2
    assert "Session saved." in shown() and len(state.agent.messages) == 4
    assert state.agent.messages[2]["content"] == [{"text": "two\nlines"}]


def test_a_summary_that_does_not_come_is_told_as_that(monkeypatch, make_client, tmp_path):
    session(monkeypatch, make_client, tmp_path, [ANSWER, ([], "end_turn")], "one", "/compact")
    assert "! Compaction failed; the conversation is unchanged. The model returned no summary." in shown()


def test_the_up_arrow_key_brings_back_a_text_given_with_paste_whole(monkeypatch, make_client, tmp_path):
    """The input line reads it line by line, and keeps each line, and the @@ behind the last one."""
    typed = "/paste", "fix the bug", "in cli.py", "@@", "/paste", "", "@@"  # and one with nothing in it
    session(monkeypatch, make_client, tmp_path, [UNREACHABLE], *typed)
    assert "is not kept: send it again (the up-arrow key brings it back)." in shown()
    assert ui.get_prompt_session().history.get_strings() == ["fix the bug\nin cli.py"]


def test_the_name_of_a_model_is_shown_as_it_is(monkeypatch, make_client, tmp_path):
    session(monkeypatch, make_client, tmp_path, [ANSWER], "/model a[/b]:key:1.0", "go")
    assert "\n● a[/b]:key:1.0\n" in shown() and "Done." in shown()


@pytest.mark.parametrize("error", [
    FileNotFoundError(2, "No such file or directory", "a-program"), json.JSONDecodeError("Expecting value", "", 0),
])
def test_credentials_that_cannot_be_looked_for_are_said(monkeypatch, tmp_path, error):
    """A profile can name a program that gives them (credential_process): the errors of running it,
    and of reading what it writes, come as they are."""
    def get_credentials():
        raise error

    lost = types.SimpleNamespace(get_credentials=get_credentials)
    monkeypatch.setattr(BedrockClient, "_get_session", lambda self: lost)
    ok, said = BedrockClient({}).check_credentials()
    assert not ok and said == f"Unexpected error ({type(error).__name__}): {error}"
    checks = {check.label: check for check in doctor.run(dict(DEFAULT_CONFIG), tmp_path, BedrockClient({}))}
    assert checks["AWS credentials"].status == doctor.FAIL and checks["AWS credentials"].advice == said


def test_the_doctor_tells_an_error_nobody_expected_as_what_a_check_found(make_client, tmp_path):
    client, _ = make_client([RuntimeError("a defect")])
    client.check_credentials, client.list_models = lambda: (True, "test"), lambda: 1 / 0
    checks = {check.label: check for check in doctor.run(dict(DEFAULT_CONFIG), tmp_path, client)}
    assert checks["Model answers"].advice == "Unexpected error (RuntimeError): a defect"
    assert checks["Model list"].status == doctor.SKIP


def test_an_error_whose_message_is_null_is_told_all_the_same(make_client):
    """Bedrock's words are looked into for what to advise: there may be none."""
    for code in ("AccessDeniedException", "ValidationException", "ThrottlingException"):
        error = refused(code, message=None)
        assert "None" not in describe_error(error) and not rejects_cache_point(error)
        agent = Agent(make_client([ANSWER, error])[0])
        agent.send("go")
        with pytest.raises(ClientError):
            agent.compact()


@pytest.mark.parametrize("given", [".", ["."], None, 3])
def test_a_call_whose_parameters_are_no_object_is_run_without_any(monkeypatch, make_client, tmp_path, given):
    """In an answer that is not streamed too, so in those of a sub-agent."""
    call = ([tool_use("list_dir", given)], "tool_use")
    state, _ = session(monkeypatch, make_client, tmp_path, [call, ANSWER], "go", streaming=False)
    assert state.agent.messages[1]["content"][0]["toolUse"]["input"] == {}
    assert "Done." in shown() and [line["end"] for line in logged()] == ["end_turn"]
    # A conversation saved by an older version can hold such a call.
    old = [{"role": "assistant", "content": [tool_use("list_dir", given)]}]
    assert memory.transcript(old) == [{"role": "assistant", "content": "[tool: list_dir]"}]


@pytest.mark.parametrize("as_json", [True, False])
def test_in_print_mode_only_the_whole_answer_is_written(monkeypatch, make_client, tmp_path, capsys, as_json):
    monkeypatch.chdir(tmp_path)
    client, _ = make_client([Broken(HALF, cut()), ([{"text": "Reading the file."}], "end_turn")])
    assert cli.run_print("go", dict(DEFAULT_CONFIG), {}, False, False, as_json=as_json, client=client) == 0
    said = capsys.readouterr()
    assert (json.loads(said.out)["result"] if as_json else said.out) == "Reading the file." + ("" if as_json else "\n")
    assert "Asking again in 2 s (1 of 3)" in " ".join(said.err.split())


@pytest.mark.parametrize("as_json", [True, False])
@pytest.mark.parametrize("script, said", [
    ([RuntimeError("a defect")], "Unexpected error (RuntimeError): a defect"),
    ([Broken(HALF) for _ in range(4)],
     "The answer of the model stopped before its end: the connection was closed. Try again in a moment."),
    ([Broken(HALF, given_up("validationException"))], "Bedrock rejected the request: made up"),
])
@pytest.mark.parametrize("work_before", [False, True])
def test_in_print_mode_a_turn_that_fails_gives_a_reason_and_no_traceback(
    monkeypatch, make_client, tmp_path, capsys, script, said, as_json, work_before,
):
    """Nothing of an answer that broke off is written, where a script would take it for the answer."""
    monkeypatch.chdir(tmp_path)
    before = [([{"text": "Let me look."}, *LOOK[0]], "tool_use")] if work_before else []
    client, _ = make_client([*before, *script])
    assert cli.run_print("go", dict(DEFAULT_CONFIG), {}, False, False, as_json=as_json, client=client) == 1
    written = capsys.readouterr()
    if as_json:
        report = json.loads(written.out)
        assert (report["ok"], report["result"]) == (False, "") and report["error"].startswith(said)
    else:
        assert written.out == ("Let me look.\n" if work_before else "") and said in " ".join(written.err.split())


def test_in_print_mode_ctrl_c_leaves_what_came_of_the_answer(monkeypatch, make_client, tmp_path, capsys):
    """Whoever pressed it may want to see it, and the exit code says that it is not whole."""
    monkeypatch.chdir(tmp_path)
    client, _ = make_client([Broken(HALF, KeyboardInterrupt())])
    assert cli.run_print("go", dict(DEFAULT_CONFIG), {}, False, False, client=client) == 130
    assert capsys.readouterr().out == "Reading the fi\n"


@pytest.mark.parametrize("work_before", [[], [LOOK]])  # its first request is in the middle of the work already
def test_a_sub_agent_is_answered_again_too_and_it_is_said_where_it_works(
    monkeypatch, make_client, tmp_path, capsys, work_before,
):
    script = [DELEGATE, *work_before, UNREACHABLE, ([{"text": "All is there."}], "end_turn"), ANSWER]
    state, _ = session(monkeypatch, make_client, tmp_path, script, "go")
    assert state.agent.messages[2]["content"][0]["toolResult"]["content"][0]["text"] == "All is there."
    said = "Bedrock cannot be reached (EndpointConnectionError). Asking again in 2 s (1 of 3)."
    assert f"  │ {said}" in shown()
    client, _ = make_client(script)
    assert cli.run_print("go", dict(DEFAULT_CONFIG), {}, False, False, client=client) == 0
    assert f"[subagent] {said}" in " ".join(capsys.readouterr().err.split())


def test_the_doctor_says_that_streamed_answers_break_off(make_client, tmp_path):
    client, runtime = make_client([ANSWER, Broken(HALF, cut()), ([tool_use("ping", {})], "tool_use")])
    client.check_credentials, client.list_models = lambda: (True, "test"), lambda: []
    found = {check.label: check for check in doctor.run(dict(DEFAULT_CONFIG), tmp_path, client)}
    assert found["Streaming"].status == doctor.WARN and "the connection was cut" in found["Streaming"].advice
    assert "a connection that does not cut the answer (a proxy or a VPN can)" in found["Streaming"].advice


@pytest.mark.parametrize("reason, said", [
    ("max_tokens", "Response cut off at the output limit. Raise it with /tokens <n>."),
    ("model_context_window_exceeded", "/compact shortens it"),
    ("tool_use", "there was no call to run"),
    ("malformed_tool_use", "a tool call that cannot be read"),
    ("malformed_model_output", "something that cannot be read"),
    ("guardrail_intervened", "A Bedrock guardrail stopped this answer."),
    ("content_filtered", "Bedrock's content filter stopped this answer."),
    ("a_new_reason", "Bedrock ended this answer early (a_new_reason)."),
    ("end_turn", None), ("stop_sequence", None), ("", None),
])
def test_an_answer_that_did_not_end_by_itself_says_why(monkeypatch, make_client, tmp_path, reason, said):
    session(monkeypatch, make_client, tmp_path, [([{"text": "So far."}], reason)], "go")
    warned = [line for line in shown().splitlines() if line.startswith("! ")]
    assert [said in line for line in warned] == ([True] if said else [])
    assert [line["end"] for line in logged()] == [reason or "unknown"]


def test_every_reason_the_aws_library_knows_is_told_apart():
    import botocore.session

    known = botocore.session.Session().get_service_model("bedrock-runtime").shape_for("StopReason").enum
    if new := set(known) - {"end_turn", "stop_sequence"} - set(cli.ENDED_EARLY):
        pytest.skip(f"this version of botocore knows more, told by the line for any other reason: {sorted(new)}")


# ── The log of the turns ─────────────────────────────────────────────────────

LINE = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d( \w+=[^\s=]+)+")


def logged() -> list[dict]:
    """The lines of the log, each as the facts it holds."""
    lines, now = turnlog.log_file().read_text(encoding="utf-8").splitlines(), datetime.now().astimezone()
    assert all(LINE.fullmatch(line) for line in lines), lines
    assert all(abs(now - datetime.fromisoformat(line.split(" ")[0])) < timedelta(minutes=10) for line in lines), lines
    return [dict(fact.split("=", 1) for fact in line.split(" ")[1:]) for line in lines]


def test_each_way_a_message_ends_has_its_line(monkeypatch, make_client, tmp_path):
    answering(monkeypatch, "y", "n")
    clock, send = [1_000], Agent.send
    monkeypatch.setattr(cli, "time", types.SimpleNamespace(time=lambda: clock[0]))

    def a_minute_of_work(self, *given, **how):
        clock[0] += 60
        return send(self, *given, **how)

    monkeypatch.setattr(Agent, "send", a_minute_of_work)
    of_the_cache = {"cacheReadInputTokens": 100, "cacheWriteInputTokens": 1_000}
    state, _ = session(monkeypatch, make_client, tmp_path, [
        ANSWER,
        LOOK, LOOK, LOOK, LOOK,
        ([{"text": "Half an ans"}], "max_tokens", {"inputTokens": 7, "outputTokens": 9, **of_the_cache}),
        ([], "end_turn"),
        refused("AccessDeniedException"),
        Broken([], None), Broken(HALF, KeyboardInterrupt()),
        LOOK, *(Broken([], cut()) for _ in range(4)),
        UNREACHABLE,
        LOOK, ZeroDivisionError("a defect"),
    ], *["go"] * 9, max_turns=2)
    of_all = {
        "seconds": "60", "model": "test.model", "conversation": state.conversation_id, "version": cli.__version__,
    }
    one = {"calls": "1", "tokens_in": "10", "tokens_out": "5"}
    four = {"calls": "4", "tokens_in": "40", "tokens_out": "20"}
    lines = logged()
    place = lines[-1].pop("at")
    assert lines == [
        {"end": "end_turn", **one, **of_all},
        {"end": "limit", "text": "none", **four, "went_on": "1", **of_all},
        {"end": "max_tokens", "calls": "1", "tokens_in": "1107", "tokens_out": "9", **of_all},
        {"end": "end_turn", "text": "none", **one, **of_all},
        {"end": "error", "error": "AccessDeniedException", **of_all},
        {"end": "interrupted", "tries_again": "1", "after": "NoEnd", **of_all},
        {"end": "error", "error": "ProtocolError", **one, "tries_again": "3", "after": "ProtocolError", **of_all},
        {"end": "error", "error": "EndpointConnectionError", **of_all},
        {"end": "error", "error": "ZeroDivisionError", **one, **of_all},
    ]
    assert re.fullmatch(r"terminallm\.bedrock:\d+", place)  # where in TerminaLLM, for an error nobody expected


def test_a_clock_that_is_set_back_during_a_turn_gives_no_seconds(monkeypatch, make_client, tmp_path):
    monkeypatch.setattr(cli, "time", types.SimpleNamespace(time=iter([4_000, 400]).__next__))
    session(monkeypatch, make_client, tmp_path, [ANSWER], "go")
    assert [line["end"] for line in logged()] == ["end_turn"] and "seconds" not in logged()[0]


LARGE_LOOK = (*LOOK, {"inputTokens": 900, "outputTokens": 1})


@pytest.mark.parametrize("work, compactions", [
    ([LARGE_LOOK, SUMMARY], "1"), ([LARGE_LOOK, SUMMARY, LARGE_LOOK, LARGE_LOOK, SUMMARY], "2"),
    ([LARGE_LOOK, UNREACHABLE], None),  # it failed: the turn goes on with the whole conversation
])
def test_a_compaction_during_the_turn_is_in_its_line(monkeypatch, make_client, tmp_path, work, compactions):
    session(monkeypatch, make_client, tmp_path, [*work, ANSWER], "go", compact_threshold=100)
    assert [(line["end"], line.get("compactions")) for line in logged()] == [("end_turn", compactions)]


def test_nothing_that_was_said_is_in_the_log(monkeypatch, make_client, tmp_path):
    """Nor in an error: AWS names the account and the identity in some of its messages."""
    answering(monkeypatch, "n")
    (tmp_path / "PRIVATE.txt").write_text("PRIVATE content", encoding="utf-8")
    message = "User: arn:aws:iam::123456789012:user/PRIVATE is not authorized to perform: bedrock:PRIVATE"
    session(monkeypatch, make_client, tmp_path, [
        ([{"text": "PRIVATE answer"}, tool_use("read_file", {"path": "PRIVATE.txt"})], "tool_use"),
        ([tool_use("run_shell", {"command": "echo PRIVATE"}, "t2")], "tool_use"),
        ClientError({"Error": {"Code": "AccessDeniedException", "Message": message}}, "ConverseStream"),
        Broken([{"text": "PRIVATE"}], given_up("validationException")),
        RuntimeError("PRIVATE defect"), EndpointConnectionError(endpoint_url="https://PRIVATE"),
    ], *["PRIVATE question"] * 4)
    text = turnlog.log_file().read_text(encoding="utf-8")
    assert len(logged()) == 4 and "PRIVATE" not in text and "123456789012" not in text and str(tmp_path) not in text


@pytest.mark.parametrize("model, kept", [
    ("arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc",
     "arn:aws:bedrock:us-east-1:<account>:application-inference-profile/abc"),
    ("a model\nend=forged \x1b[31m=x", "a_model_end_forged_31m_x"),
    ("m" * 300, "m" * 200),
    ("us.amazon.ergo-1.0", "us.amazon.ergo-1.0"),
])
def test_a_value_is_one_word_without_the_number_of_the_account(model, kept):
    turnlog.write("end_turn", model=model, calls=0, after="")
    assert logged() == [{"end": "end_turn", "model": kept}]  # and what is empty is not there


def test_a_message_that_fails_before_anything_is_sent_is_not_told_as_the_one_before_it(
    monkeypatch, make_client, tmp_path,
):
    system, times = cli.AppState.build_system, itertools.count(1)
    monkeypatch.setattr(cli.AppState, "build_system", lambda self: system(self) if next(times) == 1 else 1 / 0)
    session(monkeypatch, make_client, tmp_path, [ANSWER], "go", "go on")
    one, two = logged()
    assert one["calls"] == "1" and (two["end"], two["error"]) == ("error", "ZeroDivisionError")
    assert not {"calls", "tokens_in", "tokens_out"} & set(two)


def test_a_conversation_that_goes_on_under_another_name_has_that_one_in_its_line(monkeypatch, make_client, tmp_path):
    """It gets it when it is saved, at the end of a turn: another session saved the same one meanwhile."""
    send = Agent.send

    def while_another_session_saves_it(self, *given, **how):
        for saved in (config_dir() / "memory" / "resume").rglob("*.json"):
            saved.write_text(saved.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        return send(self, *given, **how)

    monkeypatch.setattr(Agent, "send", while_another_session_saves_it)
    state, _ = session(monkeypatch, make_client, tmp_path, [ANSWER, ANSWER], "go", "go on")
    before, after = (line["conversation"] for line in logged())
    assert "This conversation was continued in another session" in shown() and before != after == state.conversation_id


def test_a_refusal_without_a_name_has_its_line_too():
    assert turnlog.about(ClientError({"Error": {}}, "ConverseStream")) == {"error": "ClientError"}


def test_nothing_is_logged_without_memory_nor_by_the_print_mode(monkeypatch, make_client, tmp_path):
    session(monkeypatch, make_client, tmp_path, [ANSWER], "go", memory_enabled=False)
    client, _ = make_client([ANSWER, RuntimeError("a defect")])
    for expected in (0, 1):
        assert cli.run_print("go", dict(DEFAULT_CONFIG), {}, False, False, client=client) == expected
    assert not turnlog.log_file().parent.exists()


def test_a_log_that_is_long_enough_becomes_the_previous_one(monkeypatch):
    monkeypatch.setattr(turnlog, "MAX_BYTES", 150)
    previous = turnlog.log_file().with_name("turns.previous.log")
    for number in range(1, 10):  # four lines are more than that
        turnlog.write("end_turn", calls=number)
    kept = previous.read_text(encoding="utf-8") + turnlog.log_file().read_text(encoding="utf-8")
    assert re.findall(r"calls=(\d)", kept) == ["5", "6", "7", "8", "9"]  # two files at most, with the latest lines
    assert max(previous.stat().st_size, turnlog.log_file().stat().st_size) < 250
    assert sorted(entry.name for entry in previous.parent.iterdir()) == ["turns.log", "turns.previous.log"]


@pytest.mark.skipif(os.name == "posix" and os.geteuid() == 0, reason="an account that no mode of a file stops")
def test_a_log_we_may_not_add_to_is_put_aside():
    """As one that a run with `sudo` made: the next messages of the user have their lines all the same."""
    turnlog.write("end_turn", calls=1)
    turnlog.log_file().chmod(0o444)
    turnlog.write("end_turn", calls=2)
    assert [line["calls"] for line in logged()] == ["2"]
    assert "calls=1" in turnlog.log_file().with_name("turns.previous.log").read_text(encoding="utf-8")


@POSIX
def test_the_log_is_its_owners_only(monkeypatch):
    before = os.umask(0o022)
    try:
        monkeypatch.setattr(turnlog, "MAX_BYTES", 1)
        for _ in range(2):
            turnlog.write("end_turn")
        files = [turnlog.log_file(), turnlog.log_file().with_name("turns.previous.log")]

        def modes():
            return [oct(path.stat().st_mode & 0o777) for path in (config_dir(), files[0].parent, *files)]

        assert modes() == ["0o700", "0o700", "0o600", "0o600"]
        for path in files:  # opened since by another program: closed when the next command starts
            path.chmod(0o644)
        config.keep_private()
        assert modes() == ["0o700", "0o700", "0o600", "0o600"]
    finally:
        os.umask(before)


def test_a_log_that_cannot_be_written_stops_nothing_and_is_said_once(monkeypatch, make_client, tmp_path):
    config_dir().mkdir(parents=True)
    (config_dir() / "logs").write_text("a file where the folder should be", encoding="utf-8")
    session(monkeypatch, make_client, tmp_path, [ANSWER, ANSWER], "go", "again")
    said = f"The log of how messages end could not be written in {turnlog.log_file()}: "
    assert shown().count(said) == 1 and re.match(r"\w+", shown().partition(said)[2])  # and why
    assert shown().count("Done.") == 2 and "Session saved." in shown()


def test_what_is_waited_for_an_answer_is_what_the_message_says(monkeypatch):
    """The five minutes of the message are those of the client."""
    asked = {}
    client = BedrockClient({"region": "us-east-1"})

    class Session:
        region_name = "us-east-1"

        def client(self, name, **how):
            asked.update(how)

    client._session = Session()
    monkeypatch.setattr(BedrockClient, "_get_session", lambda self: self._session)
    client._get_client()
    assert asked["config"].read_timeout == READ_TIMEOUT == 300
