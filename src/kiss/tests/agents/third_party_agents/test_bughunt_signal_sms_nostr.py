# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for round-2 bugs in signal_sea, sms_sea and nostr_sea.

Covers:
- signal_sea.py: ``poll_messages`` performs a DESTRUCTIVE ``signal-cli
  receive`` (the server acks every envelope), and the channel runner
  replies to the configured ``channel_id`` — so with a ``channel_id`` only
  that sender's envelopes may be surfaced (anything else would leak replies
  to the wrong contact), while consumed envelopes that are not surfaced are
  parked in the channel state bound via ``bind_channel_state`` (matching
  overflow past ``limit`` plus foreign senders) or, without bound state,
  foreign envelopes are dropped with a log and ``limit`` is ignored;
  ``send_message`` must raise ``RuntimeError`` on CLI failure;
  ``receive_messages`` has signal-cli print straight into a file that it
  never deletes once it holds anything and that its result names, so what
  signal-cli printed is kept when the batch is too long for one result,
  when signal-cli has to be stopped, and when a byte or a line cannot be
  parsed. Tested
  end-to-end against a REAL executable ``signal-cli`` stand-in program
  placed on PATH (no mock libraries).
- sms_sea.py: ``from_number`` is a required config key (a config without it is
  invalid and ``connect()`` reports "No Twilio config found."); ``is_from_bot``
  keys on the bot's number. Runtime Twilio API behavior is skipif-guarded because
  the twilio package is optional.
- nostr_sea.py: ``is_from_bot`` must key on the message contract key ``user``
  (with a ``pubkey`` fallback); the pynostr publish flow (skipif-guarded) is
  driven against a loopback WebSocket relay, and publishing with no relay
  configured is refused instead of reported as delivered.  A relay edit is
  one step on the stored list of the backend's own sign-in.
"""

from __future__ import annotations

import calendar
import contextlib
import json
import os
import signal
import stat
import sys
import threading
import time
import unittest
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from email.utils import formatdate
from functools import partial
from importlib.util import find_spec
from operator import itemgetter
from pathlib import Path
from types import FrameType
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pytest
from websockets.sync.server import ServerConnection, serve

from kiss.agents.third_party_agents._account_inbox import account_inbox
from kiss.core.tool_interrupt import (
    ToolCallInterrupted,
    inject_async_exception,
    interrupt_tool_call,
    new_tool_call,
    register_tool_call,
    unregister_tool_call,
)
from kiss.tests.agents.third_party_agents.conftest import install_cli_on_path
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    recording_server,
)
from kiss.tests.agents.third_party_agents.signal_cli import FAKE_SIGNAL_CLI
from kiss.tests.conftest import IS_WINDOWS, is_root, posix_only, wait_for

# The shared stand-in, writing its arguments to ``argv.json`` beside itself first.
ARGV_RECORDING_SIGNAL_CLI = f"""#!/usr/bin/env python3
import json
import sys
from pathlib import Path
Path(__file__).with_name("argv.json").write_text(json.dumps(sys.argv[1:]))
exec({FAKE_SIGNAL_CLI!r})
"""

# The shared stand-in, its ``receive`` printing a backlog of 60 long envelopes first.
BACKLOG_SIGNAL_CLI = (
    """#!/usr/bin/env python3
import json
import sys
if "receive" in sys.argv:
    for n in range(60):
        message = {"message": f"backlog {n} " + "x" * 300}
        envelope = {"source": "+1CCC", "timestamp": n, "dataMessage": message}
        print(json.dumps({"envelope": envelope}))
"""
    + f"exec({FAKE_SIGNAL_CLI!r})\n"
)

# A stand-in printing the lines listed in ``lines.json`` beside it with a newline between
# them, each character as the byte of the same value (so a line can hold a byte that is
# not UTF-8).
REPLAYING_SIGNAL_CLI = """#!/usr/bin/env python3
import json
import sys
from pathlib import Path
lines = json.loads(Path(__file__).with_name("lines.json").read_text())
sys.stdout.buffer.write("\\n".join(lines).encode("latin-1"))
"""

# A stand-in taking away what receive_messages needs next: under the account
# +1UNREADABLE the permission to read what it prints (the shared stand-in's messages);
# else, printing nothing, the permission to remove its file.
SPOILING_SIGNAL_CLI = (
    """#!/usr/bin/env python3
import os
import sys
from pathlib import Path
if "+1UNREADABLE" not in sys.argv:
    received = Path(os.environ["KISS_HOME"], "third_party_agents", "signal", "received")
    received.chmod(0o500)
    sys.exit(0)
os.fchmod(sys.stdout.fileno(), 0)
"""
    + f"exec({FAKE_SIGNAL_CLI!r})\n"
)

# A stand-in that never ends by itself; the account picks what it prints before it is
# stopped (+1CUT: a message and the start of another, +1FLOOD: a backlog of 60 long
# messages, +1TERM: a message) and while it is (+1TERM: one more).  Under +1FORK it is a
# launcher that ends once the child it leaves behind, which goes on as under +1TERM, has
# printed.  Told to stop, it first writes how long it has run to ``lifetime`` beside itself.
STALLED_SIGNAL_CLI = """#!/usr/bin/env python3
import json
import os
import signal
import sys
import time
from pathlib import Path

started = time.monotonic()


def envelope(text):
    return json.dumps({"envelope": {"source": "+1CCC", "dataMessage": {"message": text}}})


def print_last_message(signum, frame):
    Path(__file__).with_name("lifetime").write_text(str(time.monotonic() - started))
    print(envelope("printed while stopping"), flush=True)
    sys.exit(0)


forked = "+1FORK" in sys.argv
if forked:
    child_printed, tell_launcher = os.pipe()
    if os.fork():
        os.read(child_printed, 1)
        os._exit(0)
if "+1CUT" in sys.argv:
    print(envelope("whole"))
    sys.stdout.write(envelope("cut short")[:40])
if "+1FLOOD" in sys.argv:
    for n in range(60):
        print(envelope(f"backlog {n} " + "x" * 300))
if "+1TERM" in sys.argv or forked:
    signal.signal(signal.SIGTERM, print_last_message)
    print(envelope("printed before the stop"))
sys.stdout.flush()
if forked:
    os.write(tell_launcher, b"1")
time.sleep(600)
"""

# A stand-in that ends only once the file ``go`` appears beside it (or 30 s have passed),
# printing a last line then.  It prints a line as it starts and one more on its SIGTERM;
# under +1LATE it is a launcher that ends at once, leaving behind a child that has printed
# nothing yet.
WAITING_SIGNAL_CLI = """#!/usr/bin/env python3
import os
import signal
import sys
import time
from pathlib import Path

go = Path(__file__).with_name("go")


def end_once_told(*stopping):
    if stopping:
        print('"printed while stopping"', flush=True)
    deadline = time.monotonic() + 30
    while not go.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    print('"printed once told to go"', flush=True)
    os._exit(0)


if "+1LATE" in sys.argv:
    if os.fork():
        os._exit(0)
    end_once_told()
signal.signal(signal.SIGTERM, end_once_told)
print('"printed before the stop"', flush=True)
time.sleep(600)
"""


def envelope(text: str) -> dict[str, Any]:
    """Return the envelope the stand-ins print for the message *text*."""
    return {"envelope": {"source": "+1CCC", "dataMessage": {"message": text}}}


def timed_receive(backend: Any) -> tuple[float, str]:
    """Return how many seconds ``receive_messages`` of *backend* took, and its result."""
    started = time.monotonic()
    result: str = backend.receive_messages()
    return time.monotonic() - started, result


@pytest.mark.usefixtures("isolated_kiss_home")
class TestSignalBackend(unittest.TestCase):
    """End-to-end tests driving SignalChannelBackend through a real fake signal-cli."""

    def setUp(self) -> None:
        """Install a real executable signal-cli script on PATH and a test config."""
        install_cli_on_path(self, "signal-cli", FAKE_SIGNAL_CLI)
        from kiss.agents.third_party_agents.signal import signal_sea

        signal_sea._config.save({"phone_number": "+1BOT"})
        self._sea = signal_sea
        self._backend = signal_sea.SignalChannelBackend()
        self.assertTrue(self._backend.connect())
        self._received = signal_sea._config.path.parent / "received"
        self._forced = 0  # the events forced by the trace functions below

    def _kept(self) -> list[tuple[str, str]]:
        """Sender and text of what the account's inbox keeps for the gateways of other chats."""
        with account_inbox(self._sea._config) as kept:
            return [(e["user"], e["text"]) for e in kept]

    def _receive_printed(self, lines: list[str], cut: str = "") -> dict[str, Any]:
        """Return the receive_messages result for a signal-cli that prints *lines*.

        *cut* is what it prints after them, with no newline at its end.  The
        result has to be JSON: ``NaN`` or ``Infinity`` in it fails the test.
        """
        cli_dir = install_cli_on_path(self, "signal-cli", REPLAYING_SIGNAL_CLI)
        (cli_dir / "lines.json").write_text(json.dumps([*lines, cut]))
        self._reply = self._backend.receive_messages()  # as returned, for its length
        result: dict[str, Any] = json.loads(self._reply, parse_constant=self.fail)
        return result

    def _has_printed(self, lines: int = 1) -> bool:
        """Whether ``received/`` has a file and each file in it holds *lines* whole lines."""
        captures = list(self._received.glob("*"))
        return bool(captures) and all(c.read_bytes().count(b"\n") >= lines for c in captures)

    def _receive_traced(self, trace: Callable[[FrameType, str, Any], Any]) -> str:
        """Run receive_messages with *trace* as this thread's trace function.

        Not a mock: the function forces a real event (a Stop, a descriptor
        closed) at the one place where the call has to cope with it, and
        counts it in ``_forced``.
        """
        tracing = sys.gettrace()
        sys.settrace(trace)
        try:
            return self._backend.receive_messages()
        finally:
            sys.settrace(tracing)

    def _closing_the_capture(self, frame: FrameType, event: str, arg: Any) -> Any:
        """Trace function: as a launch error reaches ``_start_capture``, close its descriptor."""
        if frame.f_code is not self._sea._start_capture.__code__:
            return None
        if event == "exception":
            for capture in self._received.iterdir():
                for descriptor in map(int, os.listdir("/dev/fd")):
                    with contextlib.suppress(OSError):
                        if os.path.samestat(os.fstat(descriptor), capture.stat()):
                            os.close(descriptor)
                            self._forced += 1
        return self._closing_the_capture

    def _stopping_as_the_group_is_ended(self, frame: FrameType, event: str, arg: Any) -> None:
        """Trace function: the task's Stop of this thread, as ``_end_group`` is first entered."""
        if frame.f_code is self._sea._end_group.__code__ and not self._forced:
            self._forced += 1  # first: the Stop is raised at the next check, which is in here
            inject_async_exception(threading.get_ident(), KeyboardInterrupt)

    def _receive_as_a_tool_call(self) -> str:
        """Run receive_messages on this thread as a tool call, which a panel's Stop can end."""
        self._token = new_tool_call("receive_messages")
        register_tool_call(self._token)
        try:
            return self._backend.receive_messages()
        finally:
            unregister_tool_call(self._token)

    def test_poll_with_channel_returns_only_that_sender(self) -> None:
        """A configured channel_id surfaces only that sender's envelopes.

        The channel runner replies to the CONFIGURED contact, so
        surfacing another sender's envelope would leak the reply to the
        wrong contact.
        """
        messages, _ = self._backend.poll_messages("+1AAA", "", limit=10)
        self.assertEqual([m["text"] for m in messages], ["hello A1", "hello A2"])
        self.assertEqual({m["user"] for m in messages}, {"+1AAA"})

    def test_poll_without_state_ignores_limit_for_matching(self) -> None:
        """Without bound state, matching envelopes are never truncated.

        There is nowhere to park the overflow of an already-consumed
        destructive read, so truncating would lose it permanently.
        """
        messages, _ = self._backend.poll_messages("+1AAA", "", limit=1)
        self.assertEqual(len(messages), 2)

    def test_poll_with_state_parks_foreign_and_overflow(self) -> None:
        """Bound state receives the overflow, and the account's inbox the foreign sender.

        With ``limit=1`` only the first matching envelope is delivered;
        the second matching one is parked in ``pending_envelopes`` and the
        foreign sender's is kept in the account's inbox, for the gateway
        of that chat, so the destructive read loses nothing.  The
        matching ones are in the inbox too until the runner has saved
        the state (``poll_saved``): the file signal-cli printed them
        into is gone by then.
        """
        state: dict = {"pending_envelopes": []}
        self._backend.bind_channel_state(state)
        messages, _ = self._backend.poll_messages("+1AAA", "", limit=1)
        self.assertEqual([m["text"] for m in messages], ["hello A1"])
        parked = [(e["user"], e["text"]) for e in state["pending_envelopes"]]
        self.assertEqual(parked, [("+1AAA", "hello A2")])
        ours = [("+1AAA", "hello A1"), ("+1AAA", "hello A2")]
        self.assertEqual(self._kept(), [*ours, ("+1BBB", "hello B")])
        self.assertEqual(list(self._received.glob("gateway-*")), [])
        self.assertTrue(self._backend.poll_saved())
        self.assertEqual(self._kept(), [("+1BBB", "hello B")])

    def test_poll_with_state_delivers_queued_matching_first(self) -> None:
        """Envelopes parked on an earlier tick are delivered before new ones.

        One of another chat, which an earlier version parked in this
        gateway's state, moves to the account's inbox.
        """
        state: dict = {
            "pending_envelopes": [
                {"ts": "100", "user": "+1AAA", "text": "parked A0"},
                {"ts": "101", "user": "+1CCC", "text": "parked C"},
            ]
        }
        self._backend.bind_channel_state(state)
        messages, _ = self._backend.poll_messages("+1AAA", "", limit=10)
        self.assertEqual([m["text"] for m in messages], ["parked A0", "hello A1", "hello A2"])
        self.assertEqual(state["pending_envelopes"], [])
        self.assertTrue(self._backend.poll_saved())  # the runner's step after its save
        self.assertEqual(self._kept(), [("+1CCC", "parked C"), ("+1BBB", "hello B")])

    def test_poll_empty_channel_returns_all_senders(self) -> None:
        """An empty channel_id keeps messages from every sender."""
        messages, _ = self._backend.poll_messages("", "", limit=10)
        self.assertEqual(len(messages), 3)
        self.assertEqual({m["user"] for m in messages}, {"+1AAA", "+1BBB"})

    def test_send_message_failure_raises(self) -> None:
        """A CLI failure (nonzero exit + stderr) must raise RuntimeError."""
        with self.assertRaises(RuntimeError):
            self._backend.send_message("+FAIL", "hi")

    def test_send_message_success_does_not_raise(self) -> None:
        """A successful send returns without raising, having asked signal-cli to send the text."""
        cli_dir = install_cli_on_path(self, "signal-cli", ARGV_RECORDING_SIGNAL_CLI)
        self._backend.send_message("+1AAA", "hi")
        self.assertEqual(
            json.loads((cli_dir / "argv.json").read_text()),
            ["-u", "+1BOT", "send", "-m", "hi", "+1AAA"],
        )

    def test_receive_messages_forwards_its_timeout(self) -> None:
        """receive_messages(timeout=60) asks signal-cli to wait 60 s and parses its envelopes."""
        cli_dir = install_cli_on_path(self, "signal-cli", ARGV_RECORDING_SIGNAL_CLI)
        result = json.loads(self._backend.receive_messages(timeout=60))
        self.assertEqual((result["ok"], result["total"], result["shown"]), (True, 3, 3))
        self.assertEqual(set(result), {"ok", "total", "shown", "saved_to", "note", "messages"})
        texts = [message["envelope"]["dataMessage"]["message"] for message in result["messages"]]
        self.assertEqual(texts, ["hello A1", "hello B", "hello A2"])
        self.assertEqual(
            json.loads((cli_dir / "argv.json").read_text()),
            ["-u", "+1BOT", "-o", "json", "receive", "--timeout", "60"],
        )
        # The result shows the whole batch, and the file signal-cli printed into is kept
        # all the same: a result that is returned is not yet a result that was read.
        saved_to = Path(result["saved_to"])
        self.assertEqual(list(self._received.iterdir()), [saved_to])
        printed = "".join(json.dumps(message) + "\n" for message in result["messages"])
        self.assertEqual(saved_to.read_text(), printed)

    def test_receive_messages_saves_a_long_batch_to_a_file(self) -> None:
        """A batch too long for one result is saved whole, and the result names the file.

        ``signal-cli receive`` hands each message over once, so the cut
        that used to end the result at 8000 characters lost the rest of
        the batch for good (here up to its last message, "hello A2").
        """
        install_cli_on_path(self, "signal-cli", BACKLOG_SIGNAL_CLI)
        raw = self._backend.receive_messages()
        self.assertLessEqual(len(raw), 8000)
        result = json.loads(raw)
        saved_to = Path(result["saved_to"])
        self.assertEqual(saved_to.parent, self._received)
        self.assertTrue(IS_WINDOWS or stat.S_IMODE(saved_to.stat().st_mode) == 0o600)
        saved = [json.loads(line) for line in saved_to.read_text().splitlines()]
        self.assertEqual([m["envelope"]["timestamp"] for m in saved], [*range(60), 111, 112, 113])
        self.assertEqual(saved[-1]["envelope"]["dataMessage"]["message"], "hello A2")
        self.assertEqual((result["ok"], result["total"]), (True, 63))
        self.assertTrue(0 < result["shown"] < 63)
        self.assertEqual(result["messages"], saved[: result["shown"]])
        # The result is full: with its next message it would be over the limit.
        shown = result["shown"] + 1
        fuller = {**result, "shown": shown, "messages": saved[:shown]}
        self.assertGreater(len(json.dumps(fuller)), 8000)

    def test_receive_messages_fills_a_long_result_to_its_last_character(self) -> None:
        """A message that ends at the result's 8000th character is still shown.

        Room for "shown" used to be kept for as many digits as "total" has,
        which left such a message out.
        """
        lines = [json.dumps("x" * 900)] * 10
        frame = {**self._receive_printed(lines), "shown": 1, "messages": []}
        first = "x" * (8000 - len(json.dumps(frame)) - len('""'))
        result = self._receive_printed([json.dumps(first), *lines[1:]])
        self.assertEqual((result["total"], result["shown"], result["messages"]), (10, 1, [first]))
        self.assertEqual(len(self._reply), 8000)

    def test_receive_messages_that_cannot_start_signal_cli_receives_nothing(self) -> None:
        """Without a signal-cli to start or a place for its output, nothing is received or left.

        The file is made before signal-cli starts: with nowhere to make it,
        signal-cli is not run, so no message is taken from Signal.
        """
        cli_dir = install_cli_on_path(self, "signal-cli", ARGV_RECORDING_SIGNAL_CLI)
        self._backend._signal_cli = "/nonexistent/signal-cli"
        missing = json.loads(self._backend.receive_messages())
        self.assertIn("/nonexistent/signal-cli", missing["error"])
        self.assertEqual(list(self._received.iterdir()), [])
        self._backend._signal_cli = "signal-cli"
        self._received.rmdir()
        self._received.write_text("a file where the folder should be")
        blocked = json.loads(self._backend.receive_messages())
        for result in (missing, blocked):
            self.assertEqual((result["ok"], set(result)), (False, {"ok", "error"}))
        self.assertFalse((cli_dir / "argv.json").exists())

    @posix_only("the open descriptors are listed in /dev/fd")
    def test_receive_messages_reports_a_failed_launch_whatever_closing_its_file_does(self) -> None:
        """A launch that failed is reported as that, even when closing the file then fails too.

        The error of the close used to be reported in place of the launch
        error, and the empty file was left.  The close fails for real here:
        the descriptor is closed under the call as the launch error is raised.
        """
        self._backend._signal_cli = "/nonexistent/signal-cli"
        result = json.loads(self._receive_traced(self._closing_the_capture))
        self.assertEqual(self._forced, 1)
        self.assertEqual((result["ok"], set(result)), (False, {"ok", "error"}))
        self.assertIn("/nonexistent/signal-cli", result["error"])
        self.assertEqual(list(self._received.iterdir()), [])

    def test_receive_messages_with_nothing_printed_leaves_no_file(self) -> None:
        """A signal-cli that printed nothing received nothing: its empty file is removed."""
        self.assertEqual(self._receive_printed([]), {"ok": True, "messages": []})
        self.assertEqual(list(self._received.iterdir()), [])

    def test_receive_messages_keeps_a_message_with_a_bad_byte(self) -> None:
        """A byte that is not UTF-8 shows as U+FFFD, and the file keeps the bytes as printed.

        Decoding signal-cli's output strictly used to end in an error that
        cost the whole batch.
        """
        lines = [json.dumps(envelope("caf\xe9"), ensure_ascii=False), json.dumps(envelope("hello"))]
        result = self._receive_printed(lines)
        self.assertEqual((result["ok"], result["total"], result["shown"]), (True, 2, 2))
        self.assertEqual(result["messages"], [envelope("caf\ufffd"), envelope("hello")])
        printed = "".join(line + "\n" for line in lines).encode("latin-1")
        self.assertEqual(Path(result["saved_to"]).read_bytes(), printed)

    def test_receive_messages_keeps_lines_json_refuses(self) -> None:
        """A line json.loads refuses is returned as text, with the messages around it parsed.

        An integer too long to convert raises ValueError and nesting too
        deep RecursionError, not JSONDecodeError: either used to cost the
        whole batch, and a line that is not JSON was dropped silently.  A
        line ends at its newline: a carriage return right before that goes
        with it, any other is part of the line (JSON white space, or text
        that used to be stripped off), as is one that ends the output.
        ``NaN`` and ``Infinity``, which a number too large for a float
        becomes, are no JSON either: parsed, they made the result invalid,
        and one hidden by a second value for its key passed for JSON.
        """
        # The default limit, whatever limit this interpreter was started with.
        self.addCleanup(sys.set_int_max_str_digits, sys.get_int_max_str_digits())
        sys.set_int_max_str_digits(4300)
        long_integer = '{"timestamp": ' + "1" * 5000 + "}"
        one, two = json.dumps(envelope("one")), json.dumps(envelope("two"))
        not_finite = ['{"n": NaN}', "-Infinity", '{"n": 1e400}', '{"n":NaN,"n":1}']
        lines = ["not JSON\r\r", one, long_integer, '{"n":\r1.5e3}\r', two, *not_finite]
        messages = ["not JSON\r", envelope("one"), long_integer, {"n": 1500.0}, envelope("two")]
        messages += not_finite
        result = self._receive_printed(lines, cut="cut short\r")
        self.assertEqual((result["ok"], result["total"], result["shown"]), (True, 10, 10))
        self.assertEqual(result["messages"], [*messages, "cut short\r"])
        printed = "".join(line + "\n" for line in lines).encode()
        self.assertEqual(Path(result["saved_to"]).read_bytes(), printed + b"cut short\r")
        # With a line too long for the result, the file keeps every line as printed.
        lines += ["[" * 200_000, json.dumps(envelope("three"))]
        result = self._receive_printed(lines)
        self.assertEqual((result["ok"], result["total"], result["shown"]), (True, 11, 9))
        self.assertEqual(result["messages"], messages)
        printed = "".join(line + "\n" for line in lines).encode()
        self.assertEqual(Path(result["saved_to"]).read_bytes(), printed)

    @posix_only("chmod-based permission denial")
    def test_receive_messages_copes_with_a_file_it_cannot_remove_or_read(self) -> None:
        """An empty file that cannot be removed is no error; a file that cannot be read is named."""
        if is_root():
            self.skipTest("root removes and reads whatever the file modes say")
        install_cli_on_path(self, "signal-cli", SPOILING_SIGNAL_CLI)
        self._received.mkdir()
        self.addCleanup(self._received.chmod, 0o700)
        self.assertEqual(json.loads(self._backend.receive_messages()), {"ok": True, "messages": []})
        self._received.chmod(0o700)
        (left,) = self._received.iterdir()
        self.assertEqual(left.read_bytes(), b"")
        left.unlink()
        self._backend._phone_number = "+1UNREADABLE"
        result = json.loads(self._backend.receive_messages())
        self.assertEqual((result["ok"], set(result)), (False, {"ok", "error", "saved_to", "note"}))
        self.assertIn("Permission denied", result["error"])
        saved_to = Path(result["saved_to"])
        saved_to.chmod(0o600)
        saved = [json.loads(line) for line in saved_to.read_text().splitlines()]
        texts = [message["envelope"]["dataMessage"]["message"] for message in saved]
        self.assertEqual(texts, ["hello A1", "hello B", "hello A2"])

    def _saved_when_stopped(
        self, stop: Callable[[int], object], raised: type[BaseException]
    ) -> list[Any]:
        """Return what the file of a receive_messages call holds once *stop* has ended the call.

        *stop* is called with the ident of the call's thread when signal-cli
        has printed a line, and the call has to end with *raised*.
        """
        with ThreadPoolExecutor(1) as pool:
            thread = pool.submit(threading.get_ident).result()
            call = pool.submit(self._receive_as_a_tool_call)
            self.assertTrue(wait_for(self._has_printed))
            self.assertTrue(stop(thread))
            with self.assertRaises(raised):
                call.result(timeout=60)
        (capture,) = self._received.iterdir()
        saved = [json.loads(line) for line in capture.read_text().splitlines()]
        capture.unlink()
        return saved

    def test_receive_messages_stopped_by_the_user_keeps_what_was_printed(self) -> None:
        """A Stop of the call ends signal-cli, and what it printed stays in its file.

        The Stop button of the tool's panel is honoured by the call itself
        between two looks at signal-cli; the Stop of the task raises a
        KeyboardInterrupt in the call's thread.  Either used to kill
        signal-cli and drop what it had printed.
        """
        install_cli_on_path(self, "signal-cli", STALLED_SIGNAL_CLI)
        self._backend._phone_number = "+1TERM"
        # signal-cli is stopped with a SIGTERM (Windows has none), so it prints a last message.
        printed = [envelope("printed before the stop"), envelope("printed while stopping")]
        printed = printed[:1] if IS_WINDOWS else printed
        task_stop = partial(inject_async_exception, exc_type=KeyboardInterrupt)
        saved = self._saved_when_stopped(interrupt_tool_call, ToolCallInterrupted)
        self.assertEqual(saved, printed)
        self.assertFalse(self._token.injected)  # raised by the call's own look, not forced in
        self.assertEqual(self._saved_when_stopped(task_stop, KeyboardInterrupt), printed)

    @posix_only("signal-cli is ended with a SIGTERM")
    def test_receive_messages_holds_back_a_stop_while_it_ends_signal_cli(self) -> None:
        """A Stop raised while signal-cli is being ended waits until that is done.

        The task's Stop raises a KeyboardInterrupt in the call's thread and
        one more 5 s later, when a signal-cli that is slow to end is still
        being waited for: raised there, it left signal-cli running.  Here
        the second is raised as soon as signal-cli has its SIGTERM.
        """
        cli_dir = install_cli_on_path(self, "signal-cli", WAITING_SIGNAL_CLI)
        with ThreadPoolExecutor(1) as pool:
            thread = pool.submit(threading.get_ident).result()
            call = pool.submit(self._backend.receive_messages)
            self.assertTrue(wait_for(self._has_printed))
            inject_async_exception(thread, KeyboardInterrupt)
            # Its second line says that signal-cli has its SIGTERM: it is being ended.
            self.assertTrue(wait_for(partial(self._has_printed, 2)))
            inject_async_exception(thread, KeyboardInterrupt)
            self.assertFalse(wait_for(call.done, timeout=0.3))
            (cli_dir / "go").touch()
            with self.assertRaises(KeyboardInterrupt):
                call.result(timeout=60)
        (capture,) = self._received.iterdir()
        printed = ["printed before the stop", "printed while stopping", "printed once told to go"]
        self.assertEqual([json.loads(line) for line in capture.read_text().splitlines()], printed)

    @posix_only("the stand-in launcher forks")
    def test_receive_messages_ends_what_the_launcher_left_running(self) -> None:
        """What outlives signal-cli's launcher is ended before the file is read.

        The call used to end with the launcher: it read the file while the
        process left behind could still print into it.
        """
        install_cli_on_path(self, "signal-cli", STALLED_SIGNAL_CLI)
        self._backend._phone_number = "+1FORK"
        result = json.loads(self._backend.receive_messages())
        printed = [envelope("printed before the stop"), envelope("printed while stopping")]
        self.assertEqual((result["ok"], result["messages"]), (True, printed))
        saved = Path(result["saved_to"]).read_text().splitlines()
        self.assertEqual([json.loads(line) for line in saved], printed)

    @posix_only("the stand-in launcher forks")
    def test_receive_messages_ends_signal_cli_when_stopped_as_that_begins(self) -> None:
        """A Stop raised just as the call begins to end signal-cli does not skip that.

        Raised before the Stops are held back, it used to leave running
        what the launcher had left behind.
        """
        install_cli_on_path(self, "signal-cli", STALLED_SIGNAL_CLI)
        self._backend._phone_number = "+1FORK"
        with self.assertRaises(KeyboardInterrupt):
            self._receive_traced(self._stopping_as_the_group_is_ended)
        self.assertEqual(self._forced, 1)
        (capture,) = self._received.iterdir()
        # Its last line says that what the launcher left behind was told to end.
        printed = [envelope("printed before the stop"), envelope("printed while stopping")]
        self.assertEqual([json.loads(line) for line in capture.read_text().splitlines()], printed)

    @posix_only("SIGCHLD, and the stand-in launcher forks")
    def test_receive_messages_keeps_the_file_of_a_signal_cli_reaped_by_someone_else(self) -> None:
        """A signal-cli that somebody else reaped leaves a file that is kept and named.

        Where the program ignores SIGCHLD the kernel reaps signal-cli's
        launcher, whose pid, the id of its group, may then be a stranger's:
        the group cannot be ended, and what the launcher left running may
        still print.  The call used to read the file as complete and to
        delete it as an empty batch.
        """
        cli_dir = install_cli_on_path(self, "signal-cli", WAITING_SIGNAL_CLI)
        self._backend._phone_number = "+1LATE"
        handler = signal.signal(signal.SIGCHLD, signal.SIG_IGN)
        try:
            result = json.loads(self._backend.receive_messages())
        finally:
            signal.signal(signal.SIGCHLD, handler)
        self.assertEqual((result["ok"], set(result)), (False, {"ok", "error", "saved_to", "note"}))
        self.assertIn("reaped", result["error"])
        saved_to = Path(result["saved_to"])
        self.assertEqual(saved_to.read_bytes(), b"")
        (cli_dir / "go").touch()
        self.assertTrue(wait_for(self._has_printed))
        self.assertEqual(saved_to.read_bytes(), b'"printed once told to go"\n')

    @pytest.mark.slow
    def test_receive_messages_returns_what_a_stopped_signal_cli_printed(self) -> None:
        """A signal-cli still running at the deadline is stopped, and what it printed returned.

        The deadline used to end in "timed out after 30 seconds" with the
        printed messages dropped.  The accounts are received at once, as
        each call lasts the 30 s of the deadline.
        """
        cli_dir = install_cli_on_path(self, "signal-cli", STALLED_SIGNAL_CLI)
        accounts = ("+1CUT", "+1TERM", "+1SILENT", "+1FLOOD")
        backends = [self._sea.SignalChannelBackend() for _ in accounts]
        for backend, account in zip(backends, accounts, strict=True):
            backend._phone_number = account
        with ThreadPoolExecutor(len(backends)) as pool:
            timed = list(pool.map(timed_receive, backends))
        self.assertGreaterEqual(min(seconds for seconds, _ in timed), 30)  # none stopped early
        # signal-cli itself had the 30 s, less what its interpreter took to start (no
        # SIGTERM on Windows): the deadline counts from its start, not from the call's.
        self.assertTrue(IS_WINDOWS or float((cli_dir / "lifetime").read_text()) > 29)
        results = [result for _, result in timed]
        cut, term, silent, flood = (json.loads(result) for result in results)
        shape = {"ok", "total", "shown", "saved_to", "note", "warning", "messages"}
        self.assertEqual((cut["ok"], set(cut)), (True, shape))
        self.assertIn("after 30 s", cut["warning"])
        cut_line = json.dumps(envelope("cut short"))[:40]
        self.assertEqual(cut["messages"], [envelope("whole"), cut_line])
        # The stop starts with a SIGTERM (Windows has none), so a last message is printed.
        printed = [envelope("printed before the stop"), envelope("printed while stopping")]
        self.assertEqual(term["messages"], printed[:1] if IS_WINDOWS else printed)
        error = "signal-cli printed nothing in 30 s and was stopped"
        self.assertEqual(silent, {"ok": False, "error": error})
        # Every file that holds something is left and named, the backlog's with the warning.
        self.assertLessEqual(len(results[3]), 8000)
        self.assertEqual((flood["total"], flood["warning"]), (60, cut["warning"]))
        kept = {Path(result["saved_to"]) for result in (cut, term, flood)}
        self.assertEqual(set(self._received.iterdir()), kept)
        saved = [json.loads(line) for line in Path(flood["saved_to"]).read_text().splitlines()]
        self.assertEqual(saved, [envelope(f"backlog {n} " + "x" * 300) for n in range(60)])
        self.assertEqual(flood["messages"], saved[: flood["shown"]])

    def test_contacts_round_trip_through_update_contact(self) -> None:
        """A contact saved by update_contact is listed by name; a renamed one replaces it.

        Each listed contact keeps only its identifying fields.
        """
        self.assertEqual(json.loads(self._backend.list_contacts())["contacts"], [])
        self.assertEqual(json.loads(self._backend.update_contact("+1AAA", "Ann")), {"ok": True})
        self.assertEqual(json.loads(self._backend.update_contact("+1AAA", "Anoop M")), {"ok": True})
        contact = {"number": "+1AAA", "name": "Anoop M", "profile_name": "Anoop", "username": None}
        result = json.loads(self._backend.list_contacts())
        self.assertEqual(result, {"ok": True, "contacts": [contact]})
        # A list beyond the result cap is cut between contacts and says so.
        for n in range(40):
            self._backend.update_contact(f"+2{n:03}", "N" * 300)
        text = self._backend.list_contacts()
        cut = json.loads(text)
        self.assertLessEqual(len(text), 8000)
        self.assertTrue(cut["truncated"] and 0 < len(cut["contacts"]) < 41)

    def test_update_contact_failure_reports_stderr(self) -> None:
        """A nonzero signal-cli exit is reported with its stderr."""
        result = json.loads(self._backend.update_contact("+FAIL", "X"))
        self.assertEqual(result, {"ok": False, "error": "Failed to update contact: invalid number"})

    def test_update_contact_missing_cli_returns_error(self) -> None:
        """A missing signal-cli binary is reported as an error that names it, not raised.

        Windows says "The system cannot find the file specified" and leaves
        the file out: the error used to name nothing there.
        """
        self._backend._signal_cli = "/nonexistent/signal-cli"
        result = json.loads(self._backend.update_contact("+1AAA", "Ann"))
        self.assertFalse(result["ok"])
        self.assertIn("/nonexistent/signal-cli", result["error"])

    def test_list_groups_parses_json(self) -> None:
        """list_groups asks for JSON the way signal-cli accepts it and parses the groups."""
        result = json.loads(self._backend.list_groups())
        self.assertEqual(result, {"ok": True, "groups": [{"id": "G1", "name": "Family"}]})


# The second the stand-in Twilio's first message is sent after.
_T0 = 1_700_000_000


class _TwilioHandler(RecordingHandler):
    """Twilio's list of an account's messages: newest first, a page at a time.

    ``inbox`` holds ``(sid, second sent, from, body)``.  ``To``/``From``,
    ``DateSent>`` and ``DateSent<`` (on or after and on or before, as
    Twilio reads them), ``PageSize`` and ``PageToken`` (here
    ``PA<index of the page's first row>``) are honoured, a page holds at
    most ``page_cap`` rows, and ``next_page_uri`` repeats the filters
    the way Twilio's does.
    """

    inbox: list[tuple[str, int, str, str]] = []
    page_cap = 1000

    def do_GET(self) -> None:  # noqa: N802
        """Answer one page of the Messages list."""
        split = urlsplit(self.path)
        query = dict(parse_qsl(split.query))
        self.record_request(None)
        since = _second(query.get("DateSent>", "1970-01-01T00:00:00Z"))
        until = _second(query.get("DateSent<", "9999-12-31T23:59:59Z"))
        rows = [
            {
                "sid": sid,
                "from": sender,
                "to": "+1BOT",
                "body": body,
                "status": "received",
                "direction": "inbound",
                "date_sent": formatdate(at, usegmt=True),
            }
            for sid, at, sender, body in sorted(self.inbox, key=itemgetter(1, 0), reverse=True)
            if query.get("From", sender) == sender and since <= at <= until
        ]
        start = int(query.get("PageToken", "PA0")[2:])
        size = min(int(query.get("PageSize", 50)), self.page_cap)
        following = urlencode({**query, "PageToken": f"PA{start + size}"})
        more = start + size < len(rows)
        self._json(
            200,
            {
                "messages": rows[start : start + size],
                "next_page_uri": f"{split.path}?{following}" if more else None,
                "page": start // size,
                "page_size": size,
                "uri": self.path,
            },
        )


def _second(stamp: str) -> int:
    """Return the epoch second of a ``DateSent`` filter's ISO 8601 *stamp*."""
    return calendar.timegm(time.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ"))


def _twilio(inbox: list[tuple[str, int, str, str]], page_cap: int = 1000) -> type[_TwilioHandler]:
    """Return a :class:`_TwilioHandler` that serves *inbox* in pages of at most *page_cap*."""
    return type("_Twilio", (_TwilioHandler,), {"inbox": inbox, "page_cap": page_cap})


def _sms_backend(server: RecordingServer) -> Any:
    """Return a fresh SMS backend whose real Twilio SDK client talks to *server*.

    The SDK is routed through its supported ``http_client`` parameter: a
    subclass of the real ``TwilioHttpClient`` that re-hosts each request
    URL onto the local server and performs a real HTTP round trip.
    """
    import importlib

    from kiss.agents.third_party_agents.sms.sms_sea import SMSChannelBackend

    twilio_rest = importlib.import_module("twilio.rest")
    twilio_http = importlib.import_module("twilio.http.http_client")
    netloc = f"127.0.0.1:{server.server_address[1]}"

    class LocalTwilioHttpClient(twilio_http.TwilioHttpClient):  # type: ignore[misc, name-defined]
        """Real Twilio transport re-hosted onto the local emulator."""

        def request(self, method: str, url: str, **kwargs: Any) -> Any:
            """Swap the URL's host for the emulator and really send."""
            parts = urlsplit(url)
            local = urlunsplit(("http", netloc, parts.path, parts.query, parts.fragment))
            return super().request(method, local, **kwargs)

    backend = SMSChannelBackend()
    backend._client = twilio_rest.Client(
        "AC" + "0" * 32, "invalid-token", http_client=LocalTwilioHttpClient(timeout=10)
    )
    backend._from_number = "+1BOT"
    return backend


@pytest.mark.usefixtures("isolated_kiss_home")
class TestSMSBackend(unittest.TestCase):
    """Tests for SMSChannelBackend config contract and bot detection."""

    def test_config_without_from_number_is_invalid(self) -> None:
        """A legacy config lacking from_number must be rejected by connect()."""
        from kiss.agents.third_party_agents.sms.sms_sea import SMSChannelBackend, _config

        _config.save({"account_sid": "AC1", "auth_token": "tok"})
        backend = SMSChannelBackend()
        self.assertFalse(backend.connect())
        self.assertEqual(backend._connection_info, "No Twilio config found.")
        self.assertIsNone(_config.load())

    def test_is_from_bot_keys_on_from_number(self) -> None:
        """is_from_bot compares the message user against the bot's number."""
        from kiss.agents.third_party_agents.sms.sms_sea import SMSChannelBackend

        backend = SMSChannelBackend()
        backend._from_number = "+1BOT"
        self.assertTrue(backend.is_from_bot({"user": "+1BOT"}))
        self.assertFalse(backend.is_from_bot({"user": "+1AAA"}))

    @unittest.skipIf(find_spec("twilio") is None, "twilio not installed")
    def test_poll_messages_with_bad_credentials_returns_empty(self) -> None:
        """poll_messages must swallow API failures and return ([], oldest).

        Hermetic: a local HTTP server emulates Twilio's exact
        authentication-error response (HTTP 401, error code 20003), and
        the SDK is routed to it through its supported ``http_client``
        parameter — a subclass of the real ``TwilioHttpClient`` that
        re-hosts each request URL onto the emulator and performs a REAL
        HTTP round trip.  No DNS, egress, or api.twilio.com dependency;
        the finite transport timeout stays as defense in depth.
        """

        class Handler(RecordingHandler):
            def do_GET(self) -> None:  # noqa: N802
                """Answer every request with Twilio's 20003 auth error."""
                self.record_request(None)
                body = json.dumps(
                    {
                        "code": 20003,
                        "detail": "Your AccountSid or AuthToken was incorrect.",
                        "message": "Authentication Error - invalid username",
                        "more_info": "https://www.twilio.com/docs/errors/20003",
                        "status": 401,
                    }
                ).encode("utf-8")
                self._reply(401, body)

        with recording_server(Handler) as server:
            backend = _sms_backend(server)
            messages, cursor = backend.poll_messages("+1AAA", "123.0", limit=5)
            self.assertEqual(messages, [])
            self.assertEqual(cursor, "123.0")
            # The SDK really hit the local Twilio-shaped endpoint.
            self.assertTrue(server.requests, "the emulator never received the request")
            self.assertIn("/2010-04-01/Accounts/AC", server.requests[0]["path"])
            self.assertIn("/Messages.json", server.requests[0]["path"])

    @unittest.skipIf(find_spec("twilio") is None, "twilio not installed")
    def test_backlog_larger_than_a_batch_is_delivered_oldest_first(self) -> None:
        """51 unread messages reach two ticks as 50 and 1; a later one of the same second is kept.

        Twilio lists newest first, in pages (20 here) smaller than the
        batch.  The poll used to return the newest 50 and move the
        cursor past all 51, and to drop every later message that carried
        the timestamp of the cursor.
        """
        inbox = [(f"SM{at:02d}", _T0 + at, "+1AAA", "hi") for at in range(1, 52)]
        with recording_server(_twilio(inbox, page_cap=20)) as server:
            first, cursor = _sms_backend(server).poll_messages("+1AAA", f"{_T0}.0", limit=50)
            self.assertEqual([m["sid"] for m in first], [row[0] for row in inbox[:50]])
            self.assertEqual(cursor, f"{_T0 + 50}.0:SM50")
            second, cursor = _sms_backend(server).poll_messages("+1AAA", cursor, limit=50)
            self.assertEqual([(m["sid"], m["ts"]) for m in second], [("SM51", f"{_T0 + 51}.0")])
            inbox.append(("SM52", _T0 + 51, "+1AAA", "same second as SM51"))
            inbox.append(("SM53", _T0 + 51, "+1BBB", "another sender"))
            third, cursor = _sms_backend(server).poll_messages("+1AAA", cursor, limit=50)
            self.assertEqual([m["sid"] for m in third], ["SM52"])
            self.assertEqual(cursor, f"{_T0 + 51}.0:SM51,SM52")
            self.assertEqual(_sms_backend(server).poll_messages("+1AAA", cursor), ([], cursor))
            # The first poll of a gateway (cursor "0") reads the recent messages only.
            recent, _ = _sms_backend(server).poll_messages("", "0", limit=3)
            self.assertEqual([m["sid"] for m in recent], ["SM51", "SM52", "SM53"])
            self.assertNotIn("DateSent>", server.requests[-1]["query"])

    def _polled(self, server: RecordingServer, cursor: str, polls: int) -> list[list[str]]:
        """Return the SIDs that *polls* ticks hand on, each a new backend from the last cursor."""
        handed_on: list[list[str]] = []
        for _ in range(polls):
            messages, cursor = _sms_backend(server).poll_messages("+1AAA", cursor, limit=50)
            handed_on.append([m["sid"] for m in messages])
        return handed_on

    @unittest.skipIf(find_spec("twilio") is None, "twilio not installed")
    def test_backlog_beyond_the_list_cap_is_read_on_by_the_next_polls(self) -> None:
        """A list cut at 5000 messages hands on nothing; the next polls reach the oldest.

        The poll used to hand on the oldest of the newest 5000 and move
        the cursor past them: the 60 messages before them were never
        read.  When those were deleted meanwhile, the poll after the
        cut goes on from where the list ended.
        """
        inbox = [(f"SM{at:04d}", _T0 + at, "+1AAA", "hi") for at in range(1, 5061)]
        sids = [row[0] for row in inbox]
        with recording_server(_twilio(inbox)) as server:
            handed_on = self._polled(server, f"{_T0}.0", 4)
            self.assertEqual(handed_on, [[], sids[:50], sids[50:62], sids[62:112]])
            self.assertEqual(server.requests[5]["query"]["DateSent<"], ["2023-11-14T22:14:22Z"])
            cut, cursor = _sms_backend(server).poll_messages("+1AAA", f"{_T0}.0", limit=50)
            del inbox[:62]
            self.assertEqual((cut, cursor), ([], f"{_T0}.0/{_T0 + 62}.0"))
            self.assertEqual(self._polled(server, cursor, 2), [[], sids[62:112]])

    @unittest.skipIf(find_spec("twilio") is None, "twilio not installed")
    def test_a_cut_list_of_one_second_is_handed_on_with_a_warning(self) -> None:
        """5000 messages of one second cannot be read past: they are handed on, and it is logged.

        What was sent before that second is listed and handed on first:
        the poll after the cut handed on the first of the 5000 instead,
        and the cursor it returned was past the earlier message for good.
        """
        inbox = [("SM0000", _T0 + 5, "+1AAA", "before them")]
        inbox += [(f"SM{n:04d}", _T0 + 10, "+1AAA", "hi") for n in range(1, 5001)]
        with recording_server(_twilio(inbox)) as server:
            with self.assertLogs("kiss.agents.third_party_agents.sms.sms_sea", "WARNING") as logs:
                handed_on = self._polled(server, f"{_T0}.0", 9)
        self.assertEqual(handed_on[:3], [[], [], ["SM0000"]])
        self.assertEqual(sum(handed_on[3:], []), [f"SM{n:04d}" for n in range(1, 101)])
        self.assertEqual(len(logs.output), 2)
        self.assertIn("More than 5000 unread messages were sent within two seconds", logs.output[0])

    @unittest.skipIf(find_spec("twilio") is None, "twilio not installed")
    def test_list_messages_follows_its_page_token_and_cuts_whole_rows(self) -> None:
        """``page_token`` asks for the page after the one that named it; a long page stays JSON.

        The tool ignored its ``page_token`` (every call returned the
        first page, which named no next one) and cut the JSON text at
        8000 characters.
        """
        inbox = [(f"SM{at:02d}", _T0 + at, "+1AAA", 'é"' * 150) for at in range(1, 41)]
        with recording_server(_twilio(inbox)) as server:
            backend = _sms_backend(server)
            first = json.loads(backend.list_messages(limit=2))
            self.assertEqual([m["sid"] for m in first["messages"]], ["SM40", "SM39"])
            second = json.loads(backend.list_messages(limit=2, page_token=first["next_page_token"]))
            self.assertEqual([m["sid"] for m in second["messages"]], ["SM38", "SM37"])
            self.assertEqual(server.requests[-1]["query"]["PageToken"], [first["next_page_token"]])
            last = json.loads(backend.list_messages(to="+1BOT", from_="+1AAA", limit=40))
            text = backend.list_messages(limit=40)
            self.assertNotIn("next_page_token", last)
            kept = json.loads(text)
            self.assertLessEqual(len(text), 8000)
            self.assertTrue(kept["truncated"] and 0 < len(kept["messages"]) < 40)
            self.assertEqual({m["body"] for m in kept["messages"]}, {'é"' * 150})


@contextmanager
def _loopback_relay(received: list[list]) -> Iterator[str]:
    """Serve a one-shot Nostr relay on a free port; yield its ws URL.

    The relay appends each client frame to ``received``, acknowledges an
    ``EVENT`` with the NIP-20 ``OK`` reply and closes the connection.
    """

    def handler(connection: ServerConnection) -> None:
        frame = json.loads(connection.recv())
        received.append(frame)
        if frame[0] == "EVENT":
            connection.send(json.dumps(["OK", frame[1]["id"], True, ""]))
        connection.close()

    server = serve(handler, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"ws://127.0.0.1:{server.socket.getsockname()[1]}"
    finally:
        server.shutdown()
        thread.join(timeout=5.0)
        if sys.platform != "win32":
            # websockets 15 ``Server.shutdown`` never closes its shutdown pipe.
            os.close(server.shutdown_watcher)
            os.close(server.shutdown_notifier)


class TestNostrBackend(unittest.TestCase):
    """Tests for NostrChannelBackend bot detection and publish flow."""

    def test_is_from_bot_checks_user_key(self) -> None:
        """is_from_bot must key on the contract key 'user'."""
        from kiss.agents.third_party_agents.nostr.nostr_sea import NostrChannelBackend

        backend = NostrChannelBackend()
        backend._public_key = "botpub123"
        self.assertTrue(backend.is_from_bot({"user": "botpub123"}))
        self.assertFalse(backend.is_from_bot({"user": "someoneelse"}))
        self.assertFalse(backend.is_from_bot({"user": "other", "pubkey": "botpub123"}))

    def test_is_from_bot_falls_back_to_pubkey(self) -> None:
        """Messages without 'user' fall back to the legacy 'pubkey' key."""
        from kiss.agents.third_party_agents.nostr.nostr_sea import NostrChannelBackend

        backend = NostrChannelBackend()
        backend._public_key = "botpub123"
        self.assertTrue(backend.is_from_bot({"pubkey": "botpub123"}))
        self.assertFalse(backend.is_from_bot({"pubkey": "someoneelse"}))

    def test_is_from_bot_without_key_is_false(self) -> None:
        """An unauthenticated backend never claims a message as its own."""
        from kiss.agents.third_party_agents.nostr.nostr_sea import NostrChannelBackend

        backend = NostrChannelBackend()
        self.assertFalse(backend.is_from_bot({"user": ""}))
        self.assertFalse(backend.is_from_bot({}))

    @staticmethod
    def _signed_backend() -> Any:
        """A backend holding a fresh pynostr key pair and no relays yet."""
        import importlib

        from kiss.agents.third_party_agents.nostr.nostr_sea import NostrChannelBackend

        pynostr_key = importlib.import_module("pynostr.key")
        backend = NostrChannelBackend()
        backend._private_key = pynostr_key.PrivateKey()
        backend._public_key = backend._private_key.public_key.hex()
        return backend

    @unittest.skipIf(find_spec("pynostr") is None, "pynostr not installed")
    def test_publish_note_uses_pynostr_relay_manager_flow(self) -> None:
        """publish_note signs a kind-1 event and the RelayManager delivers it to the relay."""
        backend = self._signed_backend()
        received: list[list] = []
        with _loopback_relay(received) as relay_url:
            backend._relays = [relay_url]
            result = json.loads(backend.publish_note("bughunt test note"))
        self.assertTrue(result["ok"], result)
        self.assertEqual(len(received), 1, received)
        kind, event = received[0]
        self.assertEqual(kind, "EVENT")
        self.assertEqual(event["id"], result["event_id"])
        self.assertEqual(event["kind"], 1)
        self.assertEqual(event["content"], "bughunt test note")
        self.assertEqual(event["pubkey"], backend._public_key)

    @unittest.skipIf(find_spec("pynostr") is None, "pynostr not installed")
    def test_publish_note_without_relays_is_refused(self) -> None:
        """With no relay configured nothing can be published, so the note is not 'ok'."""
        backend = self._signed_backend()
        backend._relays = []
        result = json.loads(backend.publish_note("bughunt test note"))
        self.assertFalse(result["ok"], result)
        self.assertEqual(result["error"], "no relays configured")


def test_nostr_relay_edits_are_one_step_on_the_stored_list(isolated_kiss_home: Path) -> None:
    """Two agents' relay edits are both kept; another sign-in's list, or none, is left alone.

    The publish flow's cleanup after a failed publish needs pynostr, which
    cannot be installed for this Python (its ``coincurve`` does not build),
    so only the flows that need no key object are driven here.
    """
    from kiss.agents.third_party_agents._channel_agent_utils import config_lock_path
    from kiss.agents.third_party_agents.nostr.nostr_sea import NostrAgent, _config

    key = "ab" * 32
    _config.save({"private_key": key, "relays": "wss://one", "note": "kept"})
    first, second = NostrAgent()._backend, NostrAgent()._backend
    assert json.loads(second.list_relays())["relays"] == ["wss://one"]
    assert json.loads(first.add_relay("wss://two"))["relays"] == ["wss://one", "wss://two"]
    assert json.loads(second.add_relay("wss://three")) == {
        "ok": True,
        "relays": ["wss://one", "wss://two", "wss://three"],
    }
    assert json.loads(first.remove_relay("wss://one"))["relays"] == ["wss://two", "wss://three"]
    stored = {"private_key": key, "relays": "wss://two,wss://three", "note": "kept"}
    assert _config.load() == stored

    # A list that cannot be stored (its lock file cannot be opened) is not the backend's.
    lock = config_lock_path(_config.path)
    lock.unlink()
    lock.mkdir()
    assert json.loads(first.add_relay("wss://four"))["ok"] is False
    lock.rmdir()
    assert json.loads(first.list_relays())["relays"] == ["wss://two", "wss://three"]
    assert _config.load() == stored

    # The list of another sign-in, and no sign-in, are left as they are.
    refused = {"ok": False, "error": "Not authenticated"}
    _config.save({"private_key": "cd" * 32, "relays": "wss://other"})
    assert json.loads(first.add_relay("wss://four")) == refused
    assert _config.load() == {"private_key": "cd" * 32, "relays": "wss://other"}
    _config.clear()
    assert json.loads(first.remove_relay("wss://two")) == refused
    assert not _config.path.exists()
    assert json.loads(first.list_relays())["relays"] == ["wss://two", "wss://three"]


if __name__ == "__main__":
    unittest.main()
