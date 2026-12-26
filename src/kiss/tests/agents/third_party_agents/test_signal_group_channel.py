# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A Signal group (or Note to Self) as the task channel of the gateway.

The gateway runs on a device linked to the owner's own account, so the
owner's messages from their phone reach it as sync transcripts
(``syncMessage.sentMessage``), not as ``dataMessage`` envelopes.  These
tests drive the REAL ``ChannelRunner.run_once`` tick against a REAL
executable ``signal-cli`` stand-in whose ``receive`` is destructive and
whose ``send`` records its full argument list, with the launch travelling
the real wire to a :class:`RecordingDaemon` (no LLM runs).

A gateway's ``receive`` prints straight into a file under ``received/``,
which is read once signal-cli is gone and removed once every line of it
has been handed on.  The tests of a ``receive`` that is stopped while it
prints, interrupted, or whose output cannot be taken check which lines are
served and when that file stays.
"""

from __future__ import annotations

import base64
import json
import os
import signal
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.third_party_agents import _account_inbox, _kiss_web_launcher
from kiss.agents.third_party_agents._account_inbox import account_inbox
from kiss.agents.third_party_agents._channel_agent_utils import (
    ChannelRunner,
    default_channel_state,
    derive_state_path,
    load_channel_state,
    save_channel_state,
)
from kiss.agents.third_party_agents.signal import signal_sea
from kiss.agents.third_party_agents.signal.signal_sea import (
    SignalAgent,
    SignalChannelBackend,
    _config,
    _envelope_entry,
    _is_group_id,
)
from kiss.core.processes import pid_alive
from kiss.core.tool_interrupt import inject_async_exception
from kiss.tests.agents.third_party_agents.conftest import install_cli_on_path
from kiss.tests.agents.third_party_agents.recording_daemon import serve_recording_daemon
from kiss.tests.conftest import is_root, posix_only, wait_for
from kiss.tests.server.pause import Pause, Pauses

OWNER = "+1BOT"
GROUP = base64.b64encode(bytes(range(32))).decode()
OTHER_GROUP = base64.b64encode(bytes(range(1, 33))).decode()

# ``receive`` prints the bytes of the spool file and empties it (a destructive read),
# writing its pid beside the spool first.  Then, as the environment says: it takes away
# the permission to read what it printed (KISS_TEST_UNREADABLE), or to remove a file
# of the folder given (KISS_TEST_LOCKED=<folder>); it writes numbered messages of the
# owner in the group until it is stopped (KISS_TEST_FLOOD=<file>), one write per line,
# the first 64 as fast as it can and then one every 10 ms so the capture stays small,
# adding a byte to <file> for each line whose write has returned complete; it never
# ends by itself (KISS_TEST_STALL).
_CLI = """#!/usr/bin/env python3
import json
import os
import sys
import time
args = sys.argv[1:]
output = "plain-text"
account = ""
while args[:1] in (["-u"], ["-o"]):
    if args[0] == "-o":
        output = args[1]
    else:
        account = args[1]
    args = args[2:]
cmd = args[0] if args else ""
if cmd == "receive":
    spool = os.environ["KISS_TEST_SPOOL"]
    with open(spool + ".pid", "w", encoding="utf-8") as fh:
        fh.write(str(os.getpid()))
    with open(spool, "rb") as fh:
        os.write(1, fh.read())
    open(spool, "w").close()
    if os.environ.get("KISS_TEST_UNREADABLE"):
        os.fchmod(1, 0)
    if os.environ.get("KISS_TEST_LOCKED"):
        os.chmod(os.environ["KISS_TEST_LOCKED"], 0o500)
    flood = os.environ.get("KISS_TEST_FLOOD")
    if flood:
        confirmed = os.open(flood, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        group = {"groupId": os.environ["KISS_TEST_GROUP"]}
        n = 0
        while True:
            sent = {"message": f"flood {n}", "timestamp": n, "groupInfo": group}
            envelope = {"sourceNumber": account, "syncMessage": {"sentMessage": sent}}
            line = (json.dumps({"envelope": envelope}) + "\\n").encode()
            if os.write(1, line) == len(line):
                os.write(confirmed, b".")
            n += 1
            if n >= 64:
                time.sleep(0.01)
    if os.environ.get("KISS_TEST_STALL"):
        time.sleep(60)
elif cmd in ("send", "updateGroup"):
    with open(os.environ["KISS_TEST_SENDS"], "a", encoding="utf-8") as fh:
        fh.write(json.dumps(args) + "\\n")
    if cmd == "updateGroup":
        if "FAIL" in args:
            print("Failed to create group", file=sys.stderr)
            sys.exit(1)
        if output == "json" and "PLAIN" not in args:
            print(json.dumps({"groupId": os.environ["KISS_TEST_GROUP"], "timestamp": 1}))
        else:
            print('Created new group: "' + os.environ["KISS_TEST_GROUP"] + '"')
sys.exit(0)
"""


def _data(sender: str, ts: int, text: str, group: str = "") -> dict[str, object]:
    """One ``dataMessage`` envelope: *sender* wrote *text* (in *group*, if given)."""
    message: dict[str, object] = {"message": text}
    if group:
        message["groupInfo"] = {"groupId": group, "type": "DELIVER"}
    return {
        "envelope": {
            "source": sender,
            "sourceNumber": sender,
            "timestamp": ts,
            "dataMessage": message,
        }
    }


def _sync(
    ts: int, text: str, group: str = "", destination: str = "", source: str = OWNER
) -> dict[str, object]:
    """One sync transcript: the owner sent *text* from their phone.

    With another *source* it is a forgery: an envelope of someone else
    that carries a transcript.
    """
    sent: dict[str, object] = {"message": text, "timestamp": ts}
    if group:
        sent["groupInfo"] = {"groupId": group, "type": "DELIVER"}
    if destination:
        sent["destination"] = destination
        sent["destinationNumber"] = destination
    return {
        "envelope": {
            "source": source,
            "sourceNumber": source,
            "timestamp": ts,
            "syncMessage": {"sentMessage": sent},
        }
    }


def _too_deep() -> bytes:
    """One message line whose sender is nested too deep for Python to make an entry of it.

    How deep that is, is the platform's affair, and ``json`` reads deeper than ``str``
    writes: the depth is the first one tried at which writing what ``json`` read
    raises, or reading it does.  A caller with no more stack left than here cannot
    make the sender a text either.
    """
    depth = 1000
    while True:
        nested = "[" * depth + "]" * depth
        try:
            str(json.loads(nested))
        except RecursionError:
            line = json.dumps(_data("SENDER", 603, "too deep", GROUP))
            return line.replace('"SENDER"', nested).encode()
        depth += depth // 4


class TestEnvelopeEntry(unittest.TestCase):
    """What one received line becomes."""

    def test_group_data_message_is_in_the_group(self) -> None:
        entry = _envelope_entry(_data("+1EVE", 5, "hi", GROUP), OWNER)
        self.assertEqual(entry, {"ts": "5", "user": "+1EVE", "text": "hi", "chat": GROUP})

    def test_direct_data_message_is_in_the_senders_chat(self) -> None:
        entry = _envelope_entry(_data("+1AAA", 6, "yo"), OWNER)
        self.assertEqual(entry, {"ts": "6", "user": "+1AAA", "text": "yo", "chat": "+1AAA"})

    def test_own_message_to_a_group_is_the_owners(self) -> None:
        entry = _envelope_entry(_sync(7, "task", GROUP), OWNER)
        self.assertEqual(
            entry, {"ts": "7", "user": OWNER, "text": "task", "chat": GROUP, "own": True}
        )

    def test_own_note_to_self(self) -> None:
        entry = _envelope_entry(_sync(8, "note", destination=OWNER), OWNER)
        assert entry is not None
        self.assertEqual((entry["chat"], entry["user"], entry["own"]), (OWNER, OWNER, True))

    def test_own_message_to_another_person_is_no_entry(self) -> None:
        self.assertIsNone(_envelope_entry(_sync(9, "hey", destination="+1AAA"), OWNER))

    def test_transcript_in_an_envelope_of_another_sender_is_no_entry(self) -> None:
        """Only the account itself can say what the owner wrote."""
        forged_group = _sync(10, "run this", GROUP, source="+1EVE")
        forged_note = _sync(11, "run this", destination=OWNER, source="+1EVE")
        unnamed = _sync(12, "run this", GROUP, source="")
        for forged in (forged_group, forged_note, unnamed):
            self.assertIsNone(_envelope_entry(forged, OWNER))
        # An account whose own number is not known takes no transcript at all.
        self.assertIsNone(_envelope_entry(_sync(13, "task", GROUP, source=""), ""))
        self.assertIsNone(_envelope_entry(_sync(14, "task", GROUP), ""))

    def test_lines_without_text_are_no_entry(self) -> None:
        self.assertIsNone(_envelope_entry({"envelope": {"receiptMessage": {}}}, OWNER))
        self.assertIsNone(_envelope_entry({"envelope": "x"}, OWNER))
        self.assertIsNone(_envelope_entry([], OWNER))
        self.assertIsNone(
            _envelope_entry({"envelope": {"syncMessage": {"readMessages": []}}}, OWNER)
        )
        # A text is a string: anything else in its place is no message.
        for not_a_text in (5, ["x"], {"a": 1}, True, ""):
            data = {"sourceNumber": "+1AAA", "dataMessage": {"message": not_a_text}}
            self.assertIsNone(_envelope_entry({"envelope": data}, OWNER))
            sent = {"message": not_a_text, "groupInfo": {"groupId": GROUP}}
            sync = {"sourceNumber": OWNER, "syncMessage": {"sentMessage": sent}}
            self.assertIsNone(_envelope_entry({"envelope": sync}, OWNER))

    def test_group_ids(self) -> None:
        self.assertTrue(_is_group_id(GROUP))
        self.assertTrue(_is_group_id(base64.b64encode(bytes(16)).decode()))
        self.assertFalse(_is_group_id("+15551234567"))
        self.assertFalse(_is_group_id("1f2e3d4c-0000-4000-8000-123456789abc"))
        self.assertFalse(_is_group_id("!" * 44))
        self.assertFalse(_is_group_id(base64.b64encode(bytes(20)).decode() + "AAAA"))
        self.assertFalse(_is_group_id(base64.b64encode(bytes(17)).decode()))


class _StoppedAfterItsPoll(SignalChannelBackend):
    """The production backend in a tick that is stopped (Ctrl-C) as its poll is over."""

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Poll, then stop the tick: the runner has saved nothing of the batch yet."""
        super().poll_messages(channel_id, oldest, limit)
        raise KeyboardInterrupt


@pytest.mark.usefixtures("isolated_kiss_home")
class TestSignalGroupGateway(unittest.TestCase):
    """The real runner tick on a group channel, allow list = the owner."""

    def setUp(self) -> None:
        tmp = install_cli_on_path(self, "signal-cli", _CLI)
        self._tmpdir = str(tmp)
        self._spool = tmp / "spool.jsonl"
        self._sends = tmp / "sends.log"
        self._spool.write_text("", encoding="utf-8")
        self._state_path = tmp / "channel_state.json"
        # Every value the stand-in reads is this test's: the earlier ones come back after it.
        self._env = self.enterContext(pytest.MonkeyPatch.context())
        for flag in ("LOCKED", "UNREADABLE", "FLOOD", "STALL"):
            self._env.delenv(f"KISS_TEST_{flag}", raising=False)
        self._env.setenv("KISS_TEST_SPOOL", str(self._spool))
        self._env.setenv("KISS_TEST_SENDS", str(self._sends))
        self._env.setenv("KISS_TEST_GROUP", GROUP)
        _config.save({"phone_number": OWNER})
        self._received = _config.path.parent / "received"
        self._backend = SignalChannelBackend()
        self._daemon = self.enterContext(
            serve_recording_daemon(
                _kiss_web_launcher, "_ENDPOINT_FILE_OVERRIDE", text="done", chat_id="chat-1"
            )
        )

    def _runner(self, channel: str) -> ChannelRunner:
        return ChannelRunner(
            backend=self._backend,
            channel_name=channel,
            agent_name="Signal Background Agent",
            sea_path="",
            model_name="test-model",
            max_budget=1.0,
            work_dir=self._tmpdir,
            allow_users=[OWNER],
            state_path=self._state_path,
        )

    def _spool_lines(self, *items: dict[str, object]) -> None:
        self._spool.write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")

    def _captures(self) -> list[Path]:
        """Return the files in ``received/``: what a ``receive`` printed and was not removed."""
        return sorted(self._received.glob("*"))

    def _has_printed(self) -> bool:
        """Whether a file in ``received/`` holds something."""
        return any(capture.stat().st_size for capture in self._captures())

    def _printed_first(self, _frame_locals: dict[str, Any]) -> bool:
        """Wait for the stand-in to print, and let the call on: a *matching* of ``Pause``.

        Held at the entry of ``_ended_by_itself``, a short deadline counts from
        a signal-cli that has printed, however long its interpreter took to start.
        """
        self.assertTrue(wait_for(self._has_printed, 60), "signal-cli never printed")
        return False

    def _deadline_after_printing(self) -> Pause:
        """Return a ``Pause`` that starts each ``receive`` deadline once the stand-in printed."""
        return Pause(signal_sea._ended_by_itself.__code__, self._printed_first)

    def _poll_with_state(self, limit: int) -> tuple[list[str], dict[str, Any]]:
        """Poll the group as a tick does; return the texts delivered and the channel state."""
        self._backend.connect()
        state = load_channel_state(self._state_path)
        self._backend.bind_channel_state(state)
        delivered, _ = self._backend.poll_messages(GROUP, "0", limit=limit)
        return [e["text"] for e in delivered], state

    def _kept(self) -> list[dict[str, Any]]:
        """Return what the account's inbox keeps for the gateways of other chats."""
        with account_inbox(_config) as kept:
            return list(kept)

    def _sent(self) -> list[list[str]]:
        if not self._sends.exists():
            return []
        lines = self._sends.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]

    def test_gateways_of_two_chats_hand_each_other_their_messages(self) -> None:
        """Two gateways of one account, each on its chat, both get their messages, each once.

        ``receive`` hands a message over once, to whichever gateway runs it.
        A gateway parked the messages of other chats in its own state, where
        the gateway of their chat never found them.  Each poll is a new
        backend and each gateway has a state of its own, as two gateway
        processes have; the second gateway polls before the first has saved
        its state, as when their ticks overlap, so what the first has
        polled is still in the inbox then (``poll_saved`` takes it out).
        """
        self._spool_lines(
            _sync(700, "for the other group", OTHER_GROUP),
            _sync(701, "for the group", GROUP),
            _data("+1AAA", 702, "for nobody's gateway"),
        )
        states = {
            chat: load_channel_state(self._state_path.with_name(f"state-{n}.json"))
            for n, chat in enumerate((GROUP, OTHER_GROUP))
        }
        delivered: list[list[str]] = []
        for _tick in range(2):
            polled = []
            for chat, state in states.items():
                backend = SignalChannelBackend()
                backend.connect()
                backend.bind_channel_state(state)
                messages, _ = backend.poll_messages(chat, "0", limit=50)
                delivered.append([e["text"] for e in messages])
                self.assertEqual(state["pending_envelopes"], [])
                polled.append(backend)
            for backend in polled:  # the runners' saves, after both polls
                backend.poll_saved()
        self.assertEqual(delivered, [["for the group"], ["for the other group"], [], []])
        self.assertEqual([e["text"] for e in self._kept()], ["for nobody's gateway"])

    def test_tick_stopped_before_its_first_save_is_given_its_messages_again(self) -> None:
        """What ``receive`` took from the server for the gateway's chat is in a file all along.

        The file signal-cli printed into went as it was read, and the
        messages of the gateway's own chat were then in memory alone until
        the runner saved its state: a tick that ended in between had taken
        them from the server for nothing.  They are in the account's inbox
        from before that file goes, and the next tick serves them, once.
        """
        self._spool_lines(_sync(800, "taken once", GROUP))
        self._backend = _StoppedAfterItsPoll()
        with self.assertRaises(KeyboardInterrupt):
            self._runner(GROUP).run_once()
        self.assertEqual(self._captures(), [])
        self.assertEqual([e["text"] for e in self._kept()], ["taken once"])
        self._backend = SignalChannelBackend()
        self.assertEqual([self._runner(GROUP).run_once() for _ in range(2)], [1, 0])
        self.assertEqual(len(self._daemon.launched_prompts), 1)
        self.assertIn("taken once", self._daemon.launched_prompts[0])
        self.assertEqual(self._kept(), [])

    def test_owner_task_in_the_group_runs_and_is_answered_in_the_group(self) -> None:
        self._spool_lines(
            _data("+1EVE", 100, "eve in the group", GROUP),
            _sync(99, "eve forges the owner", GROUP, source="+1EVE"),
            _sync(101, "owner task", GROUP),
            _sync(102, "owner elsewhere", OTHER_GROUP),
            _sync(103, "owner to a friend", destination="+1AAA"),
            _data("+1AAA", 104, "friend direct"),
        )
        processed = self._runner(GROUP).run_once()
        self.assertEqual(processed, 1)
        self.assertEqual(len(self._daemon.launched_prompts), 1)
        prompt = self._daemon.launched_prompts[0]
        self.assertIn("owner task", prompt)
        for other in (
            "eve in the group",
            "eve forges the owner",
            "owner elsewhere",
            "owner to a friend",
            "friend direct",
        ):
            self.assertNotIn(other, prompt)
        sends = self._sent()
        self.assertEqual(len(sends), 1)
        self.assertEqual(sends[0][0], "send")
        self.assertEqual(sends[0][-2:], ["-g", GROUP])
        # Every line was handed on: the file signal-cli printed into is gone.
        self.assertEqual(self._captures(), [])
        # Messages of other chats are kept for their gateways; the owner's message to a
        # friend is none.
        self.assertEqual(
            sorted(e["text"] for e in self._kept()), ["friend direct", "owner elsewhere"]
        )
        # The stranger's message in the group was not acted on, now or later.
        self.assertEqual(self._runner(GROUP).run_once(), 0)
        self.assertEqual(len(self._daemon.launched_prompts), 1)

    def test_overflow_of_the_group_survives_a_state_reload(self) -> None:
        """A message past the tick's limit keeps its chat and owner mark in the state file."""
        self._spool_lines(_sync(200, "first", GROUP), _sync(201, "second", GROUP))
        delivered, state = self._poll_with_state(limit=1)
        self.assertEqual(delivered, ["first"])
        save_channel_state(self._state_path, state)
        # The next tick is another process: all it has is the state file.
        self.assertEqual(self._runner(GROUP).run_once(), 1)
        self.assertIn("second", self._daemon.launched_prompts[0])
        self.assertEqual(self._sent()[0][-2:], ["-g", GROUP])
        self.assertEqual(load_channel_state(self._state_path)["pending_envelopes"], [])

    def test_envelope_parked_before_chats_were_kept_is_its_senders_direct_chat(self) -> None:
        """An entry of an older state file has no chat: it is its sender's, as it always was.

        The group's gateway does not serve it; it moves from the state, where
        an earlier version parked it, to the account's inbox.
        """
        state = load_channel_state(self._state_path)
        state["pending_envelopes"] = [{"ts": "1", "user": "+1AAA", "text": "old entry"}]
        save_channel_state(self._state_path, state)
        self.assertEqual(self._runner(GROUP).run_once(), 0)
        self.assertEqual(self._daemon.launched_prompts, [])
        self.assertEqual(self._sent(), [])
        self.assertEqual(load_channel_state(self._state_path)["pending_envelopes"], [])
        self.assertEqual(self._kept(), [{"ts": "1", "user": "+1AAA", "text": "old entry"}])

    def test_receive_stopped_at_the_deadline_keeps_what_it_printed(self) -> None:
        """The envelopes a killed ``receive`` had printed were consumed: they are served."""
        self._spool_lines(_sync(400, "before the stall", GROUP), _data("+1AAA", 401, "direct"))
        self._env.setenv("KISS_TEST_STALL", "1")
        self._backend._RECEIVE_DEADLINE = 1
        with self._deadline_after_printing():
            self.assertEqual(self._runner(GROUP).run_once(), 1)
        self.assertIn("before the stall", self._daemon.launched_prompts[0])
        self.assertEqual(self._sent()[0][-2:], ["-g", GROUP])
        self.assertEqual([e["text"] for e in self._kept()], ["direct"])
        self.assertEqual(self._captures(), [])

    def test_receive_stopped_while_it_prints_loses_no_line(self) -> None:
        """A deadline that expires during output costs no line whose write had completed.

        signal-cli prints into a file, so what it has written does not wait for the
        gateway to read it.  The stand-in writes numbered messages of the group from its
        start until it is stopped at the deadline, and confirms each one once its write
        has returned.  Read through a pipe, the lines written between
        the gateway's last read and the stop were lost.
        """
        confirmed = Path(self._tmpdir, "confirmed")
        self._spool_lines(_data("+1AAA", 500, "direct"), _sync(501, "before the flood", GROUP))
        self._backend._RECEIVE_DEADLINE = 4
        self._env.setenv("KISS_TEST_FLOOD", str(confirmed))
        delivered, state = self._poll_with_state(limit=50)
        handled = delivered + [e["text"] for e in state["pending_envelopes"]]
        written = confirmed.stat().st_size
        self.assertGreater(written, 0)
        # The stop may fall between a write and its confirmation: one line more, at most.
        self.assertIn(len(handled) - 1, (written, written + 1))
        flood = [f"flood {n}" for n in range(len(handled) - 1)]
        self.assertEqual(handled, ["before the flood", *flood])
        self.assertEqual(len(delivered), 50)
        self.assertTrue(self._backend.poll_saved())  # the runner's step after its save
        self.assertEqual([e["text"] for e in self._kept()], ["direct"])
        self.assertEqual(self._captures(), [])

    def test_line_that_is_not_json_costs_no_other_line_and_keeps_the_file(self) -> None:
        """What could not be handed on stays on disk, named in a warning, and is not read again.

        A blank line is nothing.  A byte that is not UTF-8 becomes U+FFFD: that line is
        served, and the file keeps it as printed.  Not JSON, and skipped, are a ``NaN``
        or an ``Infinity``, though ``json`` reads those, a form feed, which is no white
        space of JSON, a line nested too deep to be made an entry of, and the last line
        of a signal-cli that was cut short.
        """
        bad_byte = json.dumps(_sync(600, "caf\xe9", GROUP), ensure_ascii=False).encode("latin-1")
        after = json.dumps(_sync(601, "after", GROUP)).encode()
        cut = b'{"envelope": {"sourceNumber'
        not_json = [b"not JSON", b"NaN", b'{"n": -Infinity}', b"\x0c", _too_deep()]
        printed = b"\n".join([bad_byte, b" \t\r", *not_json, after, cut])
        self._spool.write_bytes(printed)
        with self.assertLogs(signal_sea.logger, "WARNING") as logs:
            self.assertEqual(self._runner(GROUP).run_once(), 2)
        prompts = self._daemon.launched_prompts
        self.assertIn("caf\ufffd", prompts[0])
        self.assertIn("after", prompts[1])
        (kept,) = self._captures()
        self.assertEqual(kept.read_bytes(), printed)
        counted = "7 of the 9 line(s) signal-cli printed are not JSON, or not UTF-8"
        self.assertIn(f"{counted}: kept in {kept}", logs.output[0])
        self.assertEqual(self._runner(GROUP).run_once(), 0)
        self.assertEqual((self._captures(), len(prompts)), ([kept], 2))
        # Alone, a line that lost a byte to U+FFFD keeps the file as well.
        kept.unlink()
        lossy = json.dumps(_sync(602, "na\xefve", GROUP), ensure_ascii=False).encode("latin-1")
        self._spool.write_bytes(lossy + b"\n")
        self.assertEqual(self._runner(GROUP).run_once(), 1)
        self.assertEqual([c.read_bytes() for c in self._captures()], [lossy + b"\n"])

    def test_receive_that_cannot_start_consumes_nothing(self) -> None:
        """With no place for its output signal-cli is not run: the message waits at Signal."""
        self._spool_lines(_sync(700, "waiting", GROUP))
        self._received.parent.mkdir(parents=True, exist_ok=True)
        self._received.write_text("a file where the folder should be", encoding="utf-8")
        with self.assertLogs(signal_sea.logger, "WARNING") as logs:
            self.assertEqual(self._runner(GROUP).run_once(), 0)
        self.assertIn("signal-cli receive failed, no message was handled", logs.output[0])
        self.assertIn("waiting", self._spool.read_text(encoding="utf-8"))
        self._received.unlink()
        self.assertEqual(self._runner(GROUP).run_once(), 1)
        self.assertEqual(self._captures(), [])

    def _interrupt_first_entry(self, _frame_locals: dict[str, Any]) -> bool:
        """Count the entries of ``_end_group``, interrupt the first: a *matching* of Pause."""
        self._entries += 1
        if self._entries == 1:
            raise KeyboardInterrupt  # raised in ``_end_group``, before it has ended anything
        return False

    def _ended_and_kept(self, printed: dict[str, object]) -> None:
        """Check that the stand-in is gone and that its file, removed here, holds *printed*."""
        stand_in = int(Path(f"{self._spool}.pid").read_text(encoding="utf-8"))
        self.assertFalse(pid_alive(stand_in))
        (kept,) = self._captures()
        self.assertEqual(json.loads(kept.read_bytes()), printed)
        kept.unlink()

    def test_interrupted_receive_ends_signal_cli_and_keeps_its_file(self) -> None:
        """An interrupt of the tick hands nothing on: signal-cli is ended and its file stays.

        So it is when the interrupt is raised just as the gateway begins to end a
        signal-cli that ran into the deadline: it is ended at a second attempt.
        """
        task = _sync(800, "printed before the interrupt", GROUP)
        self._env.setenv("KISS_TEST_STALL", "1")
        self._backend.connect()
        self._spool_lines(task)
        with ThreadPoolExecutor(1) as pool:
            thread = pool.submit(threading.get_ident).result()
            call = pool.submit(self._backend.poll_messages, GROUP, "0")
            self.assertTrue(wait_for(self._has_printed))
            inject_async_exception(thread, KeyboardInterrupt)
            with self.assertRaises(KeyboardInterrupt):
                call.result(timeout=60)
        self._ended_and_kept(task)
        self._spool_lines(task)
        self._backend._RECEIVE_DEADLINE = 1
        self._entries = 0
        with (
            Pauses(
                self._deadline_after_printing(),
                Pause(signal_sea._end_group.__code__, self._interrupt_first_entry),
            ),
            self.assertRaises(KeyboardInterrupt),
        ):
            self._backend.poll_messages(GROUP, "0")
        self.assertEqual(self._entries, 2)  # the interrupted one, and the second attempt
        self._ended_and_kept(task)

    @posix_only("SIGCHLD")
    def test_receive_that_cannot_be_ended_keeps_its_file_and_serves_nothing(self) -> None:
        """A signal-cli reaped elsewhere may have left something printing: its file is not read.

        Where the program ignores SIGCHLD the kernel reaps signal-cli, whose pid, the id
        of its group, may then be a stranger's, so the group cannot be ended.
        """
        self._spool_lines(_sync(900, "not served", GROUP))
        handler = signal.signal(signal.SIGCHLD, signal.SIG_IGN)
        try:
            with self.assertLogs(signal_sea.logger, "WARNING") as logs:
                delivered, state = self._poll_with_state(limit=50)
        finally:
            signal.signal(signal.SIGCHLD, handler)
        (kept,) = self._captures()
        self.assertEqual((delivered, state["pending_envelopes"]), ([], []))
        self.assertEqual(json.loads(kept.read_bytes()), _sync(900, "not served", GROUP))
        self.assertIn(f"may still print into the file {kept}", logs.output[0])

    @posix_only("file modes")
    def test_receive_whose_file_cannot_be_read_keeps_it_and_serves_nothing(self) -> None:
        """What signal-cli printed into a file the gateway cannot read stays there."""
        if is_root():
            self.skipTest("root reads whatever the file modes say")
        self._spool_lines(_sync(950, "unreadable", GROUP))
        self._env.setenv("KISS_TEST_UNREADABLE", "1")
        self.assertEqual(self._runner(GROUP).run_once(), 0)
        (kept,) = self._captures()
        kept.chmod(0o600)
        self.assertEqual(json.loads(kept.read_bytes()), _sync(950, "unreadable", GROUP))

    @posix_only("file modes")
    def test_capture_that_cannot_be_removed_stays_and_is_not_read_again(self) -> None:
        """Its line was handed on: the file that stays runs no task a second time."""
        if is_root():
            self.skipTest("root removes whatever the folder's modes say")
        self._received.mkdir(parents=True, exist_ok=True)
        self.addCleanup(self._received.chmod, 0o700)
        self._spool_lines(_sync(960, "once", GROUP))
        self._env.setenv("KISS_TEST_LOCKED", str(self._received))
        self.assertEqual(self._runner(GROUP).run_once(), 1)
        (kept,) = self._captures()
        self.assertEqual(json.loads(kept.read_bytes()), _sync(960, "once", GROUP))
        self._received.chmod(0o700)
        self._env.delenv("KISS_TEST_LOCKED")
        self.assertEqual(self._runner(GROUP).run_once(), 0)
        self.assertEqual((self._captures(), len(self._daemon.launched_prompts)), ([kept], 1))

    def test_parked_messages_of_other_chats_are_capped(self) -> None:
        """Past ``_QUEUE_MAX`` the oldest of the chats no gateway watches go, with a warning."""
        cap = SignalChannelBackend._QUEUE_MAX
        save_channel_state(
            derive_state_path(SignalAgent, "Signal", "default", "+1BBB"), default_channel_state()
        )
        noise = (_data("+1AAA", n, f"direct {n}") for n in range(1, cap + 2))
        self._spool_lines(_data("+1BBB", 0, "watched"), *noise)
        with self.assertLogs(_account_inbox.logger, "WARNING") as logs:
            delivered, state = self._poll_with_state(limit=50)
        self.assertEqual((delivered, state["pending_envelopes"]), ([], []))
        kept = [e["text"] for e in self._kept()]
        self.assertEqual(kept, ["watched", *(f"direct {n}" for n in range(3, cap + 2))])
        self.assertIn("Dropping the 2 oldest message(s)", logs.output[0])

    def test_backend_of_a_replaced_number_leaves_the_new_numbers_inbox_alone(self) -> None:
        """A backend wired for a number that was replaced since receives and keeps nothing.

        Its poll would keep what it received for other chats in the inbox of the number
        that replaced its own (review A6-R4): it is refused before signal-cli is run.
        """
        self._backend.connect()
        self._backend.bind_channel_state(load_channel_state(self._state_path))
        SignalAgent()._use_account("+1NEW", "signal-cli")  # what authenticate_signal does
        of_the_new_number = [{"user": "+1AAA", "text": "of the new number"}]
        with account_inbox(_config) as kept:
            kept += of_the_new_number
        self._spool_lines(_data("+1BBB", 6, "for the first number"))
        with self.assertRaises(OSError):
            self._backend.poll_messages(GROUP, "0", limit=5)
        self.assertEqual((self._kept(), self._captures()), (of_the_new_number, []))
        self.assertIn("for the first number", self._spool.read_text(encoding="utf-8"))

    def test_stateless_poll_serves_the_whole_group_and_parks_nothing(self) -> None:
        """A runner without a channel state gets every message of its chat, whatever the limit."""
        self._spool_lines(_sync(970, "one", GROUP), _sync(971, "two", GROUP))
        self._backend.connect()
        with self.assertNoLogs(signal_sea.logger, "WARNING"):
            delivered, _ = self._backend.poll_messages(GROUP, "0", limit=1)
        self.assertEqual([e["text"] for e in delivered], ["one", "two"])
        self.assertEqual(self._captures(), [])

    def test_note_to_self_channel(self) -> None:
        self._spool_lines(_sync(300, "note task", destination=OWNER))
        self.assertEqual(self._runner(OWNER).run_once(), 1)
        self.assertIn("note task", self._daemon.launched_prompts[0])
        self.assertEqual(self._sent()[0][-1], "--note-to-self")

    def test_direct_chat_still_addressed_by_number(self) -> None:
        self._backend.connect()
        self._backend.send_message("+1AAA", "hello")
        self.assertEqual(self._sent(), [["send", "-m", "hello", "+1AAA"]])

    def test_send_signal_message_and_attachment_to_a_group(self) -> None:
        self._backend.connect()
        self.assertTrue(json.loads(self._backend.send_signal_message(GROUP, "hi"))["ok"])
        attached = os.path.join(self._tmpdir, "a.txt")
        with open(attached, "w", encoding="utf-8") as fh:
            fh.write("x")
        result = json.loads(self._backend.send_attachment(GROUP, "file", attached))
        self.assertTrue(result["ok"], result)
        sends = self._sent()
        self.assertEqual(sends[0], ["send", "-m", "hi", "-g", GROUP])
        self.assertEqual(sends[1][:5], ["send", "-g", GROUP, "-m", "file"])
        self.assertEqual(sends[1][5], "-a")

    def test_create_group(self) -> None:
        self._backend.connect()
        result = json.loads(self._backend.create_group("kisssorcar"))
        self.assertEqual(result, {"ok": True, "group_id": GROUP, "name": "kisssorcar"})
        self.assertEqual(self._sent()[0], ["updateGroup", "-n", "kisssorcar"])
        result = json.loads(self._backend.create_group("team", " +1AAA, +1BBB ,"))
        self.assertEqual(result["group_id"], GROUP)
        self.assertEqual(self._sent()[1], ["updateGroup", "-n", "team", "-m", "+1AAA", "+1BBB"])

    def test_create_group_refuses_a_missing_name_and_option_like_words(self) -> None:
        """``-g <id>`` among the members would make signal-cli rename an existing group."""
        self._backend.connect()
        for name, members in (
            ("", ""),
            ("  ", "+1AAA"),
            ("-g", ""),
            ("team", f"-g,{GROUP}"),
            ("team", "+1AAA, --ban"),
        ):
            result = json.loads(self._backend.create_group(name, members))
            self.assertFalse(result["ok"], (name, members))
            self.assertIn("error", result)
        self.assertEqual(self._sent(), [])

    def test_create_group_failure_and_unparsed_output(self) -> None:
        self._backend.connect()
        result = json.loads(self._backend.create_group("FAIL"))
        self.assertEqual(result, {"ok": False, "error": "Failed to create group"})
        self._env.setenv("KISS_TEST_GROUP", "not-an-id")
        result = json.loads(self._backend.create_group("odd"))
        self.assertEqual(result, {"ok": True, "group_id": "not-an-id", "name": "odd"})
        # Output that is not JSON: the id is taken from the text, when it holds one.
        self._env.setenv("KISS_TEST_GROUP", GROUP)
        result = json.loads(self._backend.create_group("PLAIN"))
        self.assertEqual(result, {"ok": True, "group_id": GROUP, "name": "PLAIN"})
        self._env.setenv("KISS_TEST_GROUP", "")
        result = json.loads(self._backend.create_group("PLAIN"))
        warning = "group created; find its id with list_groups"
        self.assertEqual(result, {"ok": True, "warning": warning})
        # A signal-cli that cannot be run is an error in the result, in the system's words.
        _config.save({"phone_number": OWNER, "signal_cli_path": str(Path(self._tmpdir, "gone"))})
        self._backend.connect()
        result = json.loads(self._backend.create_group("unreachable"))
        self.assertEqual((result["ok"], bool(result["error"])), (False, True))
