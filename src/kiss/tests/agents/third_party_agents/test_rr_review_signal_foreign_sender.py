# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end runner tests for Signal's foreign-sender handling.

Review finding: ``poll_messages`` used to return ALL envelopes of the
destructive ``signal-cli receive`` while the ChannelRunner (with no
``--allow-users``) handled every sender and sent the reply to the
CONFIGURED contact — acting on unintended senders and leaking replies
across contacts.

These tests drive the REAL ``ChannelRunner.run_once`` tick (connect →
poll → allow-list → handle → reply) against a REAL executable
``signal-cli`` stand-in program whose ``receive`` is genuinely destructive
(it truncates its spool file) and whose ``send`` records every
recipient.  The runner is the real ``ChannelRunner``: its
``_launch_task`` travels the real wire (``run_agent_via_kiss_web`` →
``sorcar.run``) to a :class:`RecordingDaemon` that records every ``run``
command and answers with a scripted result, so no LLM runs.
"""

from __future__ import annotations

import inspect
import json
import shutil
import unittest
from functools import partial
from types import CodeType
from typing import Any

import pytest

from kiss.agents.sorcar.channel_workspace import use_workspace
from kiss.agents.third_party_agents import _kiss_web_launcher
from kiss.agents.third_party_agents._account_inbox import INBOX_FILE, account_inbox
from kiss.agents.third_party_agents._channel_agent_utils import (
    ChannelRunner,
    derive_state_path,
    load_channel_state,
    save_channel_state,
    state_changes,
)
from kiss.agents.third_party_agents.signal.signal_sea import (
    SignalAgent,
    SignalChannelBackend,
    _config,
)
from kiss.tests.agents.third_party_agents.conftest import install_cli_on_path
from kiss.tests.agents.third_party_agents.muse_test_utils import tools_by_name
from kiss.tests.agents.third_party_agents.recording_daemon import serve_recording_daemon
from kiss.tests.conftest import IS_WINDOWS
from kiss.tests.server.pause import Pause

# A Python program (not a shell script) so the same stand-in runs on
# Windows, where ``install_cli_script`` adds the ``.cmd`` shim.
_SPOOL_CLI = """#!/usr/bin/env python3
import os
import sys
args = sys.argv[1:]
while args[:1] in (["--config"], ["-u"], ["-o"]):
    args = args[2:]
cmd = args[0] if args else ""
if cmd == "receive":
    spool = os.environ["KISS_TEST_SPOOL"]
    with open(spool, encoding="utf-8") as fh:
        sys.stdout.write(fh.read())
    open(spool, "w").close()
elif cmd == "send":
    with open(os.environ["KISS_TEST_SENDS"], "a", encoding="utf-8") as fh:
        fh.write(args[-1] + "\\n")
    sys.exit(int(os.environ.get("KISS_TEST_SEND_EXIT", "0")))
sys.exit(0)
"""


def _envelope(sender: str, ts: int, text: str) -> str:
    """Build one signal-cli JSON envelope line."""
    return json.dumps(
        {
            "envelope": {
                "source": sender,
                "timestamp": ts,
                "dataMessage": {"message": text},
            }
        }
    )


def _stop(frame_locals: dict[str, Any]) -> bool:
    """A *matching* of :class:`Pause` that stops the tick at the entry, as a Stop of the daemon."""
    raise KeyboardInterrupt


# What the account added under a deleted one's name keeps for the gateway of the chat +1AAA.
_NEW_ACCOUNT_KEEPS = [{"ts": "900", "user": "+1AAA", "text": "to the new one", "chat": "+1AAA"}]


def _replace_account(second_only: bool, frame_locals: dict[str, Any]) -> bool:
    """Delete the bound account and add another under its name; a *matching* that holds nothing.

    Once, at the entry it watches (with *second_only*, the one whose ``msg`` is
    the second of the batch): the folder goes as the account's deletion removes
    it, and the new account has its own sign-in and a message in its inbox.
    """
    old = (_config.load() or {}).get("phone_number") == "+1BOT"
    if not old or (second_only and frame_locals["msg"]["text"] != "second"):
        return False
    with state_changes():
        shutil.rmtree(_config.account_path())
    _config.save({"phone_number": "+1NEW"})
    _config.account_path(INBOX_FILE).write_text(json.dumps(_NEW_ACCOUNT_KEEPS), encoding="utf-8")
    return False


class TestSignalRunnerForeignSender(unittest.TestCase):
    """The real runner tick must neither act on nor reply about foreign mail."""

    def setUp(self) -> None:
        """Install a destructive spool-based signal-cli on PATH."""
        # Each mutation registers its undo immediately: ``addCleanup``
        # callbacks run even when a later line of ``setUp`` raises, whereas
        # ``tearDown`` would not, which could leave the destructive fake
        # ``signal-cli`` first on PATH for every later test in the process.
        tmp = install_cli_on_path(self, "signal-cli", _SPOOL_CLI)
        self._tmpdir = str(tmp)
        self._spool = tmp / "spool.jsonl"
        self._sends = tmp / "sends.log"
        self._spool.write_text("", encoding="utf-8")
        self._state_path = tmp / "channel_state.json"
        # The caller's values come back afterwards, and a send succeeds
        # unless a test says otherwise, whatever the caller's environment.
        self._env = self.enterContext(pytest.MonkeyPatch.context())
        self._env.setenv("KISS_TEST_SPOOL", str(self._spool))
        self._env.setenv("KISS_TEST_SENDS", str(self._sends))
        self._env.setenv("KISS_TEST_SEND_EXIT", "0")
        _config.save({"phone_number": "+1BOT"})  # loaded by the runner's connect()
        self._backend = SignalChannelBackend()
        # The daemon stand-in the runner's real ``_launch_task`` reaches:
        # ``run_agent_via_kiss_web`` resolves its endpoint file from the
        # module-level ``_ENDPOINT_FILE_OVERRIDE`` when none is passed.
        self._daemon = self.enterContext(
            serve_recording_daemon(
                _kiss_web_launcher, "_ENDPOINT_FILE_OVERRIDE", text="handled", chat_id="chat-1"
            )
        )

    def _make_runner(self) -> ChannelRunner:
        """Build a runner monitoring contact +1AAA with persistent state."""
        return ChannelRunner(
            backend=self._backend,
            channel_name="+1AAA",
            agent_name="Signal Background Agent",
            sea_path="",
            model_name="test-model",
            max_budget=1.0,
            work_dir=self._tmpdir,
            allow_users=None,
            state_path=self._state_path,
        )

    def _kept(self) -> list[tuple[str, str]]:
        """Sender and text of what the account's inbox keeps for the gateways of other chats."""
        with account_inbox(_config) as kept:
            return [(e["user"], e["text"]) for e in kept]

    def _sent_recipients(self) -> list[str]:
        """Recipients of every signal-cli send since setUp."""
        if not self._sends.exists():
            return []
        return self._sends.read_text(encoding="utf-8").split()

    def test_foreign_sender_triggers_no_launch_and_no_reply(self) -> None:
        """A foreign sender's message waits for its chat's gateway: no task, no reply leak."""
        self._spool.write_text(_envelope("+1EVE", 111, "attacker text") + "\n", encoding="utf-8")
        runner = self._make_runner()
        processed = runner.run_once()
        self.assertEqual(processed, 0)
        self.assertEqual(self._daemon.launched_prompts, [])
        self.assertEqual(self._sent_recipients(), [])
        # The destructively consumed envelope is kept in the account's inbox, not lost.
        self.assertEqual(self._spool.read_text(encoding="utf-8"), "")
        self.assertEqual(self._kept(), [("+1EVE", "attacker text")])
        # A later tick with an empty spool still does not act on it.
        processed = runner.run_once()
        self.assertEqual(processed, 0)
        self.assertEqual(self._daemon.launched_prompts, [])
        self.assertEqual(self._sent_recipients(), [])
        self.assertEqual(self._kept(), [("+1EVE", "attacker text")])

    def test_matching_sender_is_handled_and_replied(self) -> None:
        """The configured contact's message launches a task and gets a reply."""
        self._spool.write_text(_envelope("+1AAA", 222, "hello bot") + "\n", encoding="utf-8")
        runner = self._make_runner()
        processed = runner.run_once()
        self.assertEqual(processed, 1)
        self.assertEqual(len(self._daemon.launched_prompts), 1)
        self.assertIn("hello bot", self._daemon.launched_prompts[0])
        self.assertEqual(self._sent_recipients(), ["+1AAA"])
        # The real launch stored the daemon's chat id for the thread.
        state = load_channel_state(self._state_path)
        self.assertEqual([t["chat_id"] for t in state["threads"].values()], ["chat-1"])

    def test_mixed_senders_only_configured_contact_is_served(self) -> None:
        """Foreign mail in the same tick is kept for its gateway; only +1AAA is answered."""
        self._spool.write_text(
            _envelope("+1EVE", 301, "eve says hi")
            + "\n"
            + _envelope("+1AAA", 302, "real question")
            + "\n",
            encoding="utf-8",
        )
        runner = self._make_runner()
        processed = runner.run_once()
        self.assertEqual(processed, 1)
        self.assertEqual(len(self._daemon.launched_prompts), 1)
        self.assertIn("real question", self._daemon.launched_prompts[0])
        self.assertNotIn("eve says hi", self._daemon.launched_prompts[0])
        self.assertEqual(self._sent_recipients(), ["+1AAA"])
        self.assertEqual(self._kept(), [("+1EVE", "eve says hi")])
        self.assertEqual(load_channel_state(self._state_path)["pending_envelopes"], [])

    def test_parked_matching_envelope_is_delivered_next_tick(self) -> None:
        """A matching envelope parked by an earlier tick is handled later."""
        state = load_channel_state(self._state_path)
        state["pending_envelopes"] = [{"ts": "400", "user": "+1AAA", "text": "parked question"}]
        save_channel_state(self._state_path, state)
        runner = self._make_runner()
        processed = runner.run_once()
        self.assertEqual(processed, 1)
        self.assertIn("parked question", self._daemon.launched_prompts[0])
        self.assertEqual(self._sent_recipients(), ["+1AAA"])
        state = load_channel_state(self._state_path)
        self.assertEqual(state["pending_envelopes"], [])

    def test_tick_stopped_in_its_send_answers_once_and_runs_no_second_task(self) -> None:
        """A reply on record settles its message: the next tick redelivers it and runs no task.

        The tick is stopped as it starts to send the answer to the first of
        two messages, which is in the ledger by then.
        """
        batch = _envelope("+1AAA", 501, "first") + "\n" + _envelope("+1AAA", 502, "second") + "\n"
        self._spool.write_text(batch, encoding="utf-8")
        with Pause(SignalChannelBackend.send_message.__code__, _stop):
            with self.assertRaises(KeyboardInterrupt):
                self._make_runner().run_once()
        state = load_channel_state(self._state_path)
        self.assertEqual([entry["text"] for entry in state["ledger"]], ["handled"])
        self.assertEqual([entry["text"] for entry in state["pending_envelopes"]], ["second"])
        self.assertEqual(self._sent_recipients(), [])
        # The next tick: the recovered answer, then the rest of the batch.
        self.assertEqual(self._make_runner().run_once(), 1)
        prompts = self._daemon.launched_prompts
        self.assertEqual(len(prompts), 2)
        self.assertIn("first", prompts[0])
        self.assertIn("second", prompts[1])
        self.assertEqual(self._sent_recipients(), ["+1AAA", "+1AAA"])
        state = load_channel_state(self._state_path)
        self.assertEqual((state["ledger"], state["pending_envelopes"]), ([], []))

    def test_a_tick_receives_nothing_while_the_inbox_cannot_be_read(self) -> None:
        """A damaged inbox ends the tick before signal-cli hands a message over.

        The receive came first: the message left the server, the inbox
        then failed the poll, and no file held the message any more.
        """
        inbox = _config.account_path(INBOX_FILE)
        inbox.write_text("[{damaged", encoding="utf-8")
        waiting = _envelope("+1AAA", 801, "kept for later") + "\n"
        self._spool.write_text(waiting, encoding="utf-8")
        with self.assertRaises(OSError):
            self._make_runner().run_once()
        self.assertEqual(self._spool.read_text(encoding="utf-8"), waiting)
        inbox.unlink()  # repaired: the next tick receives and handles it
        self.assertEqual(self._make_runner().run_once(), 1)
        self.assertIn("kept for later", self._daemon.launched_prompts[0])

    def test_a_batch_parked_for_one_number_is_not_handled_for_another(self) -> None:
        """What a stopped tick had received is not handled once another number is signed in.

        The gateway's state kept the batch across the sign-in: the next
        tick took the first account's message and answered it from the
        second one.
        """
        self._spool.write_text(_envelope("+1AAA", 901, "to the first") + "\n", encoding="utf-8")
        with Pause(ChannelRunner._process_message.__code__, _stop):
            with self.assertRaises(KeyboardInterrupt):
                self._make_runner().run_once()
        state = load_channel_state(self._state_path)
        self.assertEqual([e["text"] for e in state["pending_envelopes"]], ["to the first"])
        answer = tools_by_name(SignalAgent())["authenticate_signal"](phone_number="+1NEW")
        self.assertTrue(json.loads(answer)["ok"])
        self._backend = SignalChannelBackend()
        self.assertEqual(self._make_runner().run_once(), 0)
        self.assertEqual(self._daemon.launched_prompts, [])
        self.assertEqual(self._sent_recipients(), [])

    def _tick_of_a_replaced_account(self, code: CodeType, second_only: bool, batch: str) -> None:
        """Run a tick of the account ``work``, replaced at the entry of *code*: it ends there.

        The account added under its name is left as it was added: its
        sign-in, the message in its inbox, no gateway state.
        """
        self._spool.write_text(batch, encoding="utf-8")
        with use_workspace("work"):
            _config.save({"phone_number": "+1BOT"})
            state_path = derive_state_path(SignalAgent, "Signal", "work", "+1AAA")
            runner = ChannelRunner(
                backend=SignalChannelBackend(),
                channel_name="+1AAA",
                agent_name="Signal Background Agent",
                work_dir=self._tmpdir,
                workspace="work",
                state_path=state_path,
            )
            with Pause(code, partial(_replace_account, second_only)):
                self.assertEqual(runner.run_once(), 0)
            self.assertEqual(_config.load(), {"phone_number": "+1NEW"})
            kept = json.loads(_config.account_path(INBOX_FILE).read_text(encoding="utf-8"))
            self.assertEqual(kept, _NEW_ACCOUNT_KEEPS)
            self.assertFalse(state_path.exists())

    @pytest.mark.skipif(IS_WINDOWS, reason="a lock file that is held open cannot be removed")
    def test_account_replaced_after_the_receive_keeps_its_inbox(self) -> None:
        """A tick whose account was replaced once it had received takes nothing of the new one's.

        It neither takes the new account's message of its chat out of that
        inbox nor leaves another chat's there, and runs no task under the
        name the two accounts share.
        """
        batch = _envelope("+1EVE", 601, "for eve") + "\n" + _envelope("+1AAA", 602, "old") + "\n"
        self._tick_of_a_replaced_account(inspect.unwrap(account_inbox).__code__, False, batch)
        self.assertEqual(self._daemon.launched_prompts, [])
        self.assertEqual(self._sent_recipients(), [])

    @pytest.mark.skipif(IS_WINDOWS, reason="a lock file that is held open cannot be removed")
    def test_account_replaced_between_two_launches_runs_no_task_under_its_name(self) -> None:
        """The second message of a batch is not launched once the account was replaced."""
        batch = _envelope("+1AAA", 701, "first") + "\n" + _envelope("+1AAA", 702, "second") + "\n"
        self._tick_of_a_replaced_account(ChannelRunner._process_message.__code__, True, batch)
        self.assertEqual(len(self._daemon.launched_prompts), 1)
        self.assertIn("first", self._daemon.launched_prompts[0])
        self.assertEqual(self._sent_recipients(), ["+1AAA"])

    @pytest.mark.skipif(IS_WINDOWS, reason="a lock file that is held open cannot be removed")
    def test_account_replaced_as_its_task_is_set_up_runs_no_task_under_its_name(self) -> None:
        """A message is not launched once the account was replaced, though the launch had begun.

        The tick looked before its typing notice only: the daemon, which finds
        the account by its name, got the old prompt for the account added since.
        """
        batch = _envelope("+1AAA", 711, "old prompt") + "\n"
        self._tick_of_a_replaced_account(ChannelRunner._notify_typing.__code__, False, batch)
        self.assertEqual(self._daemon.launched_prompts, [])
        self.assertEqual(self._sent_recipients(), [])

    @pytest.mark.skipif(IS_WINDOWS, reason="a lock file that is held open cannot be removed")
    def test_account_replaced_in_a_send_that_fails_is_sent_no_second_time(self) -> None:
        """The second attempt of a send is not made once the account was replaced.

        The tick looked before the first attempt only: the retry, a second
        later, went out under the name the two accounts share.
        """
        self._env.setenv("KISS_TEST_SEND_EXIT", "1")
        batch = _envelope("+1AAA", 721, "old") + "\n"
        self._tick_of_a_replaced_account(SignalChannelBackend.send_message.__code__, False, batch)
        self.assertEqual(len(self._daemon.launched_prompts), 1)
        self.assertEqual(self._sent_recipients(), ["+1AAA"])


if __name__ == "__main__":
    unittest.main()
