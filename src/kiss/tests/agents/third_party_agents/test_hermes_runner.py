# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the Hermes-gateway behaviours of ChannelRunner.

Covers persistent state (including schema validation of malformed
files), the tick lock and its serialization with the pairing admin,
the circuit breaker, the delivery ledger with redelivery, DM pairing
(including the closed allow set and the ``--approve`` /
``--list-pending`` CLI flow), per-channel cursor persistence,
per-channel model overrides and omission-sentinel CLI defaults, the
typing-indicator hook, thread-continuation selection,
continuation-failure cursor retention with follow-up retry, and
``updated_at``-based thread pruning with rotation — all with real
in-test backend classes and real state files (no mocks or patches).
Paths that launch a daemon task go over the real wire
(``ChannelRunner._launch_task`` → ``run_agent_via_kiss_web`` →
``sorcar.run``) to a :class:`RecordingDaemon` stand-in, or to a missing
endpoint file when the test needs the launch to fail; no LLM runs.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import shutil
import stat
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.third_party_agents import _channel_agent_utils, _kiss_web_launcher
from kiss.agents.third_party_agents._channel_agent_utils import (
    ChannelConfig,
    ChannelRunner,
    ToolMethodBackend,
    _handle_pairing_admin,
    channel_state_lock,
    default_channel_state,
    derive_state_path,
    load_channel_state,
    resolve_channel_overrides,
    sanitize_state_component,
    save_channel_state,
)
from kiss.agents.third_party_agents._channel_cli import (
    _build_arg_parser,
    _build_run_kwargs,
)
from kiss.agents.third_party_agents.telegram.telegram_sea import TelegramAgent
from kiss.agents.third_party_agents.telegram.telegram_sea import main as telegram_main
from kiss.core import config as config_module
from kiss.core.file_lock import lock_exclusive, unlock
from kiss.core.models.model_info import get_default_model
from kiss.tests.agents.third_party_agents.channel_backends import RecordingBackend, ThreadBackend
from kiss.tests.agents.third_party_agents.recording_daemon import (
    RecordingDaemon,
    serve_recording_daemon,
)
from kiss.tests.conftest import IS_WINDOWS
from kiss.tests.server.pause import Pause


class LedgerCheckingBackend(RecordingBackend):
    """Backend whose send asserts the ledger was persisted before sending."""

    def __init__(self, state_path: Path) -> None:
        super().__init__()
        self._state_path = state_path
        self.ledger_sizes_at_send: list[int] = []

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Record how many ledger entries were on disk at send time."""
        on_disk = json.loads(self._state_path.read_text(encoding="utf-8"))
        self.ledger_sizes_at_send.append(len(on_disk.get("ledger", [])))
        super().send_message(channel_id, text, thread_ts)


class ThreadPollFailBackend(ThreadBackend):
    """Thread backend whose thread polling raises a configured error."""

    def __init__(self, poll_error: str = "thread poll failed", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.poll_error = poll_error

    def poll_thread_messages(
        self, channel_id: str, thread_ts: str, oldest: str, limit: int = 100
    ) -> tuple[list[dict[str, Any]], str]:
        """Simulate a transport failure during thread polling."""
        raise ConnectionError(self.poll_error)


class RaisingTypingBackend(RecordingBackend):
    """Backend whose typing indicator always fails."""

    def send_typing(self, channel_id: str, thread_ts: str = "") -> None:
        """Simulate a platform error in the typing indicator."""
        raise ConnectionError("typing not supported right now")


class PagedThreadBackend(ThreadBackend):
    """Thread backend that serves a thread as Slack does: a page of replies from *oldest* on.

    ``agent_posts`` join the thread when the typing indicator is sent, right before a
    task is launched: what an agent posts there itself while it runs.
    """

    agent_posts: tuple[dict[str, Any], ...] = ()

    def poll_thread_messages(
        self, channel_id: str, thread_ts: str, oldest: str, limit: int = 100
    ) -> tuple[list[dict[str, Any]], str]:
        """Return the first *limit* replies at or after *oldest* and the cursor past them."""
        replies = self.thread_replies[thread_ts]
        page = [reply for reply in replies if float(reply["ts"]) >= float(oldest)][:limit]
        return page, f"{float(page[-1]['ts']) + 0.000001:.6f}" if page else oldest

    def send_typing(self, channel_id: str, thread_ts: str = "") -> None:
        """Record the indicator and let the agent post."""
        super().send_typing(channel_id, thread_ts)
        self.thread_replies[thread_ts] += self.agent_posts


class StoppedAfterTaskBackend(ThreadBackend):
    """Thread backend whose tick is stopped where it reads the thread again after a task."""

    def poll_thread_messages(
        self, channel_id: str, thread_ts: str, oldest: str, limit: int = 100
    ) -> tuple[list[dict[str, Any]], str]:
        """Serve the thread until a task was launched for it, then stop the tick."""
        if self.typing:
            raise KeyboardInterrupt
        return super().poll_thread_messages(channel_id, thread_ts, oldest, limit)


class DestructiveBackend(RecordingBackend):
    """Backend whose poll consumes what it returns, as Signal's ``receive`` does.

    A poll returns two messages; the rest waits in the bound state.  ``stop_at`` stops
    the tick as that many tasks were about to be launched, ``stop_in_send`` as it sends.
    """

    stop_at = 0
    stop_in_send = False

    def bind_channel_state(self, state: dict[str, Any]) -> None:
        """Keep the state the runner saves, to park messages in."""
        self.state = state

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 50
    ) -> tuple[list[dict[str, Any]], str]:
        """Return the two messages that waited longest; what was received is received once."""
        waiting = [*self.state["pending_envelopes"], *self.messages]
        self.messages = []
        self.state["pending_envelopes"] = waiting[2:]
        return waiting[:2], oldest

    def send_typing(self, channel_id: str, thread_ts: str = "") -> None:
        """Record the indicator; stop the tick at the configured launch."""
        super().send_typing(channel_id, thread_ts)
        if len(self.typing) == self.stop_at:
            raise KeyboardInterrupt

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Record the message, or stop the tick before it is sent."""
        if self.stop_in_send:
            raise KeyboardInterrupt
        super().send_message(channel_id, text, thread_ts)


class ReplacedAccountBackend(ThreadBackend):
    """Backend whose account is deleted, and added again under its name, while the tick runs.

    As the tick connects or, when the backend has thread replies, as the tick reads a thread.
    """

    def __init__(self, state_path: Path, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.state_path = state_path

    def _replace_account(self) -> None:
        """Remove the account's folder, as its deletion does, and make the new account's."""
        shutil.rmtree(self.state_path.parent)
        self.state_path.parent.mkdir()
        save_channel_state(self.state_path, default_channel_state())

    def connect(self) -> bool:
        """Connect; without thread replies, to the account that replaced the tick's."""
        if not self.thread_replies:
            self._replace_account()
        return super().connect()

    def poll_thread_messages(
        self, channel_id: str, thread_ts: str, oldest: str, limit: int = 100
    ) -> tuple[list[dict[str, Any]], str]:
        """Serve the thread of the account that is replaced as it is read."""
        self._replace_account()
        return super().poll_thread_messages(channel_id, thread_ts, oldest, limit)


_CONTINUATION_TEXT = "continuation done"


@pytest.fixture()
def launch_daemon() -> Iterator[RecordingDaemon]:
    """A recording daemon the real ``ChannelRunner._launch_task`` reaches.

    ``run_agent_via_kiss_web`` resolves its endpoint file from the
    module-level ``_ENDPOINT_FILE_OVERRIDE`` when none is passed; every
    task launched here is answered with ``_CONTINUATION_TEXT`` on chat
    ``chat-cont``.
    """
    with serve_recording_daemon(
        _kiss_web_launcher,
        "_ENDPOINT_FILE_OVERRIDE",
        text=_CONTINUATION_TEXT,
        chat_id="chat-cont",
    ) as stand_in:
        yield stand_in


def _point_launcher_at(monkeypatch: pytest.MonkeyPatch, endpoint_file: Path) -> None:
    """Make every launch read the daemon endpoint from *endpoint_file*.

    A path that does not exist makes the real launch fail with the
    product's own ``ConnectionError`` (``Cannot connect to the sorcar
    daemon: no endpoint file at ...``) before any thread state is stored.
    """
    monkeypatch.setattr(_kiss_web_launcher, "_ENDPOINT_FILE_OVERRIDE", str(endpoint_file))


def _make_runner(
    backend: Any,
    state_path: Path | None,
    **kwargs: Any,
) -> ChannelRunner:
    """Build a ChannelRunner wired to *backend* with test defaults."""
    return ChannelRunner(
        backend=backend,
        channel_name="",
        agent_name="Hermes Test Agent",
        state_path=state_path,
        **kwargs,
    )


class TestChannelState:
    """Persistent-state schema, atomicity, and permissions."""

    def test_save_is_atomic_and_0600(self, tmp_path: Path) -> None:
        """save_channel_state leaves a 0600 file and no temp leftovers."""
        path = tmp_path / "state" / "channel_state_default_gen.json"
        state = default_channel_state()
        state["failures"] = 3
        save_channel_state(path, state)
        assert [p.name for p in path.parent.iterdir()] == [path.name]  # no staging file left
        # NTFS has no POSIX mode bits: the 0600 of mkstemp is a no-op there.
        assert IS_WINDOWS or stat.S_IMODE(path.stat().st_mode) == 0o600
        assert load_channel_state(path)["failures"] == 3

    def test_load_missing_returns_default_schema(self, tmp_path: Path) -> None:
        """A missing file yields the full default schema."""
        state = load_channel_state(tmp_path / "nope.json")
        assert state == default_channel_state()

    @pytest.mark.parametrize(
        "raw",
        [
            b"{not json",
            b"\xff",  # not UTF-8
            b"[" * 200_000,  # nested past the parser's depth
        ],
        ids=["not-json", "not-utf8", "deep-nesting"],
    )
    def test_load_corrupt_returns_default_schema(self, tmp_path: Path, raw: bytes) -> None:
        """A corrupt file yields the default schema instead of raising."""
        path = tmp_path / "bad.json"
        path.write_bytes(raw)
        assert load_channel_state(path) == default_channel_state()

    @pytest.mark.skipif(
        not 0 < sys.get_int_max_str_digits() <= 1_000_000,
        reason="integer digits are unlimited or the limit is too large to exceed cheaply",
    )
    def test_load_integer_past_the_digit_limit_returns_default_schema(self, tmp_path: Path) -> None:
        """An integer longer than this interpreter's digit limit is a corrupt file too."""
        path = tmp_path / "bad.json"
        digits = b"9" * (sys.get_int_max_str_digits() + 1)
        path.write_bytes(b'{"failures": ' + digits + b"}")
        assert load_channel_state(path) == default_channel_state()

    def test_load_merges_missing_keys(self, tmp_path: Path) -> None:
        """Partial state files are merged over the default schema."""
        path = tmp_path / "partial.json"
        path.write_text(json.dumps({"failures": 2}), encoding="utf-8")
        state = load_channel_state(path)
        assert state["failures"] == 2
        assert state["threads"] == {}
        assert state["ledger"] == []

    def test_sanitize_state_component(self) -> None:
        """Non-alphanumeric runs collapse to underscores."""
        assert sanitize_state_component("my channel#1!") == "my_channel_1_"
        assert sanitize_state_component("") == "default"

    def test_derive_state_path_uses_module_config(self) -> None:
        """Agents with a module-level _config store state next to config.json."""
        digest = hashlib.sha256(b"ws 1\x00gen#eral").hexdigest()[:10]
        path = derive_state_path(TelegramAgent, "Telegram", "ws 1", "gen#eral")
        assert path.name == f"channel_state_ws_1_gen_eral_{digest}.json"
        assert path.parent.name == "telegram"

    def test_derive_state_path_fallback_without_config(self) -> None:
        """Classes without a module _config fall back to channel_state dir."""
        digest = hashlib.sha256(b"default\x00general").hexdigest()[:10]
        path = derive_state_path(RecordingBackend, "My Agent", "default", "general")
        assert path.parent.name == "My_Agent"
        assert path.parent.parent.name == "channel_state"
        assert path.name == f"channel_state_default_general_{digest}.json"

    def test_derive_state_path_no_collision_after_sanitization(self) -> None:
        """Raw pairs whose sanitized forms coincide get distinct paths."""
        colliding_pairs = [(("a-b", "c/d"), ("a_b", "c?d")), (("w s", "ch#1"), ("w_s", "ch_1"))]
        for (ws1, ch1), (ws2, ch2) in colliding_pairs:
            path1 = derive_state_path(TelegramAgent, "Telegram", ws1, ch1)
            path2 = derive_state_path(TelegramAgent, "Telegram", ws2, ch2)
            assert path1 != path2

    def test_derive_state_path_long_names_truncated(self) -> None:
        """Very long workspace/channel names yield a bounded file name."""
        path = derive_state_path(TelegramAgent, "Telegram", "w" * 100, "c" * 100)
        assert len(path.name) < 100
        assert path.name.startswith("channel_state_" + "w" * 24 + "_" + "c" * 24 + "_")

    def test_save_survives_stale_fixed_name_tmp(self, tmp_path: Path) -> None:
        """A leftover artifact named <state>.tmp cannot clobber a save.

        The save helper uses a unique mkstemp name per writer, so even a
        directory squatting on the old fixed ``.tmp`` name is harmless
        and concurrent savers cannot overwrite each other's temp file.
        """
        path = tmp_path / "state" / "state.json"
        path.with_suffix(".tmp").mkdir(parents=True)
        state = default_channel_state()
        state["failures"] = 7
        save_channel_state(path, state)
        assert load_channel_state(path)["failures"] == 7
        assert sorted(p.name for p in path.parent.iterdir()) == ["state.json", "state.tmp"]


class TestTickLock:
    """The non-blocking per-channel tick lock."""

    def test_second_tick_returns_zero_while_lock_held(self, tmp_path: Path) -> None:
        """run_once returns 0 without connecting when the lock is held."""
        state_path = tmp_path / "channel_state_default_gen.json"
        lock_path = state_path.with_suffix(".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        backend = RecordingBackend()
        runner = _make_runner(backend, state_path)
        with lock_path.open("a+", encoding="utf-8") as held:
            assert lock_exclusive(held, blocking=False)
            assert runner.run_once() == 0
        assert backend.connect_calls == 0

    def test_lock_released_after_tick(self, tmp_path: Path) -> None:
        """A finished tick releases the lock so the next tick runs."""
        state_path = tmp_path / "channel_state_default_gen.json"
        backend = RecordingBackend()
        runner = _make_runner(backend, state_path)
        assert runner.run_once() == 0
        assert runner.run_once() == 0
        assert backend.connect_calls == 2


class TestCircuitBreaker:
    """Failure counting, pausing, short-circuiting, and reset."""

    def test_failures_increment_and_pause_after_five(self, tmp_path: Path) -> None:
        """Five consecutive transport failures pause the channel."""
        state_path = tmp_path / "channel_state_default_gen.json"
        backend = RecordingBackend(connect_ok=False)
        runner = _make_runner(backend, state_path)
        for expected in range(1, 6):
            with pytest.raises(RuntimeError, match="Failed to connect"):
                runner.run_once()
            assert load_channel_state(state_path)["failures"] == expected
        assert load_channel_state(state_path)["paused_until"] > time.time()

    def test_paused_channel_short_circuits(self, tmp_path: Path) -> None:
        """A paused channel skips the tick entirely and returns 0."""
        state_path = tmp_path / "channel_state_default_gen.json"
        state = default_channel_state()
        state["paused_until"] = time.time() + 100
        save_channel_state(state_path, state)
        backend = RecordingBackend()
        runner = _make_runner(backend, state_path)
        assert runner.run_once() == 0
        assert backend.connect_calls == 0

    def test_successful_tick_resets_failures(self, tmp_path: Path) -> None:
        """A successful tick resets the consecutive-failure counter."""
        state_path = tmp_path / "channel_state_default_gen.json"
        state = default_channel_state()
        state["failures"] = 3
        save_channel_state(state_path, state)
        backend = RecordingBackend()
        runner = _make_runner(backend, state_path)
        assert runner.run_once() == 0
        assert load_channel_state(state_path)["failures"] == 0

    def test_poll_failure_counts_as_transport_failure(self, tmp_path: Path) -> None:
        """A poll_messages exception increments the failure counter."""

        class PollFailBackend(RecordingBackend):
            """Backend whose poll always raises."""

            def poll_messages(
                self, channel_id: str, oldest: str, limit: int = 50
            ) -> tuple[list[dict[str, Any]], str]:
                """Simulate a transport failure during polling."""
                raise ConnectionError("poll failed")

        state_path = tmp_path / "channel_state_default_gen.json"
        runner = _make_runner(PollFailBackend(), state_path)
        with pytest.raises(ConnectionError):
            runner.run_once()
        assert load_channel_state(state_path)["failures"] == 1


class TestDeliveryLedger:
    """At-least-once reply delivery through the persistent ledger."""

    @pytest.fixture(autouse=True)
    def _no_retry_delay(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Skip the real 1 s pause between the two send attempts."""
        monkeypatch.setattr(_channel_agent_utils, "_SEND_RETRY_DELAY_SECONDS", 0.0)

    def test_ledger_recorded_before_send_and_removed_on_success(self, tmp_path: Path) -> None:
        """The reply is in the on-disk ledger at send time, gone after."""
        state_path = tmp_path / "channel_state_default_gen.json"
        backend = LedgerCheckingBackend(state_path)
        runner = _make_runner(backend, state_path)
        runner._state = load_channel_state(state_path)
        runner._send_reply("C1", "hello there", "1.0")
        assert backend.ledger_sizes_at_send == [1]
        assert backend.sent == [("C1", "hello there", "1.0")]
        # The successful send itself persists the emptied ledger.
        assert load_channel_state(state_path)["ledger"] == []

    def test_failed_send_stays_in_ledger(self, tmp_path: Path) -> None:
        """A reply whose sends all fail stays persisted in the ledger."""
        state_path = tmp_path / "channel_state_default_gen.json"
        backend = RecordingBackend(send_fail_times=2)
        runner = _make_runner(backend, state_path)
        runner._state = load_channel_state(state_path)
        runner._send_reply("C1", "lost reply", "2.0")
        ledger = load_channel_state(state_path)["ledger"]
        assert len(ledger) == 1
        assert ledger[0]["channel_id"] == "C1"
        assert ledger[0]["thread_ts"] == "2.0"
        assert ledger[0]["text"] == "lost reply"
        assert ledger[0]["created"] > 0

    def test_next_tick_redelivers_with_recovered_prefix(self, tmp_path: Path) -> None:
        """The next tick redelivers pending replies with the prefix."""
        state_path = tmp_path / "channel_state_default_gen.json"
        failing = RecordingBackend(send_fail_times=2)
        runner = _make_runner(failing, state_path)
        runner._state = load_channel_state(state_path)
        runner._send_reply("C1", "lost reply", "2.0")

        working = RecordingBackend()
        second = _make_runner(working, state_path)
        assert second.run_once() == 0
        assert working.sent == [("C1", "(recovered reply) lost reply", "2.0")]
        assert load_channel_state(state_path)["ledger"] == []

    def test_redelivery_failure_keeps_entry(self, tmp_path: Path) -> None:
        """A redelivery that fails again keeps the entry for later."""
        state_path = tmp_path / "channel_state_default_gen.json"
        state = default_channel_state()
        state["ledger"] = [{"channel_id": "C1", "thread_ts": "3.0", "text": "hi", "created": 1.0}]
        save_channel_state(state_path, state)
        backend = RecordingBackend(send_fail_times=2)
        runner = _make_runner(backend, state_path)
        assert runner.run_once() == 0
        assert load_channel_state(state_path)["ledger"] == state["ledger"]

    def test_stateless_send_reply_unchanged(self, tmp_path: Path) -> None:
        """Without a state path _send_reply behaves exactly as before."""
        backend = RecordingBackend()
        runner = _make_runner(backend, None)
        runner._send_reply("C1", "plain", "4.0")
        assert backend.sent == [("C1", "plain", "4.0")]

    @pytest.mark.skipif(IS_WINDOWS, reason="a lock file that is held open cannot be removed")
    def test_pending_reply_of_a_deleted_account_is_not_sent_through_its_replacement(
        self, tmp_path: Path
    ) -> None:
        """A tick whose account went as it connected sends, polls and saves nothing."""
        state_path = tmp_path / "account" / "channel_state_default_gen.json"
        state_path.parent.mkdir()
        state = default_channel_state()
        state["ledger"] = [{"channel_id": "C1", "thread_ts": "3.0", "text": "hi", "created": 1.0}]
        save_channel_state(state_path, state)
        backend = ReplacedAccountBackend(
            state_path, messages=[{"user": "alice", "text": "new", "ts": "9.0"}]
        )
        assert _make_runner(backend, state_path).run_once() == 0
        assert (backend.sent, backend.polled_oldest) == ([], [])
        assert load_channel_state(state_path) == default_channel_state()

    def test_batch_of_a_destructive_poll_outlives_a_stopped_tick(
        self, tmp_path: Path, launch_daemon: RecordingDaemon
    ) -> None:
        """What a destructive poll returned waits in the state until it is settled."""
        state_path = tmp_path / "s.json"
        texts = ("one", "two", "three")
        received: list[dict[str, Any]] = [{"user": "", "bot": True, "text": "mine", "ts": "0.5"}]
        received += [{"user": "alice", "text": t, "ts": f"{n}.0"} for n, t in enumerate(texts, 1)]
        # A tick stopped at its first task, then one stopped at its second.
        for stop_at, messages in ((1, received), (2, [])):
            backend = DestructiveBackend(messages=messages)
            backend.stop_at = stop_at
            with pytest.raises(KeyboardInterrupt):
                _make_runner(backend, state_path).run_once()
        waiting = load_channel_state(state_path)["pending_envelopes"]
        assert [message["text"] for message in waiting] == ["two", "three"]
        assert _make_runner(DestructiveBackend(), state_path).run_once() == 2
        assert load_channel_state(state_path)["pending_envelopes"] == []
        prompts = launch_daemon.launched_prompts
        assert len(prompts) == 3 and all(map(str.__contains__, prompts, texts))

    def test_error_reply_of_a_failed_task_settles_its_message(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A tick stopped as it sends a failed task's error reply is not given the message again."""
        state_path = tmp_path / "s.json"
        _point_launcher_at(monkeypatch, tmp_path / "no-daemon.json")
        received = [{"user": "alice", "text": t, "ts": "1.0"} for t in ("one", "two")]
        backend = DestructiveBackend(messages=received)
        backend.stop_in_send = True
        with pytest.raises(KeyboardInterrupt):
            _make_runner(backend, state_path).run_once()
        state = load_channel_state(state_path)
        assert [message["text"] for message in state["pending_envelopes"]] == ["two"]
        errors = ["Error processing your message" in entry["text"] for entry in state["ledger"]]
        assert errors == [True]


class TestDmPairing:
    """DM pairing codes, no-spam behaviour, and the approval flow."""

    def _pairing_runner(self, backend: RecordingBackend, state_path: Path) -> ChannelRunner:
        return _make_runner(
            backend,
            state_path,
            allow_users=["alice"],
            dm_pairing=True,
            cli_name="kiss-faketest",
        )

    def test_unknown_sender_gets_pairing_code_once(self, tmp_path: Path) -> None:
        """An unapproved sender gets one code; repeats are silent."""
        state_path = tmp_path / "channel_state_default_gen.json"
        msg = {"user": "bob", "text": "hi", "ts": "10.0"}
        backend = RecordingBackend(messages=[msg])
        runner = self._pairing_runner(backend, state_path)
        assert runner.run_once() == 0
        assert len(backend.sent) == 1
        channel_id, text, thread_ts = backend.sent[0]
        assert thread_ts == "10.0"
        assert "not authorized" in text
        assert "kiss-faketest --approve " in text
        state = load_channel_state(state_path)
        code = state["pending_pairing"]["bob"]["code"]
        assert len(code) == 8
        assert text.endswith(f"--approve {code}")

        # Second tick: bob is still pending, no new pairing reply.
        assert runner.run_once() == 0
        assert len(backend.sent) == 1
        assert load_channel_state(state_path)["pending_pairing"]["bob"]["code"] == code

    def test_pairing_disabled_skips_silently(self, tmp_path: Path) -> None:
        """Without --pairing, unapproved senders are skipped silently."""
        state_path = tmp_path / "channel_state_default_gen.json"
        msg = {"user": "bob", "text": "hi", "ts": "10.0"}
        backend = RecordingBackend(messages=[msg])
        runner = _make_runner(backend, state_path, allow_users=["alice"])
        assert runner.run_once() == 0
        assert backend.sent == []
        assert load_channel_state(state_path)["pending_pairing"] == {}

    def test_effective_allow_unions_approved_users(self, tmp_path: Path) -> None:
        """With pairing on, allow_users is extended by the state's approved_users."""
        backend = RecordingBackend()
        runner = _make_runner(
            backend, tmp_path / "s.json", allow_users=["alice"], dm_pairing=True
        )
        runner._state = default_channel_state()
        runner._state["approved_users"] = ["bob"]
        assert runner._effective_allow() == {"alice", "bob"}

    def test_allow_list_without_pairing_serves_no_approved_user(
        self, tmp_path: Path, launch_daemon: RecordingDaemon
    ) -> None:
        """An allow list without --pairing is exact.

        A sender approved while an earlier gateway of the chat had
        pairing on is not served by one set up for the listed senders
        only; the approval is kept for a gateway with pairing.
        """
        state_path = tmp_path / "channel_state_default_gen.json"
        state = default_channel_state()
        state["approved_users"] = ["bob"]
        save_channel_state(state_path, state)
        backend = RecordingBackend(messages=[{"user": "bob", "text": "hi", "ts": "10.0"}])
        runner = _make_runner(backend, state_path, allow_users=["alice"])
        assert runner.run_once() == 0
        assert launch_daemon.run_commands == []
        assert backend.sent == []
        assert load_channel_state(state_path)["approved_users"] == ["bob"]

    def test_no_allow_list_means_everyone_allowed(self, tmp_path: Path) -> None:
        """Without allow_users (and no pairing) the allow set is None."""
        runner = _make_runner(RecordingBackend(), tmp_path / "s.json")
        runner._state = default_channel_state()
        runner._state["approved_users"] = ["bob"]
        assert runner._effective_allow() is None

    def test_pairing_without_allow_list_is_closed(self, tmp_path: Path) -> None:
        """With pairing on and no allow list, only approved users pass."""
        runner = _make_runner(RecordingBackend(), tmp_path / "s.json", dm_pairing=True)
        runner._state = default_channel_state()
        assert runner._effective_allow() == set()
        runner._state["approved_users"] = ["bob"]
        assert runner._effective_allow() == {"bob"}

    def test_pairing_without_allow_list_sends_code(self, tmp_path: Path) -> None:
        """An unknown sender gets the pairing flow, not a free pass."""
        state_path = tmp_path / "channel_state_default_gen.json"
        msg = {"user": "bob", "text": "hi", "ts": "10.0"}
        backend = RecordingBackend(messages=[msg])
        runner = _make_runner(backend, state_path, dm_pairing=True, cli_name="kiss-faketest")
        assert runner.run_once() == 0
        assert len(backend.sent) == 1
        assert "not authorized" in backend.sent[0][1]
        assert "bob" in load_channel_state(state_path)["pending_pairing"]

    def test_pairing_reply_without_channel_name_omits_flag(self, tmp_path: Path) -> None:
        """An empty channel_name leaves ``--channel`` out of the suggested command."""
        runner = _make_runner(RecordingBackend(), tmp_path / "s.json", cli_name="kiss-x")
        text = runner._pairing_reply_text("c0dec0de")
        assert "kiss-x --approve c0dec0de" in text
        assert "--channel" not in text

    def test_pairing_reply_is_complete_shell_command(self, tmp_path: Path) -> None:
        """The suggested command includes --channel and --workspace."""
        runner = ChannelRunner(
            backend=RecordingBackend(),
            channel_name="mychan",
            agent_name="Hermes Test Agent",
            state_path=tmp_path / "s.json",
            workspace="ws2",
            dm_pairing=True,
            cli_name="kiss-telegram",
        )
        text = runner._pairing_reply_text("ab12cd34")
        assert "kiss-telegram --channel mychan --workspace ws2 --approve ab12cd34" in text

    def test_pairing_reply_default_workspace_omits_flag(self, tmp_path: Path) -> None:
        """The default workspace is not spelled out in the command."""
        runner = ChannelRunner(
            backend=RecordingBackend(),
            channel_name="mychan",
            agent_name="Hermes Test Agent",
            state_path=tmp_path / "s.json",
            dm_pairing=True,
            cli_name="kiss-telegram",
        )
        text = runner._pairing_reply_text("ab12cd34")
        assert "kiss-telegram --channel mychan --approve ab12cd34" in text
        assert "--workspace" not in text

    def test_pairing_reply_without_cli_name(self, tmp_path: Path) -> None:
        """Without a CLI name a generic hint is used."""
        runner = _make_runner(RecordingBackend(), tmp_path / "s.json")
        assert "the channel CLI --approve" in runner._pairing_reply_text("c0dec0de")


def _admin_leaving_lock(frame_locals: dict[str, Any]) -> bool:
    """Match the ``admin`` thread resuming ``channel_state_lock`` after its yield.

    The generator's ``fp`` local is bound only after the lock file was
    opened, so its presence at a ``call`` event marks the resume (in
    ``__exit__``), not the first entry.
    """
    return threading.current_thread().name == "admin" and "fp" in frame_locals


def _admin_gives_up(state_path: Path) -> bool:
    """Return whether the admin's wait for the tick lock ended at its deadline, without it."""
    try:
        with _channel_agent_utils._channel_state_lock_with_deadline(state_path, 0.05):
            return False
    except SystemExit:
        return True


def _tick_lock_is_had(state_path: Path) -> bool:
    """Return whether a look that waits 0.05 s for the changes of accounts got the tick lock."""
    with channel_state_lock(state_path, blocking=False, patience=0.05) as lock_fp:
        return lock_fp is not None


def _tick_ends_before_a_late_attempt(tick_lock: Any, frame_locals: dict[str, Any]) -> bool:
    """End the tick as an attempt for its lock starts with no time left; hold nothing.

    A *matching* of :class:`Pause` on ``channel_state_lock``: its entry
    has no ``fp`` yet (:func:`_admin_leaving_lock`).
    """
    if "fp" not in frame_locals and frame_locals["patience"] <= 0:
        unlock(tick_lock)
    return False


@pytest.mark.usefixtures("isolated_kiss_home")
class TestPairingAdminCli:
    """channel_main --approve / --list-pending driven through a real main().

    The seeded state files live next to the Telegram config under
    ``KISS_HOME``, so the class runs in a per-test home.
    """

    def _seed_state(self, channel: str, pending: dict[str, Any]) -> Path:
        state_path = derive_state_path(TelegramAgent, "Telegram", "default", channel)
        state = default_channel_state()
        state["pending_pairing"] = pending
        save_channel_state(state_path, state)
        return state_path

    def _run_main(self, monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
        monkeypatch.setattr(sys, "argv", argv)
        telegram_main()

    def test_approve_moves_user_to_approved(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--approve CODE approves the matching pending user."""
        state_path = self._seed_state("pair-approve", {"bob": {"code": "abcd1234", "ts": 1.0}})
        self._run_main(
            monkeypatch, ["kiss-telegram", "--channel", "pair-approve", "--approve", "abcd1234"]
        )
        assert "Approved user: bob" in capsys.readouterr().out
        state = load_channel_state(state_path)
        assert state["approved_users"] == ["bob"]
        assert state["pending_pairing"] == {}

    def test_approve_unknown_code_exits_nonzero(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--approve with an unknown code prints an error and exits 1."""
        self._seed_state("pair-unknown", {"bob": {"code": "abcd1234", "ts": 1.0}})
        with pytest.raises(SystemExit) as exc_info:
            self._run_main(
                monkeypatch,
                ["kiss-telegram", "--channel", "pair-unknown", "--approve", "ffff0000"],
            )
        assert exc_info.value.code == 1
        assert "no pending pairing request" in capsys.readouterr().out

    def test_approve_requires_channel(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--approve without --channel exits nonzero with an error."""
        with pytest.raises(SystemExit) as exc_info:
            self._run_main(monkeypatch, ["kiss-telegram", "--approve", "abcd1234"])
        assert exc_info.value.code == 1
        assert "require --channel" in capsys.readouterr().out

    def test_approve_is_serialized_with_tick_lock(self, capsys: pytest.CaptureFixture[str]) -> None:
        """--approve blocks while a tick holds the channel state lock.

        The admin thread must not complete its read-modify-write while
        the lock is held (otherwise a running tick's stale in-memory
        save could overwrite the approval); once the lock is released
        the approval proceeds and is persisted.

        The admin polls the non-blocking lock.  A ``Pause`` holds it
        where ``channel_state_lock`` resumes after its yield, i.e. once
        one attempt's ``with`` body has run: with the tick lock held
        that body did nothing, so the approval is not on disk yet.  The
        tick's save then lands before the admin's next attempt.
        """
        state_path = self._seed_state("pair-lockrace", {"bob": {"code": "abcd1234", "ts": 1.0}})
        admin = threading.Thread(
            target=_handle_pairing_admin,
            args=(TelegramAgent, "Telegram", "default", "pair-lockrace", "abcd1234", False),
            name="admin",
            daemon=True,
        )
        with channel_state_lock(state_path, blocking=False) as lock_fp:
            assert lock_fp is not None
            with Pause(inspect.unwrap(channel_state_lock).__code__, _admin_leaving_lock) as pause:
                admin.start()
                assert pause.paused.wait(10), "admin approve never tried the tick lock"
                assert load_channel_state(state_path)["approved_users"] == [], (
                    "admin approve ran while the tick lock was held"
                )
                # Simulate the running tick's save happening under the lock.
                state = load_channel_state(state_path)
                state["failures"] = 1
                save_channel_state(state_path, state)
        admin.join(timeout=10)
        assert not admin.is_alive()
        final = load_channel_state(state_path)
        assert final["approved_users"] == ["bob"]
        assert final["pending_pairing"] == {}
        assert final["failures"] == 1
        assert "Approved user: bob" in capsys.readouterr().out

    def test_a_look_for_the_tick_lock_does_not_wait_out_the_changes_of_accounts(self) -> None:
        """The admin's deadline and a tick's look end while ``state_changes`` is held elsewhere."""
        state_path = self._seed_state("pair-busy", {})
        with ThreadPoolExecutor(max_workers=1) as pool:
            with _channel_agent_utils.state_changes():  # as the deletion of an account does
                assert pool.submit(_admin_gives_up, state_path).result(timeout=10)
                assert not pool.submit(_tick_lock_is_had, state_path).result(timeout=10)
            assert pool.submit(_tick_lock_is_had, state_path).result(timeout=10)

    def test_admin_starts_no_attempt_for_the_tick_lock_after_its_deadline(self) -> None:
        """A tick that ends once the admin's deadline has passed is not waited for.

        The wait is 0.05 s and a poll interval is 0.25 s: the sleep after
        the first attempt ran past the deadline, the attempt after it
        found the lock free, and the admin wrote 0.2 s after it had
        given up by its own clock.  The tick lock is let go right as
        such an attempt starts, so no timing decides the outcome.
        """
        state_path = self._seed_state("pair-late", {})
        with channel_state_lock(state_path, blocking=False) as tick_lock:
            assert tick_lock is not None
            late = partial(_tick_ends_before_a_late_attempt, tick_lock)
            with Pause(inspect.unwrap(channel_state_lock).__code__, late):
                assert _admin_gives_up(state_path)

    def test_list_pending_prints_pairs(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--list-pending prints user_id:code pairs and exits cleanly."""
        self._seed_state(
            "pair-list",
            {
                "bob": {"code": "abcd1234", "ts": 1.0},
                "carol": {"code": "beef5678", "ts": 2.0},
            },
        )
        self._run_main(monkeypatch, ["kiss-telegram", "--channel", "pair-list", "--list-pending"])
        out = capsys.readouterr().out
        assert "bob:abcd1234" in out
        assert "carol:beef5678" in out


class TestModelOverrides:
    """Per-channel model/budget overrides from a real config.json."""

    def test_overrides_applied_when_flags_omitted(self, tmp_path: Path) -> None:
        """channel_model_name/channel_max_budget apply for omitted flags."""
        config = ChannelConfig(tmp_path / "chan", ("token",))
        config.save(
            {
                "token": "x",
                "channel_model_name": "override-model",
                "channel_max_budget": "2.5",
            }
        )
        cfg = config.load()
        assert cfg is not None
        model, budget = resolve_channel_overrides(cfg, None, None, "default-model", 5.0)
        assert model == "override-model"
        assert budget == 2.5

    def test_explicit_cli_values_win(self) -> None:
        """User-passed -m / -b values are never overridden."""
        cfg = {"channel_model_name": "override-model", "channel_max_budget": "2.5"}
        model, budget = resolve_channel_overrides(cfg, "user-model", 9.0, "default-model", 5.0)
        assert model == "user-model"
        assert budget == 9.0

    def test_explicit_values_equal_to_defaults_win(self) -> None:
        """Explicitly passing the default value blocks config overrides."""
        cfg = {"channel_model_name": "override-model", "channel_max_budget": "2.5"}
        model, budget = resolve_channel_overrides(cfg, "default-model", 5.0, "default-model", 5.0)
        assert model == "default-model"
        assert budget == 5.0

    def test_omitted_flags_without_config_use_defaults(self) -> None:
        """Omitted flags with no config resolve to the given defaults."""
        assert resolve_channel_overrides(None, None, None, "dm", 5.0) == ("dm", 5.0)
        assert resolve_channel_overrides({}, None, None, "dm", 5.0) == ("dm", 5.0)

    def test_bad_budget_values_ignored(self) -> None:
        """Unparseable or non-positive budget overrides fall back to default."""
        for bad in ("abc", "nan", "inf", "-1", "0"):
            cfg = {"channel_max_budget": bad}
            _, budget = resolve_channel_overrides(cfg, "m", None, "m", 5.0)
            assert budget == 5.0

    def test_none_config_is_tolerated(self) -> None:
        """A missing adapter config leaves explicit CLI values untouched."""
        assert resolve_channel_overrides(None, "m", 5.0, "dm", 9.0) == ("m", 5.0)

    def test_empty_override_resolves_default_model(self) -> None:
        """An empty channel_model_name resolves to the default model."""
        model, _ = resolve_channel_overrides({}, None, 5.0, "default-model", 5.0)
        assert model == "default-model"


class TestCliOmissionSentinels:
    """-m/-b parse to None when omitted; interactive mode resolves them."""

    def test_parser_defaults_are_none(self) -> None:
        """Omitted -m/-b parse as None so omission is detectable."""
        parser = _build_arg_parser()
        args = parser.parse_args([])
        assert args.model_name is None
        assert args.max_budget is None

    def test_explicit_values_parse_verbatim(self) -> None:
        """Explicit -m/-b values (even equal to defaults) are kept."""
        default_budget = config_module.DEFAULT_CONFIG.max_budget
        parser = _build_arg_parser()
        args = parser.parse_args(["-m", get_default_model(), "-b", str(default_budget)])
        assert args.model_name == get_default_model()
        assert args.max_budget == default_budget

    def test_build_run_kwargs_resolves_omitted_flags(self, tmp_path: Path) -> None:
        """Interactive mode resolves None to the real defaults."""
        parser = _build_arg_parser()
        args = parser.parse_args(["-t", "noop", "-w", str(tmp_path)])
        kwargs = _build_run_kwargs(args)
        assert kwargs["model_name"] == get_default_model()
        assert kwargs["max_budget"] == config_module.DEFAULT_CONFIG.max_budget


class TestTypingIndicator:
    """The best-effort typing-indicator hook."""

    def test_default_send_typing_is_noop_and_not_a_tool(self) -> None:
        """ToolMethodBackend.send_typing exists, no-ops, and is not a tool."""
        backend = ToolMethodBackend()
        backend.send_typing("C1")
        backend.send_typing("C1", "1.0")
        names = [m.__name__ for m in backend.get_tool_methods()]
        assert "send_typing" not in names

    def test_runner_records_typing_call(self, tmp_path: Path) -> None:
        """_notify_typing forwards to the backend's send_typing."""
        backend = RecordingBackend()
        runner = _make_runner(backend, tmp_path / "s.json")
        runner._notify_typing("C1", "1.0")
        assert backend.typing == [("C1", "1.0")]

    def test_typing_failure_is_swallowed(self, tmp_path: Path) -> None:
        """A raising send_typing never breaks the runner."""
        runner = _make_runner(RaisingTypingBackend(), tmp_path / "s.json")
        runner._notify_typing("C1", "1.0")

    def test_backend_without_send_typing_is_tolerated(self, tmp_path: Path) -> None:
        """Backends predating the hook (no send_typing) are fine."""

        class BareBackend:
            """Minimal backend without any typing support."""

        runner = _make_runner(BareBackend(), tmp_path / "s.json")
        runner._notify_typing("C1", "1.0")


class TestThreadContinuations:
    """Thread-continuation selection, pruning, and state continuity."""

    def test_select_thread_followups(self, tmp_path: Path) -> None:
        """Only new, non-bot, allowed, non-empty replies are selected."""
        backend = ThreadBackend()
        runner = _make_runner(backend, tmp_path / "s.json", allow_users=["alice"])
        runner._state = default_channel_state()
        replies: list[dict[str, Any]] = [
            {"user": "alice", "text": "parent", "ts": "100.0"},
            {"user": "alice", "text": "handled question", "ts": "101.0"},
            {"user": "", "bot": True, "text": "bot answer", "ts": "102.0"},
            {"user": "mallory", "text": "not allowed", "ts": "103.0"},
            {"user": "alice", "text": "  ", "ts": "104.0"},
            {"user": "alice", "text": "follow-up A", "ts": "105.0"},
            {"user": "alice", "text": "follow-up B", "ts": "106.0"},
            {"user": "alice", "text": "", "ts": ""},
        ]
        selected = runner._select_thread_followups(replies, "100.0", "101.0")
        assert [m["text"] for m in selected] == ["follow-up A", "follow-up B"]

    def test_followup_during_task_selected_despite_bot_answer(self, tmp_path: Path) -> None:
        """A follow-up that arrived mid-task is selected after the bot posts.

        Deduplication is only on last_reply_ts: follow-up B (ts 102)
        arrived while the previous task ran, so it is older than the
        bot's answer (ts 103) but must still be selected — the old
        behaviour excluded it forever.
        """
        runner = _make_runner(ThreadBackend(), tmp_path / "s.json")
        runner._state = default_channel_state()
        replies: list[dict[str, Any]] = [
            {"user": "alice", "text": "question", "ts": "101.0"},
            {"user": "alice", "text": "follow-up B", "ts": "102.0"},
            {"user": "", "bot": True, "text": "answer", "ts": "103.0"},
        ]
        selected = runner._select_thread_followups(replies, "100.0", "101.0")
        assert [m["text"] for m in selected] == ["follow-up B"]

    def test_thread_rotation_prevents_starvation(self, tmp_path: Path) -> None:
        """At most 20 threads per tick, newest first; ticks rotate so none starves."""
        runner = _make_runner(ThreadBackend(), tmp_path / "s.json")
        runner._state = default_channel_state()
        now = time.time()
        for i in range(25):
            runner._state["threads"][f"thread-{i}"] = {
                "chat_id": f"chat{i}",
                "last_reply_ts": f"{now - i:.4f}",
                "updated_at": now - i,
            }
        first = runner._threads_to_process()
        assert len(first) == 20
        assert first[0] == "thread-0"
        assert runner._state["thread_rotation"] == 20
        second = runner._threads_to_process()
        assert set(first) | set(second) == {f"thread-{i}" for i in range(25)}
        assert {f"thread-{i}" for i in range(20, 25)} <= set(second)

    def test_stale_threads_pruned_by_updated_at(self, tmp_path: Path) -> None:
        """Entries with updated_at older than 7 days are pruned.

        The thread keys here are platform message IDs (huge snowflakes
        and ISO strings) that are meaningless as Unix times — only the
        updated_at stamp may decide staleness.
        """
        state_path = tmp_path / "s.json"
        runner = _make_runner(ThreadBackend(), state_path)
        runner._state = default_channel_state()
        now = time.time()
        runner._state["threads"]["1266434234230768927"] = {
            "chat_id": "c1",
            "last_reply_ts": "1266434234230768927",
            "updated_at": now - 60,
        }
        runner._state["threads"]["2026-01-01T00:00:00Z"] = {
            "chat_id": "c2",
            "last_reply_ts": "2026-01-01T00:00:00Z",
            "updated_at": now - 8 * 24 * 3600,
        }
        runner._prune_stale_threads()
        assert runner._threads_to_process() == ["1266434234230768927"]
        # The pruned state was saved: a missing file would load as the
        # default (empty) state, so the surviving key is asserted too.
        assert list(load_channel_state(state_path)["threads"]) == ["1266434234230768927"]

    def test_pruning_runs_without_thread_poll_support(self, tmp_path: Path) -> None:
        """Stale entries are pruned on ticks of poll-less backends too."""
        state_path = tmp_path / "s.json"
        now = time.time()
        state = default_channel_state()
        state["threads"]["fresh"] = {
            "chat_id": "c1",
            "last_reply_ts": "1.0",
            "updated_at": now - 60,
        }
        state["threads"]["stale"] = {
            "chat_id": "c2",
            "last_reply_ts": "2.0",
            "updated_at": now - 8 * 24 * 3600,
        }
        save_channel_state(state_path, state)
        backend = RecordingBackend()  # no poll_thread_messages
        runner = _make_runner(backend, state_path)
        assert runner.run_once() == 0
        threads = load_channel_state(state_path)["threads"]
        assert "fresh" in threads
        assert "stale" not in threads

    def test_thread_state_read_write_helpers(self, tmp_path: Path) -> None:
        """_store_thread_state persists what _stored_chat_id reads back."""
        state_path = tmp_path / "s.json"
        runner = _make_runner(ThreadBackend(), state_path)
        runner._state = load_channel_state(state_path)
        assert runner._stored_chat_id("100.0") == ""
        before = time.time()
        runner._store_thread_state("100.0", "chat-42", "105.0")
        assert runner._stored_chat_id("100.0") == "chat-42"
        entry = load_channel_state(state_path)["threads"]["100.0"]
        assert entry["chat_id"] == "chat-42"
        assert entry["last_reply_ts"] == "105.0"
        assert entry["updated_at"] >= before

    def test_tick_with_no_new_followups_runs_clean(self, tmp_path: Path) -> None:
        """A tick over known threads with no follow-ups launches nothing."""
        state_path = tmp_path / "s.json"
        now = time.time()
        thread_ts = f"{now - 60:.4f}"
        state = default_channel_state()
        state["threads"][thread_ts] = {
            "chat_id": "c1",
            "last_reply_ts": thread_ts,
            "updated_at": now - 60,
        }
        save_channel_state(state_path, state)
        backend = ThreadBackend(
            thread_replies={
                thread_ts: [{"user": "", "bot": True, "text": "answer", "ts": f"{now - 50:.4f}"}]
            }
        )
        runner = _make_runner(backend, state_path)
        assert runner.run_once() == 0
        assert backend.thread_polls == [thread_ts]
        assert backend.sent == []

    def test_bot_posted_after_detects_direct_reply(self, tmp_path: Path) -> None:
        """A bot message newer than the snapshot suppresses the summary."""
        backend = ThreadBackend(
            thread_replies={
                "100.0": [
                    {"user": "", "bot": True, "text": "old answer", "ts": "102.0"},
                    {"user": "", "bot": True, "text": "direct reply", "ts": "105.0"},
                ]
            }
        )
        runner = _make_runner(backend, tmp_path / "s.json")
        assert runner._bot_posted_after("C1", "100.0", 102.0) is True

    def test_bot_posted_after_ignores_snapshot_and_older(self, tmp_path: Path) -> None:
        """Bot messages at or before the snapshot do not suppress."""
        backend = ThreadBackend(
            thread_replies={
                "100.0": [{"user": "", "bot": True, "text": "old answer", "ts": "102.0"}]
            }
        )
        runner = _make_runner(backend, tmp_path / "s.json")
        assert runner._bot_posted_after("C1", "100.0", 102.0) is False

    def test_bot_posted_after_without_thread_polling(self, tmp_path: Path) -> None:
        """Backends without poll_thread_messages never suppress."""
        runner = _make_runner(RecordingBackend(), tmp_path / "s.json")
        assert runner._bot_posted_after("C1", "100.0", 0.0) is False

    def test_bot_posted_after_poll_failure_is_safe(self, tmp_path: Path) -> None:
        """A failing re-poll falls back to sending the summary."""
        runner = _make_runner(
            ThreadPollFailBackend(poll_error="re-poll failed"), tmp_path / "s.json"
        )
        assert runner._bot_posted_after("C1", "100.0", 0.0) is False


class TestCursorPersistence:
    """Per-channel poll-cursor persistence across ticks."""

    def test_first_tick_polls_zero_and_persists_cursor(self, tmp_path: Path) -> None:
        """The first tick polls with '0' and stores the returned cursor."""
        state_path = tmp_path / "s.json"
        backend = RecordingBackend(cursor="42")
        runner = _make_runner(backend, state_path)
        assert runner.run_once() == 0
        assert backend.polled_oldest == ["0"]
        assert load_channel_state(state_path)["cursor"] == "42"

    def test_next_tick_polls_from_persisted_cursor(self, tmp_path: Path) -> None:
        """A later tick passes the persisted cursor as oldest."""
        state_path = tmp_path / "s.json"
        first = RecordingBackend(cursor="42")
        assert _make_runner(first, state_path).run_once() == 0
        second = RecordingBackend(cursor="43")
        assert _make_runner(second, state_path).run_once() == 0
        assert second.polled_oldest == ["42"]
        assert load_channel_state(state_path)["cursor"] == "43"

    def test_cursor_not_advanced_when_tick_fails_midway(self, tmp_path: Path) -> None:
        """A tick failing while handling a message keeps the old cursor."""

        class MidTickFailBackend(RecordingBackend):
            """Backend whose message handling fails after a successful poll."""

            def strip_bot_mention(self, text: str) -> str:
                """Simulate a failure while processing a polled message."""
                raise ConnectionError("mid-tick failure")

        state_path = tmp_path / "s.json"
        msg = {"user": "alice", "text": "hi", "ts": "1.0"}
        backend = MidTickFailBackend(messages=[msg], cursor="42")
        runner = _make_runner(backend, state_path)
        with pytest.raises(ConnectionError):
            runner.run_once()
        state = load_channel_state(state_path)
        assert state["cursor"] == "0"
        assert state["failures"] == 1

    def test_empty_returned_cursor_keeps_previous(self, tmp_path: Path) -> None:
        """An empty new cursor leaves the persisted cursor unchanged."""
        state_path = tmp_path / "s.json"
        state = default_channel_state()
        state["cursor"] = "42"
        save_channel_state(state_path, state)
        backend = RecordingBackend(cursor="")
        assert _make_runner(backend, state_path).run_once() == 0
        assert backend.polled_oldest == ["42"]
        assert load_channel_state(state_path)["cursor"] == "42"

    def test_stateless_runner_always_polls_zero(self, tmp_path: Path) -> None:
        """Without a state path the legacy oldest='0' behaviour remains."""
        backend = RecordingBackend(cursor="42")
        runner = _make_runner(backend, None)
        assert runner._state_path is None
        assert runner._state is None
        assert runner.run_once() == 0
        assert runner.run_once() == 0
        assert backend.polled_oldest == ["0", "0"]
        assert backend.connect_calls == 2


class TestContinuationFailureCursor:
    """Cursor commit and retry semantics for failed thread continuations."""

    @staticmethod
    def _seed_state(state_path: Path, thread_ts: str, last_reply_ts: str) -> None:
        """Persist a state with cursor '42' and one known thread."""
        state = default_channel_state()
        state["cursor"] = "42"
        state["threads"][thread_ts] = {
            "chat_id": "c1",
            "last_reply_ts": last_reply_ts,
            "updated_at": time.time(),
        }
        save_channel_state(state_path, state)

    def test_failed_launch_keeps_cursor_and_last_reply_ts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A raising continuation launch keeps the old cursor and marker."""
        state_path = tmp_path / "s.json"
        self._seed_state(state_path, "100.0", "101.0")
        backend = ThreadBackend(
            cursor="99",
            thread_replies={"100.0": [{"user": "alice", "text": "follow up", "ts": "105.0"}]},
        )
        _point_launcher_at(monkeypatch, tmp_path / "no-daemon.json")
        runner = _make_runner(backend, state_path)
        assert runner.run_once() == 0
        assert any(
            "Error processing your message" in text and "no endpoint file" in text
            for _, text, _ in backend.sent
        ), "the continuation launch must be attempted and fail at the daemon"
        state = load_channel_state(state_path)
        assert state["cursor"] == "42", "a failed continuation must keep the old cursor"
        assert state["threads"]["100.0"]["last_reply_ts"] == "101.0", (
            "last_reply_ts must not advance on a failed launch"
        )
        assert state["failures"] == 0, "launch failures are not transport failures"

    def test_retried_followup_selected_despite_error_reply(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, launch_daemon: RecordingDaemon
    ) -> None:
        """The next tick retries the follow-up even with the bot error reply posted."""
        state_path = tmp_path / "s.json"
        self._seed_state(state_path, "100.0", "101.0")
        failing = ThreadBackend(
            cursor="99",
            thread_replies={"100.0": [{"user": "alice", "text": "follow up", "ts": "105.0"}]},
        )
        # A scoped patch: leaving the block points the launcher back at
        # launch_daemon, whose teardown then restores the original value.
        with monkeypatch.context() as patch:
            _point_launcher_at(patch, tmp_path / "no-daemon.json")
            assert _make_runner(failing, state_path).run_once() == 0
        assert launch_daemon.run_commands == []
        retry_backend = ThreadBackend(
            cursor="99",
            thread_replies={
                "100.0": [
                    {"user": "alice", "text": "follow up", "ts": "105.0"},
                    {
                        "user": "",
                        "bot": True,
                        "text": "Error processing your message: daemon down",
                        "ts": "106.0",
                    },
                ]
            },
        )
        runner = _make_runner(retry_backend, state_path)
        assert runner.run_once() == 1
        assert any("follow up" in p for p in launch_daemon.launched_prompts), (
            "the bot error reply must not suppress the retried follow-up"
        )
        state = load_channel_state(state_path)
        assert state["cursor"] == "99"
        assert state["threads"]["100.0"]["last_reply_ts"] == "105.0"

    def test_successful_continuation_advances_cursor(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, launch_daemon: RecordingDaemon
    ) -> None:
        """A fully successful continuation tick commits the new cursor."""
        # A gateway tick is a cron command job, whose environment says so.
        monkeypatch.setenv("KISS_CRON_JOB", "1")
        state_path = tmp_path / "s.json"
        self._seed_state(state_path, "100.0", "101.0")
        backend = ThreadBackend(
            cursor="99",
            thread_replies={"100.0": [{"user": "alice", "text": "follow up", "ts": "105.0"}]},
        )
        runner = _make_runner(backend, state_path)
        assert runner.run_once() == 1
        # The continuation resumed the seeded chat on the wire and the
        # thread now carries the chat id the daemon reported.  The task
        # answers a person, so it is no cron run, whatever ran the tick.
        wire = launch_daemon.run_commands[-1]
        assert (wire["chatId"], wire["cronJob"]) == ("c1", False)
        state = load_channel_state(state_path)
        assert state["cursor"] == "99"
        assert state["threads"]["100.0"]["last_reply_ts"] == "105.0"
        assert state["threads"]["100.0"]["chat_id"] == "chat-cont"
        assert any(_CONTINUATION_TEXT in text for _, text, _ in backend.sent)
        # A one-shot run in the same job (``kiss-telegram -t ...`` scheduled
        # as a command) is a cron run: the launcher leaves the answer to
        # the client, which reads the variable.
        _kiss_web_launcher.run_agent_via_kiss_web(
            _kiss_web_launcher.KissWebChatAgent("probe"), "scheduled digest"
        )
        assert launch_daemon.run_commands[-1]["cronJob"] is True

    def test_followup_past_the_first_page_of_a_long_thread_is_answered_once(
        self, tmp_path: Path, launch_daemon: RecordingDaemon
    ) -> None:
        """A thread is read from its marker on, page after page, the agent's own post included."""
        state_path = tmp_path / "s.json"
        self._seed_state(state_path, "1.0", "150.0")
        handled = [{"user": "alice", "text": "old", "ts": f"{ts}.0"} for ts in range(2, 151)]
        answers = [{"bot": True, "text": "answer", "ts": f"{ts}.0"} for ts in range(151, 271)]
        fresh = {"user": "alice", "text": "follow up", "ts": "300.0"}
        backend = PagedThreadBackend(
            cursor="99", thread_replies={"1.0": [*handled, *answers, fresh]}
        )
        # More than a page of handled replies, then a whole page of bot posts, come first.
        assert _make_runner(backend, state_path).run_once() == 1
        assert [text for _, text, _ in backend.sent] == [_CONTINUATION_TEXT]
        # The agent answers the next follow-up in the thread itself: no summary is added.
        backend.thread_replies["1.0"].append({"user": "alice", "text": "more", "ts": "400.0"})
        backend.agent_posts = ({"bot": True, "text": "my own answer", "ts": "401.0"},)
        assert _make_runner(backend, state_path).run_once() == 1
        assert len(backend.sent) == 1
        assert load_channel_state(state_path)["threads"]["1.0"]["last_reply_ts"] == "400.0"
        assert _make_runner(backend, state_path).run_once() == 0
        assert len(launch_daemon.launched_prompts) == 2

    def test_followup_of_a_tick_stopped_before_its_reply_was_recorded_runs_again(
        self, tmp_path: Path, launch_daemon: RecordingDaemon
    ) -> None:
        """The marker moves with the reply's ledger entry, not when the task ends."""
        state_path = tmp_path / "s.json"
        self._seed_state(state_path, "100.0", "101.0")
        replies = {"100.0": [{"user": "alice", "text": "follow up", "ts": "105.0"}]}
        stopped = StoppedAfterTaskBackend(cursor="99", thread_replies=replies)
        with pytest.raises(KeyboardInterrupt):
            _make_runner(stopped, state_path).run_once()
        state = load_channel_state(state_path)
        assert (state["threads"]["100.0"]["last_reply_ts"], state["ledger"]) == ("101.0", [])
        backend = ThreadBackend(cursor="99", thread_replies=replies)
        assert _make_runner(backend, state_path).run_once() == 1
        assert [text for _, text, _ in backend.sent] == [_CONTINUATION_TEXT]
        assert load_channel_state(state_path)["threads"]["100.0"]["last_reply_ts"] == "105.0"
        assert len(launch_daemon.launched_prompts) == 2

    @pytest.mark.skipif(IS_WINDOWS, reason="a lock file that is held open cannot be removed")
    @pytest.mark.parametrize("asked_in", ["100.0", "200.0"])
    def test_tick_of_an_account_deleted_as_it_read_a_thread_ends_there(
        self, tmp_path: Path, launch_daemon: RecordingDaemon, asked_in: str
    ) -> None:
        """Such a tick launches no task for a follow-up of that thread and reads no later thread."""
        state_path = tmp_path / "account" / "channel_state_default_gen.json"
        state_path.parent.mkdir()
        self._seed_state(state_path, "100.0", "101.0")
        state = load_channel_state(state_path)
        earlier = {"chat_id": "c2", "last_reply_ts": "201.0", "updated_at": time.time() - 60}
        state["threads"]["200.0"] = earlier  # read after the thread 100.0
        save_channel_state(state_path, state)
        replies = {asked_in: [{"user": "alice", "text": "follow up", "ts": "205.0"}]}
        backend = ReplacedAccountBackend(state_path, cursor="99", thread_replies=replies)
        assert _make_runner(backend, state_path).run_once() == 0
        assert (backend.thread_polls, launch_daemon.launched_prompts) == (["100.0"], [])
        assert backend.sent == []
        assert load_channel_state(state_path) == default_channel_state()

    def test_followup_answered_with_silence_is_not_run_again(self, tmp_path: Path) -> None:
        """A task that asks for no reply settles its follow-up as much as one that is answered."""
        state_path = tmp_path / "s.json"
        self._seed_state(state_path, "100.0", "101.0")
        replies = {"100.0": [{"user": "alice", "text": "thanks", "ts": "105.0"}]}
        backend = ThreadBackend(cursor="99", thread_replies=replies)
        with serve_recording_daemon(
            _kiss_web_launcher, "_ENDPOINT_FILE_OVERRIDE", text="[SILENT]", chat_id="chat-cont"
        ) as silent:
            assert _make_runner(backend, state_path).run_once() == 1
            assert _make_runner(backend, state_path).run_once() == 0
            assert (backend.sent, len(silent.launched_prompts)) == ([], 1)

    def test_thread_poll_failure_keeps_cursor_without_breaker(self, tmp_path: Path) -> None:
        """A thread-poll failure keeps the cursor and skips the breaker."""
        state_path = tmp_path / "s.json"
        self._seed_state(state_path, "100.0", "101.0")
        runner = _make_runner(ThreadPollFailBackend(cursor="99"), state_path)
        assert runner.run_once() == 0
        state = load_channel_state(state_path)
        assert state["cursor"] == "42", "a failed thread poll must keep the old cursor"
        assert state["failures"] == 0, "thread-poll failures are not transport failures"


class TestStateSchemaValidation:
    """JSON-valid but schema-invalid state files are normalized safely."""

    @pytest.mark.parametrize(
        ("raw", "field", "expected"),
        [
            ('{"paused_until": "not-a-number"}', "paused_until", 0.0),
            ('{"paused_until": NaN}', "paused_until", 0.0),
            ('{"paused_until": Infinity}', "paused_until", 0.0),
            ('{"paused_until": true}', "paused_until", 0.0),
            # Finite numbers that no date can show: past the float range, past time_t,
            # and past the calendar.
            pytest.param(
                '{"paused_until": ' + "9" * 400 + "}", "paused_until", 0.0, id="pause-past-float"
            ),
            ('{"paused_until": 1e300}', "paused_until", 0.0),
            ('{"paused_until": 1e17}', "paused_until", 0.0),
            ('{"threads": ["a", "b"]}', "threads", {}),
            ('{"threads": {"t1": "not-a-dict"}}', "threads", {}),
            ('{"failures": "three"}', "failures", 0),
            ('{"failures": -2}', "failures", 0),
            ('{"failures": true}', "failures", 0),
            ('{"ledger": "oops"}', "ledger", []),
            ('{"ledger": [{"channel_id": 1}, "x", 5]}', "ledger", []),
            ('{"approved_users": "bob"}', "approved_users", []),
            ('{"approved_users": ["bob", 5, null]}', "approved_users", ["bob"]),
            ('{"pending_pairing": ["x"]}', "pending_pairing", {}),
            ('{"pending_pairing": {"bob": {"code": 5}}}', "pending_pairing", {}),
            ('{"pending_pairing": {"bob": "code"}}', "pending_pairing", {}),
            ('{"cursor": 5}', "cursor", "0"),
            ('{"cursor": ""}', "cursor", "0"),
            ('{"thread_rotation": -3}', "thread_rotation", 0),
            ('{"thread_rotation": "x"}', "thread_rotation", 0),
        ],
    )
    def test_malformed_field_replaced_with_default(
        self, tmp_path: Path, raw: str, field: str, expected: Any
    ) -> None:
        """Each malformed canonical field falls back to its default."""
        path = tmp_path / "state.json"
        path.write_text(raw, encoding="utf-8")
        assert load_channel_state(path)[field] == expected

    def test_malformed_thread_entry_fields_normalized(self, tmp_path: Path) -> None:
        """Wrong-typed fields inside a thread entry become safe defaults."""
        path = tmp_path / "state.json"
        path.write_text(
            json.dumps(
                {
                    "threads": {
                        "t1": {"chat_id": 5, "last_reply_ts": [1], "updated_at": "x"},
                        "t2": {"chat_id": "c2", "last_reply_ts": "2.0", "updated_at": 10**400},
                    }
                }
            ),
            encoding="utf-8",
        )
        threads = load_channel_state(path)["threads"]
        assert threads["t1"] == {"chat_id": "", "last_reply_ts": "", "updated_at": 0.0}
        # A number past the float range is that field's default; the entry's other fields stay.
        assert threads["t2"] == {"chat_id": "c2", "last_reply_ts": "2.0", "updated_at": 0.0}

    def test_pairing_ts_normalized_to_float(self, tmp_path: Path) -> None:
        """A valid pending code with a bad ts keeps the code, zeroes ts."""
        path = tmp_path / "state.json"
        path.write_text(
            json.dumps({"pending_pairing": {"bob": {"code": "abcd1234", "ts": "bad"}}}),
            encoding="utf-8",
        )
        assert load_channel_state(path)["pending_pairing"]["bob"] == {
            "code": "abcd1234",
            "ts": 0.0,
        }

    def test_valid_ledger_entry_preserved(self, tmp_path: Path) -> None:
        """Well-formed ledger entries survive normalization intact."""
        path = tmp_path / "state.json"
        entry = {"channel_id": "C1", "thread_ts": "1.0", "text": "hi", "created": 2.0}
        path.write_text(json.dumps({"ledger": [entry]}), encoding="utf-8")
        assert load_channel_state(path)["ledger"] == [entry]

    @pytest.mark.parametrize(
        ("raw", "kept"),
        [
            (
                '{"paused_until": "not-a-number", "threads": [], "failures": "x", '
                '"ledger": "oops", "cursor": 7}',
                {},
            ),
            # A pause no date can show is no pause, and the valid field beside it stays.
            ('{"paused_until": 1e300, "approved_users": ["bob"]}', {"approved_users": ["bob"]}),
        ],
    )
    def test_run_once_survives_schema_invalid_state(
        self, tmp_path: Path, raw: str, kept: dict[str, Any]
    ) -> None:
        """A tick over a schema-invalid state file neither crashes nor corrupts."""
        state_path = tmp_path / "state.json"
        state_path.write_text(raw, encoding="utf-8")
        backend = RecordingBackend()
        runner = _make_runner(backend, state_path)
        assert runner.run_once() == 0
        assert backend.polled_oldest == ["0"]
        # The tick records its channel (none here) in the state.
        assert load_channel_state(state_path) == {**default_channel_state(), **kept, "channel": ""}
