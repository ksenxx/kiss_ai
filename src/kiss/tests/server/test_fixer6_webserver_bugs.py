# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end regression tests for Fixer-6 findings (F1, F2, F7, F11).

Covers, over REAL objects (no mocks, patches, or fakes):

* F1: ``WebPrinter._send_locks`` must not be re-populated for an
  endpoint that ``remove_client`` already dropped — the re-insert
  race leaked one ``asyncio.Lock`` per lost race for the daemon's
  lifetime.
* F2: ``RemoteAccessServer._auth_failures`` must not grow without
  bound: expired entries are deleted (not written back as empty
  lists) and stale entries of OTHER source IPs are swept when a new
  failure is recorded.
* F7: a ``ready`` command carrying non-str ``tabId`` values (top
  level or inside ``restoredTabs``) must not abort ready handling —
  an unhashable id used to raise ``TypeError`` while processing the
  restored-tab list and skip the remaining restored-tab resumes.
* F11: ``AgentServer._teardown_tab_resources`` must survive a
  duck-typed printer without ``cleanup_tab`` (same getattr-guarded
  contract as every sibling cleanup path).
* A21-3 (audit 2026-11-07): a ``_schedule_send`` that loses the race
  with the loop's close (``is_running`` seen True, the loop closed
  before the wake-up that hands the send over) drops the send AND
  leaves nothing of it behind: no coroutine for the collector's
  "coroutine ... was never awaited" warning, no pending future, no
  backlog, and no open bundle or outbox that a later frame would join.
* A22-1 (audit 2026-11-07): a ``ready`` resumes the tabs bound AFTER
  its wait for the connection's CHATS page, so a tab closed on another
  surface during that wait is not resumed (and reopened) from a stale
  snapshot.

The live-server tests drive a real :class:`RemoteAccessServer` over a
real local WebSocket connection, mirroring the harness of
``test_simplify_web_server_regr.py``.
"""

from __future__ import annotations

import asyncio
import gc
import json
import shutil
import tempfile
import threading
import time
import unittest
import warnings
from functools import partial
from pathlib import Path
from typing import Any, cast

import kiss.agents.sorcar.persistence as th
import kiss.server.web_server as ws_mod
from kiss.core.locked import locked_call
from kiss.server.server import AgentServer
from kiss.server.sorcar import ServerApi
from kiss.server.tab_registry import TabRegistry
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import LocalReader, LocalWriter, open_local_connection
from kiss.tests.server.conftest import (
    clear_agent_states,
    recv_until,
    redirect_persistence,
    restore_persistence,
    run_workers,
)
from kiss.tests.server.pause import Pause, Pauses, any_call, noted


def _queueing_again_on(
    idents: set[int], queued: list[None], frame_locals: dict[str, Any],
) -> bool:
    """Match, on one of the threads *idents*, the ``locked_call`` that queues its second send.

    A *matching* of :class:`Pause` on ``locked_call``: the thread is held
    before it takes the printer's lock, so the loop and the removal can.
    Each queueing of the threads is counted in *queued*.
    """
    fn = frame_locals.get("fn")
    if threading.get_ident() not in idents or getattr(fn, "__name__", "") != "_queue_send":
        return False
    queued.append(None)
    return len(queued) == 2


def _noted_after(
    earlier: threading.Event, called: threading.Event, _frame_locals: dict[str, Any],
) -> bool:
    """Note a call made once *earlier* is set and let it go on: a *matching* of Pause."""
    if earlier.is_set():
        called.set()
    return False


def _resume_of(tab_id: str, seen: threading.Event, frame_locals: dict[str, Any]) -> bool:
    """Note a ``_run_cmd`` of a ``resumeSession`` for *tab_id*, let it go on: a Pause matching."""
    cmd = frame_locals.get("cmd")
    if isinstance(cmd, dict) and cmd.get("type") == "resumeSession" and cmd.get("tabId") == tab_id:
        seen.set()
    return False


class TestFixer6LiveServer(unittest.IsolatedAsyncioTestCase):
    """E2E tests over a real running RemoteAccessServer (local WSS)."""

    async def asyncSetUp(self) -> None:
        # Each cleanup is registered before the next step that can fail
        # (unittest skips asyncTearDown when the set-up fails); they run
        # in reverse, so the client connections close before the server
        # stops and the server stops before the database is restored.
        clear_agent_states()
        self.addCleanup(clear_agent_states)
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-fixer6-live-")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
        )
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()

    async def _connect_local(
        self,
    ) -> tuple[LocalReader, LocalWriter]:
        reader, writer = await open_local_connection(
            self.server, limit=16 * 1024 * 1024,
        )
        self.addAsyncCleanup(self._close_writer, writer)
        return reader, writer

    async def _close_writer(self, writer: LocalWriter) -> None:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass

    async def _send(self, writer: LocalWriter, msg: dict) -> None:
        writer.write(json.dumps(msg).encode("utf-8") + b"\n")
        await writer.drain()

    async def _frames_until_pong(
        self, reader: LocalReader, writer: LocalWriter,
    ) -> list[dict[str, Any]]:
        """Send a ``ping``; return the frames received before its ``pong``.

        A connection's commands are dispatched one after the other, so
        the ``pong`` comes once every earlier command (a ``ready``'s
        registry sync and replays) is done.
        """
        await self._send(writer, {"type": "ping"})
        frames: list[dict[str, Any]] = []
        async with asyncio.timeout(30):
            while (frame := json.loads(await reader.readline()))["type"] != "pong":
                frames.append(frame)
        return frames

    async def _after_scheduled_sends(self) -> None:
        """Return once every send handed to the server's loop so far has taken its first step.

        A hand-off wakes the loop with ``call_soon_threadsafe``, and that
        wake-up starts the sends queued for it, each up to its first wait
        (``_start_sends``; the few sends of these tests fit its one slice
        of time): a callback queued the same way after it, and from there
        with ``call_soon``, runs after those first steps.
        """
        loop = self.server._printer._loop
        assert loop is not None and loop is asyncio.get_running_loop()
        done = loop.create_future()
        loop.call_soon_threadsafe(loop.call_soon, done.set_result, None)
        await asyncio.wait_for(done, 10)

    async def _server_side_writer(self) -> Any:
        """Return the server-side connection of the latest local client."""
        writers: list[Any] = []
        for _ in range(200):
            with self.server._printer._ws_lock:
                writers = list(self.server._printer._local_clients)
            if writers:
                return writers[-1]
            await asyncio.sleep(0.01)
        raise AssertionError("server never registered the local client")

    async def test_send_lock_not_recreated_for_removed_endpoint(self) -> None:
        """A send racing endpoint removal must not leak a _send_locks entry.

        Reproduces the real interleaving deterministically:
        ``_send_to_ws_clients`` snapshots the endpoint list under the
        lock and calls ``_schedule_send`` OUTSIDE it, so removal can
        land in between.  Here removal happens first, then the
        straggler ``_schedule_send`` fires from a worker thread (as a
        broadcast from an agent thread would).
        """
        await self._connect_local()
        printer = self.server._printer
        writer = await self._server_side_writer()
        with printer._ws_lock:
            self.assertIn(writer, printer._pending_sends)
        printer.remove_client(writer)
        with printer._ws_lock:
            self.assertNotIn(writer, printer._send_locks)
            self.assertNotIn(writer, printer._pending_sends)
        data = json.dumps({"type": "notice", "text": "straggler"})
        await asyncio.to_thread(printer._schedule_send, writer, data)
        await self._after_scheduled_sends()
        with printer._ws_lock:
            self.assertNotIn(
                writer, printer._send_locks,
                "_send_locks entry re-created for a removed endpoint",
            )
            self.assertNotIn(writer, printer._pending_sends)

    async def test_send_lock_no_leak_under_connect_disconnect_stress(
        self,
    ) -> None:
        """A removal landing inside a send's hand-off leaves no orphaned send lock.

        The sender is held in the hand-off of its second send, before it
        takes the printer's lock to queue it (:class:`Pause` on the
        ``locked_call`` of ``_queue_send``; the queueing of a send, its
        wake-up of the loop and its tracking are one hold of that lock):
        the first send's start on the loop and the removal both land in
        that window, and the sender's later sends come after the removal.
        """
        printer = self.server._printer
        data = json.dumps({"type": "notice", "text": "x", "tabId": "t"})
        for _ in range(3):
            await self._connect_local()
            writer = await self._server_side_writer()

            senders: set[int] = set()

            def hammer(w: Any = writer, senders: set[int] = senders) -> None:
                senders.add(threading.get_ident())
                for _ in range(5):
                    printer._schedule_send(w, data)

            pause = Pause(locked_call.__code__, partial(_queueing_again_on, senders, []))
            with pause:
                sender = asyncio.ensure_future(asyncio.to_thread(run_workers, [hammer], 30))
                self.assertTrue(await asyncio.to_thread(pause.paused.wait, 10))
                await self._after_scheduled_sends()
                printer.remove_client(writer)
            self.assertEqual(await sender, [])
            self.assertFalse(pause.expired)
        await self._after_scheduled_sends()
        with printer._ws_lock:
            orphans = set(printer._send_locks) - set(printer._pending_sends)
        self.assertFalse(
            orphans, f"orphaned _send_locks entries leaked: {orphans}",
        )

    async def test_ready_with_non_str_tab_ids_still_serviced(self) -> None:
        """Non-str tabId/chatId values must not abort ready handling."""
        reader, writer = await self._connect_local()
        await self._send(
            writer,
            {
                "type": "ready",
                "tabId": {"bad": 1},
                "restoredTabs": [
                    {"tabId": ["evil"], "chatId": 123},
                    {"tabId": "rt-good", "chatId": ""},
                ],
            },
        )
        focus = await recv_until(reader.readline, "focusInput", 10)
        self.assertEqual(focus.get("tabId"), "")
        await self._send(
            writer, {"type": "ready", "tabId": "t-after", "restoredTabs": []},
        )
        focus = await recv_until(reader.readline, "focusInput", 10)
        self.assertEqual(focus.get("tabId"), "t-after")

    async def test_ready_malformed_restored_entry_does_not_abort_loop(
        self,
    ) -> None:
        """Entries after a malformed restoredTabs entry are still processed.

        The LATER (valid) restored tab is still bound to its chat and
        that chat replayed to the connection, once — a malformed entry
        before it must not abort the restored-tab loop.
        """
        task_id, chat_id = await asyncio.to_thread(th._add_task, "restored chat task")
        await asyncio.to_thread(
            th._append_chat_event, {"type": "text_delta", "text": "R"}, task_id=task_id,
        )
        reader, writer = await self._connect_local()
        await self._send(
            writer,
            {
                "type": "ready",
                "tabId": "t-main",
                "restoredTabs": [
                    {"tabId": ["evil"], "chatId": {"also": "bad"}},
                    {"tabId": "rt-later", "chatId": chat_id},
                ],
            },
        )
        frames = await self._frames_until_pong(reader, writer)
        registry = self.server._agent_server.tab_registry
        self.assertIn(("rt-later", chat_id), [tab[:2] for tab in registry.bound_tabs()])
        replays = [
            f for f in frames if f["type"] == "task_events" and f.get("chat_id") == chat_id
        ]
        self.assertEqual(
            [f.get("tabId") for f in replays], ["rt-later"],
            "the restored tab after the malformed entry was not replayed "
            "exactly once — the restored-tab loop aborted or repeated",
        )

    async def test_tab_closed_during_the_history_wait_is_not_resumed(self) -> None:
        """A22-1 (audit 2026-11-07), the ready handler's part: the resumes a ``ready``
        issues follow the registry as it is AFTER the wait for the connection's
        CHATS page, not the snapshot taken before it.  A tab another surface closed
        during that wait (up to 3 s) was resumed from the stale snapshot, and the
        replay's publication reopened it on every surface.  The page's reply is
        held in its worker thread (:class:`Pause` on the real ``_get_history``)
        and the tab closed once the ready is in its wait for it (the entry of
        ``await_history_reply``, after the sync) and before it re-reads the
        registry (``bound_tabs``)."""
        task_id, chat_id = await asyncio.to_thread(th._add_task, "chat A task")
        await asyncio.to_thread(
            th._append_chat_event, {"type": "text_delta", "text": "A"}, task_id=task_id,
        )
        registry = self.server._agent_server.tab_registry
        registry.update_tab("t-stale", chat_id=chat_id, create=True)
        reader, writer = await self._connect_local()
        waiting = threading.Event()
        reread = threading.Event()
        stale_resume = threading.Event()
        page = Pause(AgentServer._get_history.__code__, any_call)
        with Pauses(
            page,
            Pause(ServerApi.await_history_reply.__code__, partial(noted, waiting)),
            Pause(TabRegistry.bound_tabs.__code__, partial(_noted_after, waiting, reread)),
            Pause(
                RemoteAccessServer._run_cmd.__code__,
                partial(_resume_of, "t-stale", stale_resume),
            ),
        ):
            await self._send(writer, {"type": "getHistory", "offset": 0, "generation": 1})
            self.assertTrue(await asyncio.to_thread(page.paused.wait, 10))
            await self._send(writer, {"type": "ready", "tabId": "t-stale", "restoredTabs": []})
            self.assertTrue(await asyncio.to_thread(waiting.wait, 10))
            self.server._agent_server._close_tab("t-stale")
            self.assertFalse(registry.has_tab("t-stale"))
            self.assertFalse(reread.is_set(), "the ready re-read the registry before the close")
            page.release()
            frames = await self._frames_until_pong(reader, writer)
        self.assertFalse(page.expired)
        self.assertTrue(reread.is_set(), "the ready did not re-read the registry after its wait")
        self.assertFalse(
            stale_resume.is_set(), "the ready dispatched a resume of the closed tab",
        )
        self.assertFalse(
            registry.has_tab("t-stale"),
            "the ready resumed the stale snapshot and reopened the closed tab",
        )
        self.assertEqual(
            [f for f in frames if f["type"] == "task_events" and f.get("chat_id") == chat_id],
            [], "the closed tab's chat was replayed from the stale snapshot",
        )


class TestAuthFailureBookkeeping(unittest.TestCase):
    """F2: _auth_failures pruning and cross-IP sweeping (real server)."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-fixer6-auth-")
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_expired_entry_removed_not_kept_as_empty_list(self) -> None:
        stale = time.monotonic() - ws_mod._AUTH_FAIL_WINDOW - 10.0
        self.server._auth_failures["9.9.9.9"] = [stale]
        self.assertEqual(self.server._auth_lock_remaining("9.9.9.9"), 0.0)
        self.assertNotIn(
            "9.9.9.9", self.server._auth_failures,
            "expired IP entry written back as an empty list",
        )

    def test_record_failure_sweeps_stale_entries_of_other_ips(self) -> None:
        stale = time.monotonic() - ws_mod._AUTH_FAIL_WINDOW - 10.0
        for i in range(50):
            self.server._auth_failures[f"10.0.0.{i}"] = [stale]
        fresh_ip = "5.5.5.5"
        self.server._record_auth_failure(fresh_ip)
        self.assertEqual(
            set(self.server._auth_failures), {fresh_ip},
            "stale entries of other IPs were not swept",
        )

    def test_lockout_still_engages_and_fresh_entries_survive_sweep(
        self,
    ) -> None:
        other_ip = "8.8.8.8"
        self.server._record_auth_failure(other_ip)
        ip = "7.7.7.7"
        for _ in range(ws_mod._AUTH_FAIL_MAX):
            self.server._record_auth_failure(ip)
        self.assertGreater(self.server._auth_lock_remaining(ip), 0.0)
        self.assertIn(other_ip, self.server._auth_failures)
        self.assertEqual(self.server._auth_lock_remaining(other_ip), 0.0)


class _BroadcastOnlyPrinter:
    """Duck-typed printer implementing only the broadcast subset.

    Deliberately lacks ``cleanup_tab`` to exercise the getattr-guarded
    printer contract documented on ``_printer_cleanup_tab``.
    """

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def broadcast(self, event: dict[str, Any]) -> None:
        """Record *event* instead of writing it anywhere."""
        self.events.append(event)


class TestTeardownWithDuckTypedPrinter(unittest.TestCase):
    """F11: tab teardown must tolerate printers without cleanup_tab."""

    def test_close_tab_survives_printer_without_cleanup_tab(self) -> None:
        server = AgentServer(printer=cast(Any, _BroadcastOnlyPrinter()))
        server._close_tab("fixer6-tab-x")
        with server._state_lock:
            server._tab_chat_views["fixer6-tab-y"] = "chat-1"
        server._teardown_tab_resources("fixer6-tab-y", None)
        with server._state_lock:
            self.assertNotIn("fixer6-tab-y", server._tab_chat_views)


class TestScheduleSendOnClosingLoop(unittest.TestCase):
    """A send that loses the race with the loop's close leaks no coroutine and stays nowhere."""

    def test_nothing_is_left_of_a_send_when_the_loop_closes_under_the_handoff(self) -> None:
        """The real loop is stopped and closed at the exact hand-off statement.

        The send is for a registered client that takes bundles: one
        that stayed the client's open bundle, or in an open outbox,
        would take the frames queued later with it.

        This is the one test that runs the lines of ``_queue_send``
        that drop such a send; the :class:`Pause` that closes the loop
        at the entry of the wake-up leaves a coverage run's tracing of
        them in place.
        """
        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever, daemon=True)
        # Cleanups run in reverse: stop and join the loop's thread, then close it.
        self.addCleanup(_close_stopped, loop, thread)
        self.addCleanup(_stop_loop, loop, thread)
        thread.start()
        running = threading.Event()
        loop.call_soon_threadsafe(running.set)
        self.assertTrue(running.wait(10), "the loop never ran")
        printer = ws_mod.WebPrinter()
        printer._loop = loop
        endpoint = cast(Any, object())
        printer.add_client(endpoint, bundle=True)
        # At the entry of the wake-up that hands the send to this loop
        # the send is made and ``is_running`` was True a moment ago.
        closing = Pause(
            type(loop).call_soon_threadsafe.__code__, partial(_close_at_handoff, loop, thread),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with closing:
                printer._schedule_send(endpoint, json.dumps({"type": "notice"}))
            gc.collect()
        self.assertTrue(loop.is_closed(), "the hand-off was not held at the closed loop")
        with printer._ws_lock:
            self.assertEqual(printer._pending_sends, {endpoint: set()})
            self.assertEqual(printer._send_backlog, {})
            self.assertEqual(printer._open_bundles, {})
            self.assertIsNone(printer._outbox)
        leaked = [
            str(w.message) for w in caught
            if "never awaited" in str(w.message) and "_locked_send" in str(w.message)
        ]
        self.assertEqual(leaked, [], "a _locked_send coroutine leaked")


def _stop_loop(loop: asyncio.AbstractEventLoop, thread: threading.Thread) -> None:
    """Stop *loop*, run by *thread*, and join *thread* (bounded); a closed loop is left alone."""
    if not loop.is_closed():
        loop.call_soon_threadsafe(loop.stop)
    thread.join(10)


def _close_stopped(loop: asyncio.AbstractEventLoop, thread: threading.Thread) -> None:
    """Close *loop* once *thread*, which ran it, has ended."""
    assert not thread.is_alive(), "the loop's thread is still running"
    loop.close()


def _close_at_handoff(
    loop: asyncio.AbstractEventLoop, thread: threading.Thread, frame_locals: dict[str, Any],
) -> bool:
    """Stop and close *loop* when a wake-up of it starts, never holding it: Pause matching.

    The wake-up this makes to stop the loop is not matched: no hook of
    ``sys.monitoring`` is called on a thread that is in one.
    """
    if frame_locals.get("self") is loop and not loop.is_closed():
        _stop_loop(loop, thread)
        if not thread.is_alive():
            loop.close()
    return False


if __name__ == "__main__":
    unittest.main()
