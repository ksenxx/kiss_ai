# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests: the settings-panel "Server reset" button.

The chat page's "Server reset" button (next to "Update") posts a
``serverReset`` command.  The server API
(:meth:`kiss.server.sorcar.ServerApi.server_reset`) routes it to
:meth:`RemoteAccessServer._handle_server_reset`, which
broadcasts a ``notification`` acknowledgement to the requesting window
and then schedules a ``SIGTERM`` to its own process so the supervising
LaunchAgent / systemd unit respawns a fresh daemon.

These tests run a real server (the shared ``_ServerHarness``: a
temporary local endpoint file, not the production
``~/.kiss/sorcar-local.json``) and drive real client connections.  The
actual self-``SIGTERM`` is replaced on the server instance with a
recorder so the test process is never killed — the tests assert the
acknowledgement is delivered and that the restart trigger is scheduled
and fires after the configured delay.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import kiss.server.web_server as web_server_mod
from kiss.server.json_printer import JsonPrinter
from kiss.tests.server.test_server_liveness_and_run_refusals import _ServerHarness

_RESTARTING = "server-reset-restarting"
_COMPLETE = "server-reset-complete"


def _is_notification(msg: dict[str, Any], note_id: str) -> bool:
    """Whether *msg* is the ``notification`` with id *note_id*."""
    return msg.get("type") == "notification" and msg.get("id") == note_id


class TestServerReset(_ServerHarness):
    """Drive the ``serverReset`` command over a real local connection."""

    async def asyncSetUp(self) -> None:
        self._set_up_files()
        self._reset_fired = asyncio.Event()
        self.server._trigger_server_reset = self._reset_fired.set  # type: ignore[method-assign]
        await self._start_server()

    async def test_server_reset_acks_and_triggers_restart(self) -> None:
        """``serverReset`` broadcasts a notification then fires the restart."""
        reader, writer = await self._connect()

        await self._send(writer, {"type": "serverReset"})

        notification = await self._drain_until(
            reader,
            lambda m: m.get("type") == "notification"
            and "web server" in str(m.get("message", "")).lower(),
        )
        self.assertEqual(notification.get("id"), _RESTARTING)
        self.assertEqual(notification.get("severity"), "info")
        self.assertIn("restart", str(notification["message"]).lower())

        await asyncio.wait_for(self._reset_fired.wait(), timeout=5.0)

    async def test_server_reset_notification_only_to_requesting_window(
        self,
    ) -> None:
        """The reset acknowledgement reaches only the clicking window."""
        reader_a, writer_a = await self._connect()
        reader_b, writer_b = await self._connect()

        await self._send(writer_a, {"type": "serverReset"})
        await self._drain_until(reader_a, lambda m: _is_notification(m, _RESTARTING))

        # The acknowledgement was queued before the probe's reply, so a
        # leaked copy would arrive at B before ``activeTasksResponse``.
        await self._send(writer_b, {"type": "activeTasksQuery"})
        frames = await self._collect_frames(
            reader_b, lambda m: m.get("type") == "activeTasksResponse",
        )
        self.assertEqual(frames[-1].get("type"), "activeTasksResponse", frames)
        self.assertFalse(
            [m for m in frames if _is_notification(m, _RESTARTING)],
            "reset notification leaked to a sibling window",
        )

    async def test_server_reset_writes_pending_flag(self) -> None:
        """``_handle_server_reset`` drops the pending-reset flag file.

        The freshly-respawned daemon reads this flag on startup to
        decide whether to emit the paired "Server restart complete"
        notification.  Pinning the on-disk contract here guards
        against a refactor that silently drops the flag and
        therefore silently drops the post-restart toast.
        """
        flag_path = self.server._server_reset_flag_path()
        self.assertFalse(flag_path.exists())

        reader, writer = await self._connect()
        await self._send(writer, {"type": "serverReset"})
        await self._drain_until(reader, lambda m: _is_notification(m, _RESTARTING))

        self.assertTrue(
            flag_path.exists(),
            "_handle_server_reset must persist a pending-reset flag "
            "so the respawned daemon can broadcast 'Server restart "
            "complete'",
        )
        payload = json.loads(flag_path.read_text(encoding="utf-8"))
        self.assertIn("requested_at", payload)
        self.assertIsInstance(payload["requested_at"], (int, float))

    async def test_second_server_reset_while_pending_is_a_noop(self) -> None:
        """Two clicks schedule one SIGTERM and one acknowledgement (F9)."""
        reader, writer = await self._connect()
        await self._send(writer, {"type": "serverReset"})
        await self._send(writer, {"type": "serverReset"})
        await self._drain_until(reader, lambda m: _is_notification(m, _RESTARTING))
        handle = self.server._server_reset_handle
        self.assertIsNotNone(handle)

        await self._send(writer, {"type": "activeTasksQuery"})
        frames = await self._collect_frames(
            reader, lambda m: m.get("type") == "activeTasksResponse",
        )
        self.assertEqual(frames[-1].get("type"), "activeTasksResponse", frames)
        self.assertFalse(
            [m for m in frames if _is_notification(m, _RESTARTING)],
            "the second click was acknowledged again",
        )
        self.assertIs(self.server._server_reset_handle, handle)
        await asyncio.wait_for(self._reset_fired.wait(), timeout=5.0)

    async def test_stop_async_cancels_pending_server_reset(self) -> None:
        """A server stopped before the delay elapses never SIGTERMs itself (F9).

        The reset is handled and the stop entered with no yield to the
        loop in between (``stop_async`` calls off the timer before its
        first ``await``), so the timer is still pending when the stop
        starts however slow the machine is.
        """
        await self.server._handle_server_reset()
        handle = self.server._server_reset_handle
        assert handle is not None
        self.assertFalse(handle.cancelled())

        await self.server.stop_async()
        self._stopped = True

        self.assertTrue(handle.cancelled())
        self.assertIsNone(self.server._server_reset_handle)
        self.assertFalse(self._reset_fired.is_set(), "the cancelled reset fired")

    async def test_server_reset_handled_while_stopping_arms_no_restart(self) -> None:
        """A reset handled after the stop swept the timer arms no new one.

        The stop cancels a pending restart first and then waits for the
        daemon's loops with the connections still open.  A
        ``serverReset`` handled meanwhile armed a timer that nothing
        cancelled: it fired after the stop and sent ``SIGTERM`` to the
        process of the embedder, which has no handler for it.  (The
        timer of a start that fails: ``test_partial_setup_services_stop_wave2``.)
        """
        stop = asyncio.ensure_future(self.server.stop_async())
        # Runs in the stop's first wait, as the handler of a command read just before.
        reset = asyncio.ensure_future(self.server._handle_server_reset())
        await asyncio.gather(stop, reset)
        self._stopped = True
        self.assertIsNone(self.server._server_reset_handle, "a timer was armed during the stop")
        self.assertFalse(self.server._server_reset_flag_path().exists())
        self.assertFalse(self._reset_fired.is_set(), "a reset armed during the stop fired")


class _BroadcastRecorder:
    """Takes the place of a printer's ``broadcast``: records each event, then delivers it."""

    def __init__(self, printer: JsonPrinter) -> None:
        self.events: list[dict[str, Any]] = []
        self._deliver = printer.broadcast
        printer.broadcast = self  # type: ignore[method-assign]

    def __call__(self, event: dict[str, Any]) -> None:
        """Record *event* and broadcast it as the printer would."""
        self.events.append(event)
        self._deliver(event)


class TestServerResetComplete(_ServerHarness):
    """The post-restart "Server restart complete" broadcast.

    A freshly-respawned daemon is simulated by pre-creating the
    pending-reset flag file before ``start_async`` runs.  The startup
    path claims the flag and schedules the broadcast for the
    connections present when the delay expires.  The tests split the
    two halves so neither depends on connecting within a timer window:
    whether the broadcast is emitted is observed by a recorder
    installed before the start, and its delivery to every connected
    window by triggering the real broadcast once the windows are
    connected.
    """

    async def asyncSetUp(self) -> None:
        self._set_up_files()
        self.flag_path = self.server._server_reset_flag_path()
        self.broadcasts = _BroadcastRecorder(self.server._printer)
        saved_delay = web_server_mod._SERVER_RESET_COMPLETE_DELAY
        self.addCleanup(setattr, web_server_mod, "_SERVER_RESET_COMPLETE_DELAY", saved_delay)
        web_server_mod._SERVER_RESET_COMPLETE_DELAY = 0.0

    async def _start_and_collect_complete(self, *, flag: bool) -> list[dict[str, Any]]:
        """Start the server (with a pending flag when *flag*); return its complete toasts.

        The startup broadcast is a loop timer due at once (the delay is
        0).  ``asyncio.sleep`` arms a timer due later, and the loop runs
        due timers in deadline order, so when the sleep returns the
        startup timer, had it been armed, has run: the result does not
        depend on how long anything took.
        """
        if flag:
            self.flag_path.write_text(
                json.dumps({"requested_at": 0.0, "conn_id": ""}), encoding="utf-8",
            )
        await self._start_server()
        await asyncio.sleep(0.01)
        return [e for e in self.broadcasts.events if _is_notification(e, _COMPLETE)]

    async def test_pending_flag_triggers_complete_notification(self) -> None:
        """Flag file at startup ⇒ one "Server restart complete" broadcast."""
        complete = await self._start_and_collect_complete(flag=True)

        self.assertFalse(
            self.flag_path.exists(),
            "_setup_server must delete the pending-reset flag eagerly",
        )
        self.assertEqual(len(complete), 1, self.broadcasts.events)
        self.assertEqual(complete[0].get("severity"), "info")
        self.assertIn("restart complete", str(complete[0].get("message", "")).lower())
        self.assertNotIn("connId", complete[0])

    async def test_no_flag_means_no_complete_notification(self) -> None:
        """No flag at startup ⇒ no spurious "Server restart complete" toast.

        A routine launchd kick, crash respawn, or first-ever launch
        must NOT raise the post-restart notification — otherwise the
        user would see "Server restart complete" every time the daemon
        starts, which is misleading.
        """
        self.assertEqual(await self._start_and_collect_complete(flag=False), [])

    async def test_complete_notification_reaches_every_window(self) -> None:
        """All reconnecting clients see the "restart complete" toast.

        The requesting connection died with the previous daemon, so
        ``connId`` cannot be preserved across the restart.  The
        broadcast must therefore reach every currently-connected
        client — every browser page that was disconnected by the
        SIGTERM.
        """
        await self._start_and_collect_complete(flag=False)
        windows = [await self._connect(), await self._connect()]
        for reader, writer in windows:
            await self._await_dispatch(reader, writer)  # the window is being served

        self.server._broadcast_server_reset_complete()

        for reader, _writer in windows:
            notification = await self._drain_until(
                reader, lambda m: _is_notification(m, _COMPLETE),
            )
            self.assertNotIn("connId", notification)
