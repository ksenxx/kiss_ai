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

These tests write a temporary local endpoint file (not the production
``~/.kiss/sorcar-local.json``) and drive a real client connection.  The
actual self-``SIGTERM`` is replaced on the server instance with a
recorder so the test process is never killed — the test asserts the
acknowledgement is delivered and that the restart trigger is scheduled
and fires after the configured delay.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

import kiss.agents.sorcar.persistence as th
import kiss.server.web_server as web_server_mod
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import LocalReader, LocalWriter, open_local_connection
from kiss.tests.server.conftest import find_free_port, redirect_persistence, restore_persistence


class TestServerReset(IsolatedAsyncioTestCase):
    """Drive the ``serverReset`` command over a real local connection."""

    async def asyncSetUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.saved = redirect_persistence(self.tmpdir)

        certfile = Path(self.tmpdir) / "cert.pem"
        keyfile = Path(self.tmpdir) / "key.pem"
        from kiss.tests.local_ws import _generate_self_signed_cert
        _generate_self_signed_cert(certfile, keyfile)

        self.endpoint_file = Path(self.tmpdir) / "sorcar-local.json"
        self.port = find_free_port()
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=self.port,
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=self.endpoint_file,
        )
        self._reset_fired = asyncio.Event()

        def _record_reset() -> None:
            self._reset_fired.set()

        self.server._trigger_server_reset = _record_reset  # type: ignore[method-assign]
        await self.server.start_async()
        self._writers: list[LocalWriter] = []

    async def asyncTearDown(self) -> None:
        for writer in self._writers:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
        await self.server.stop_async()
        th._close_thread_db()
        restore_persistence(self.saved)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    async def _connect(
        self,
    ) -> tuple[LocalReader, LocalWriter]:
        reader, writer = await open_local_connection(
            self.endpoint_file, limit=16 * 1024 * 1024,
        )
        self._writers.append(writer)
        return reader, writer

    async def _send(
        self, writer: LocalWriter, cmd: dict[str, Any],
    ) -> None:
        writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await writer.drain()

    async def _drain_until(
        self,
        reader: LocalReader,
        predicate: Callable[[dict[str, Any]], bool],
        max_events: int = 100,
        timeout: float = 10.0,
    ) -> dict[str, Any]:
        for _ in range(max_events):
            line = await asyncio.wait_for(reader.readline(), timeout=timeout)
            assert line, "local connection closed unexpectedly"
            msg = json.loads(line.decode("utf-8"))
            assert isinstance(msg, dict)
            if predicate(msg):
                return msg
        raise AssertionError("predicate never matched within budget")

    async def test_server_reset_acks_and_triggers_restart(self) -> None:
        """``serverReset`` broadcasts a notification then fires the restart."""
        reader, writer = await self._connect()

        await self._send(writer, {"type": "serverReset"})

        notification = await self._drain_until(
            reader,
            lambda m: m.get("type") == "notification"
            and "web server" in str(m.get("message", "")).lower(),
        )
        self.assertEqual(notification.get("id"), "server-reset-restarting")
        self.assertEqual(notification.get("severity"), "info")
        self.assertIn("restart", str(notification["message"]).lower())
        self.assertNotEqual(notification.get("type"), "notice")

        await asyncio.wait_for(self._reset_fired.wait(), timeout=5.0)
        self.assertTrue(self._reset_fired.is_set())

    async def test_server_reset_notification_only_to_requesting_window(
        self,
    ) -> None:
        """The reset acknowledgement reaches only the clicking window."""
        reader_a, writer_a = await self._connect()
        reader_b, writer_b = await self._connect()

        await self._send(writer_a, {"type": "serverReset"})

        await self._drain_until(
            reader_a,
            lambda m: m.get("type") == "notification"
            and "web server" in str(m.get("message", "")).lower(),
        )

        await self._send(writer_b, {"type": "activeTasksQuery"})
        seen_notification = False

        def _is_probe_response(msg: dict[str, Any]) -> bool:
            nonlocal seen_notification
            if msg.get("type") == "notification" and "web server" in str(
                msg.get("message", ""),
            ).lower():
                seen_notification = True
            return msg.get("type") == "activeTasksResponse"

        await self._drain_until(reader_b, _is_probe_response)
        self.assertFalse(
            seen_notification,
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
        await self._drain_until(
            reader,
            lambda m: m.get("type") == "notification"
            and m.get("id") == "server-reset-restarting",
        )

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
        await self._drain_until(
            reader,
            lambda m: m.get("type") == "notification"
            and m.get("id") == "server-reset-restarting",
        )
        handle = self.server._server_reset_handle
        self.assertIsNotNone(handle)

        await self._send(writer, {"type": "activeTasksQuery"})
        acks = 0

        def _is_probe_response(msg: dict[str, Any]) -> bool:
            nonlocal acks
            if msg.get("id") == "server-reset-restarting":
                acks += 1
            return msg.get("type") == "activeTasksResponse"

        await self._drain_until(reader, _is_probe_response)
        self.assertEqual(acks, 0, "the second click was acknowledged again")
        self.assertIs(self.server._server_reset_handle, handle)
        await asyncio.wait_for(self._reset_fired.wait(), timeout=5.0)

    async def test_stop_async_cancels_pending_server_reset(self) -> None:
        """A server stopped before the delay elapses never SIGTERMs itself (F9)."""
        reader, writer = await self._connect()
        await self._send(writer, {"type": "serverReset"})
        await self._drain_until(
            reader,
            lambda m: m.get("type") == "notification"
            and m.get("id") == "server-reset-restarting",
        )
        handle = self.server._server_reset_handle
        assert handle is not None
        await self.server.stop_async()
        self.assertTrue(handle.cancelled())
        self.assertIsNone(self.server._server_reset_handle)
        await asyncio.sleep(web_server_mod._SERVER_RESET_DELAY + 0.3)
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
        self.assertIsNone(self.server._server_reset_handle)
        self.assertFalse(self.server._server_reset_flag_path().exists())
        await asyncio.sleep(web_server_mod._SERVER_RESET_DELAY + 0.3)
        self.assertFalse(self._reset_fired.is_set(), "a reset armed during the stop fired")


class TestServerResetComplete(IsolatedAsyncioTestCase):
    """The post-restart "Server restart complete" broadcast.

    Simulates the freshly-respawned daemon by pre-creating the
    pending-reset flag file in the test's url-file directory
    *before* ``start_async`` runs.  The startup path then finds the
    flag, deletes it, and schedules the broadcast for the connections
    present when the production delay (3 s) expires.  The delay is
    not shrunk: 1.0 s ran out before the two TLS + auth handshakes
    of ``_connect`` were done in a process that had not connected
    before (1.1 s on an idle Windows machine, 1.5 s on a loaded one).
    """

    async def asyncSetUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.saved = redirect_persistence(self.tmpdir)

        certfile = Path(self.tmpdir) / "cert.pem"
        keyfile = Path(self.tmpdir) / "key.pem"
        from kiss.tests.local_ws import _generate_self_signed_cert
        _generate_self_signed_cert(certfile, keyfile)

        self.endpoint_file = Path(self.tmpdir) / "sorcar-local.json"
        self.port = find_free_port()
        self.url_file = Path(self.tmpdir) / "remote-url.json"

        flag_path = Path(self.tmpdir) / "server-reset-pending.json"
        flag_path.write_text(
            json.dumps({"requested_at": 0.0, "conn_id": ""}),
            encoding="utf-8",
        )
        self.flag_path = flag_path

        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=self.port,
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=self.url_file,
            local_endpoint_file=self.endpoint_file,
        )
        await self.server.start_async()
        self._writers: list[LocalWriter] = []

    async def asyncTearDown(self) -> None:
        for writer in self._writers:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
        await self.server.stop_async()
        th._close_thread_db()
        restore_persistence(self.saved)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    async def _connect(
        self,
    ) -> tuple[LocalReader, LocalWriter]:
        reader, writer = await open_local_connection(
            self.endpoint_file, limit=16 * 1024 * 1024,
        )
        self._writers.append(writer)
        return reader, writer

    async def _drain_until(
        self,
        reader: LocalReader,
        predicate: Callable[[dict[str, Any]], bool],
        max_events: int = 200,
        timeout: float = 10.0,
    ) -> dict[str, Any]:
        for _ in range(max_events):
            line = await asyncio.wait_for(reader.readline(), timeout=timeout)
            assert line, "local connection closed unexpectedly"
            msg = json.loads(line.decode("utf-8"))
            assert isinstance(msg, dict)
            if predicate(msg):
                return msg
        raise AssertionError("predicate never matched within budget")

    async def test_pending_flag_triggers_complete_notification(
        self,
    ) -> None:
        """Flag file at startup ⇒ broadcast "Server restart complete"."""
        self.assertFalse(
            self.flag_path.exists(),
            "_setup_server must delete the pending-reset flag eagerly",
        )

        reader, _writer = await self._connect()
        notification = await self._drain_until(
            reader,
            lambda m: m.get("type") == "notification"
            and m.get("id") == "server-reset-complete",
        )
        self.assertEqual(notification.get("severity"), "info")
        self.assertIn(
            "restart complete",
            str(notification.get("message", "")).lower(),
        )
        self.assertNotEqual(notification.get("type"), "notice")

    async def test_complete_notification_reaches_every_window(
        self,
    ) -> None:
        """All reconnecting clients see the "restart complete" toast.

        The requesting connection died with the previous daemon, so
        ``connId`` cannot be preserved across the restart.  The
        broadcast must therefore reach every currently-connected
        client — every browser page that was disconnected by the
        SIGTERM.
        """
        reader_a, _writer_a = await self._connect()
        reader_b, _writer_b = await self._connect()

        notif_a = await self._drain_until(
            reader_a,
            lambda m: m.get("type") == "notification"
            and m.get("id") == "server-reset-complete",
        )
        notif_b = await self._drain_until(
            reader_b,
            lambda m: m.get("type") == "notification"
            and m.get("id") == "server-reset-complete",
        )
        self.assertNotIn("connId", notif_a)
        self.assertNotIn("connId", notif_b)


class TestServerResetCompleteSuppressed(IsolatedAsyncioTestCase):
    """No flag at startup ⇒ no spurious "Server restart complete" toast.

    A routine launchd kick, crash respawn, or first-ever launch must
    NOT raise the post-restart notification — otherwise the user
    would see "Server restart complete" every time the daemon
    starts, which is misleading.
    """

    async def asyncSetUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.saved = redirect_persistence(self.tmpdir)

        certfile = Path(self.tmpdir) / "cert.pem"
        keyfile = Path(self.tmpdir) / "key.pem"
        from kiss.tests.local_ws import _generate_self_signed_cert
        _generate_self_signed_cert(certfile, keyfile)

        self.endpoint_file = Path(self.tmpdir) / "sorcar-local.json"
        self.port = find_free_port()
        self.url_file = Path(self.tmpdir) / "remote-url.json"

        self._saved_delay = web_server_mod._SERVER_RESET_COMPLETE_DELAY
        web_server_mod._SERVER_RESET_COMPLETE_DELAY = 0.1

        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=self.port,
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=self.url_file,
            local_endpoint_file=self.endpoint_file,
        )
        await self.server.start_async()
        self._writers: list[LocalWriter] = []

    async def asyncTearDown(self) -> None:
        web_server_mod._SERVER_RESET_COMPLETE_DELAY = self._saved_delay
        for writer in self._writers:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
        await self.server.stop_async()
        th._close_thread_db()
        restore_persistence(self.saved)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    async def test_no_flag_means_no_complete_notification(self) -> None:
        """Absent flag ⇒ no "server-reset-complete" toast appears."""
        reader, writer = await open_local_connection(
            self.endpoint_file, limit=16 * 1024 * 1024,
        )
        self._writers.append(writer)

        await asyncio.sleep(0.5)
        writer.write(
            json.dumps({"type": "activeTasksQuery"}).encode("utf-8") + b"\n",
        )
        await writer.drain()

        saw_complete = False
        for _ in range(50):
            line = await asyncio.wait_for(reader.readline(), timeout=2.0)
            assert line
            msg = json.loads(line.decode("utf-8"))
            assert isinstance(msg, dict)
            if (
                msg.get("type") == "notification"
                and msg.get("id") == "server-reset-complete"
            ):
                saw_complete = True
                break
            if msg.get("type") == "activeTasksResponse":
                break
        self.assertFalse(
            saw_complete,
            "no pending flag must NOT raise a 'Server restart "
            "complete' toast — that would fire on every cold start",
        )
