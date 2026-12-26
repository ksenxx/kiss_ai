# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the Sorcar server API (``kiss.server.sorcar``).

The user interfaces (the chat page, CLI) may only
talk to the daemon through the command catalog defined in
``kiss.server.sorcar.API``.  These tests exercise the catalog's
validation logic directly and over a REAL local WebSocket connection
to a live :class:`RemoteAccessServer` dispatcher — the exact production
``_ws_handler`` code path every client uses — asserting that:

* commands outside the API are rejected with an ``error`` event
  delivered only to the sender (and stamped with the sender's tab id),
* commands missing a required field are rejected the same way, and
* commands inside the API flow through to their handlers (a valid
  ``activeTasksQuery`` gets its ``activeTasksResponse`` reply).

Moved from ``kiss.tests.webapp.test_server_api`` because the
dependency closure of every test here touches only kiss.core,
kiss.agents.sorcar and kiss.server; the ``media/api.js`` catalog-drift
check stayed behind in tests/webapp.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import tempfile
import threading
import unittest
from collections.abc import AsyncIterator
from typing import Any

from kiss.server.sorcar import API, ApiCommand, validate_command
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import LocalReader, LocalWriter, open_local_connection
from kiss.tests.server.parallel_agent_harness import run_on_loop, shutdown_server, stop_loop


class TestValidateCommand(unittest.TestCase):
    """Branch coverage for :func:`kiss.server.sorcar.validate_command`."""

    def test_non_dict_is_rejected(self) -> None:
        self.assertEqual(
            validate_command(["run"]),
            "Invalid command: expected a JSON object",
        )

    def test_missing_type_is_rejected(self) -> None:
        self.assertEqual(
            validate_command({}), "Invalid command: missing 'type'"
        )

    def test_non_string_type_is_rejected(self) -> None:
        self.assertEqual(
            validate_command({"type": 7}), "Invalid command: missing 'type'"
        )

    def test_unknown_command_is_rejected(self) -> None:
        self.assertEqual(
            validate_command({"type": "bogus"}), "Unknown command: bogus"
        )

    def test_missing_required_field_is_rejected(self) -> None:
        self.assertEqual(
            validate_command({"type": "userAnswer"}),
            "Invalid userAnswer command: missing answer",
        )

    def test_multiple_missing_fields_are_listed(self) -> None:
        self.assertEqual(
            validate_command({"type": "setFavorite"}),
            "Invalid setFavorite command: missing taskId, isFavorite",
        )

    def test_valid_command_passes(self) -> None:
        self.assertIsNone(validate_command({"type": "stop", "tabId": "t"}))
        self.assertIsNone(
            validate_command({"type": "run", "prompt": "hi", "tabId": "t"})
        )

    def test_empty_string_satisfies_required_field(self) -> None:
        self.assertIsNone(validate_command({"type": "auth", "password": ""}))

    def test_catalog_covers_every_backend_handler(self) -> None:
        from kiss.server.server import AgentServer

        missing = set(AgentServer._HANDLERS) - set(API)
        self.assertEqual(missing, set())

    def test_api_command_is_frozen(self) -> None:
        cmd = API["run"]
        self.assertIsInstance(cmd, ApiCommand)
        self.assertEqual(cmd.required, ("prompt",))
        with self.assertRaises(Exception):
            cmd.name = "hacked"  # type: ignore[misc]


class TestServerApiOverLocalConnection(unittest.TestCase):
    """The live daemon dispatcher enforces the API over a real local connection."""

    def setUp(self) -> None:
        # Each stage is undone by a cleanup registered as it is set up, so
        # a failed start still stops the server and the loop; a shutdown
        # that fails or overruns raises instead of closing a running loop.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.loop = asyncio.new_event_loop()
        loop_thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        loop_thread.start()
        self.addCleanup(stop_loop, self.loop, loop_thread)
        self.server = RemoteAccessServer(
            local_endpoint_file=os.path.join(tmp.name, "sorcar-local.json"),
            url_file=os.path.join(tmp.name, "remote-url.json"),
        )
        self.addCleanup(shutdown_server, self.server, self.loop)
        # Loopback WSS on an ephemeral port: the production ``_ws_handler``
        # without the public daemon's tunnel, URL file and watchdogs.
        run_on_loop(self.loop, self.server.start_private_async(), timeout=30)

    @contextlib.asynccontextmanager
    async def _connection(
        self,
    ) -> AsyncIterator[tuple[LocalReader, LocalWriter]]:
        """Open a local connection to the daemon, closed when the block ends."""
        reader, writer = await open_local_connection(self.server)
        try:
            yield reader, writer
        finally:
            writer.close()
            await writer.wait_closed()

    @staticmethod
    async def _exchange(
        reader: LocalReader, writer: LocalWriter,
        sent: list[Any], want_type: str | None,
    ) -> dict[str, Any]:
        """Write each of *sent* as a JSON line; return the first reply of type *want_type*.

        With *want_type* None the very first reply is returned, whatever
        its type: the cases whose earlier values must draw no reply.
        """
        for value in sent:
            writer.write(json.dumps(value).encode() + b"\n")
        await writer.drain()
        while True:
            line = await asyncio.wait_for(reader.readline(), timeout=10)
            if not line:
                raise AssertionError(f"connection closed before a {want_type!r} event")
            event: dict[str, Any] = json.loads(line)
            if want_type is None or event.get("type") == want_type:
                return event

    async def _talk(self, sent: list[Any], want_type: str | None) -> dict[str, Any]:
        """Run :meth:`_exchange` over a fresh connection."""
        async with self._connection() as (reader, writer):
            return await self._exchange(reader, writer, sent, want_type)

    def _roundtrip(self, sent: list[Any], want_type: str | None) -> dict[str, Any]:
        """Run :meth:`_talk` on the daemon's loop; one that overruns is cancelled there."""
        result: dict[str, Any] = run_on_loop(self.loop, self._talk(sent, want_type), timeout=15)
        return result

    def test_unknown_command_gets_error_reply(self) -> None:
        event = self._roundtrip([{"type": "bogusCommand", "tabId": "tab-x"}], "error")
        self.assertEqual(event["text"], "Unknown command: bogusCommand")
        self.assertEqual(event["tabId"], "tab-x")

    def test_missing_required_field_gets_error_reply(self) -> None:
        event = self._roundtrip([{"type": "userAnswer"}], "error")
        self.assertEqual(
            event["text"], "Invalid userAnswer command: missing answer"
        )
        self.assertNotIn("tabId", event)

    def test_non_object_command_is_dropped_connection_survives(self) -> None:
        event = self._roundtrip([["not", "an", "object"], {"type": "bogusCommand"}], None)
        self.assertEqual(event.get("type"), "error")
        self.assertEqual(event.get("text"), "Unknown command: bogusCommand")

    def test_valid_api_command_reaches_its_handler(self) -> None:
        event = self._roundtrip([{"type": "activeTasksQuery"}], "activeTasksResponse")
        self.assertIn("tabs", event)
        self.assertEqual(event["count"], 0)

    def test_repeated_auth_frame_is_discarded_silently(self) -> None:
        """An ``auth`` frame after the handshake draws no error banner.

        A client re-sending its queued batch after a reconnect can
        replay its ``auth`` frame; the catalog routes it to the no-op
        ``ServerApi.auth`` instead of replying ``Unknown command``.
        """

        event = self._roundtrip(
            [{"type": "auth", "password": "x"}, {"type": "activeTasksQuery"}], None,
        )
        self.assertEqual(event.get("type"), "activeTasksResponse", event)

    def test_error_reply_goes_only_to_the_sender(self) -> None:
        event_a, event_b = run_on_loop(self.loop, self._two_senders(), timeout=15)
        self.assertEqual(event_a.get("type"), "error")
        self.assertEqual(event_a.get("text"), "Unknown command: bogusCommand")
        self.assertEqual(event_b.get("type"), "activeTasksResponse")

    async def _two_senders(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """An unknown command on one connection, then a valid one on a second.

        Each returns its first reply: the second connection's must be its
        own answer, not the first one's error.
        """
        async with self._connection() as a, self._connection() as b:
            event_a = await self._exchange(*a, [{"type": "bogusCommand"}], None)
            event_b = await self._exchange(*b, [{"type": "activeTasksQuery"}], None)
        return event_a, event_b


class TestServerApiCodeBindings(unittest.TestCase):
    """The catalog's handler bindings define the server's code API."""

    def test_every_handler_is_a_server_api_coroutine(self) -> None:
        import inspect

        from kiss.server.sorcar import ServerApi

        for spec in API.values():
            method = getattr(ServerApi, spec.handler, None)
            self.assertIsNotNone(
                method, f"{spec.name}: no ServerApi.{spec.handler}"
            )
            assert method is not None
            self.assertTrue(
                inspect.iscoroutinefunction(method),
                f"ServerApi.{spec.handler} must be async",
            )
            params = list(inspect.signature(method).parameters)
            self.assertEqual(
                params,
                ["self", "cmd", "ctx"],
                f"ServerApi.{spec.handler} has non-uniform signature",
            )

    def test_unknown_handler_name_fails_at_construction(self) -> None:
        from kiss.server import sorcar
        from kiss.server.sorcar import ApiCommand, ServerApi

        bogus = ApiCommand("bogusCmd", handler="no_such_method")
        sorcar.API["bogusCmd"] = bogus
        try:
            with self.assertRaises(TypeError):
                ServerApi(object())  # type: ignore[arg-type]
        finally:
            del sorcar.API["bogusCmd"]

    def test_translate_client_command(self) -> None:
        from kiss.server.sorcar import translate_client_command

        out = translate_client_command(
            {"type": "resumeSession", "id": "c1", "tabId": "t"}
        )
        self.assertEqual(
            out, {"type": "resumeSession", "chatId": "c1", "tabId": "t"}
        )
        keep = {"type": "resumeSession", "id": "x", "chatId": "c2"}
        self.assertEqual(translate_client_command(dict(keep)), keep)
        other = {"type": "stop", "tabId": "t"}
        self.assertEqual(translate_client_command(dict(other)), other)


if __name__ == "__main__":
    unittest.main()
