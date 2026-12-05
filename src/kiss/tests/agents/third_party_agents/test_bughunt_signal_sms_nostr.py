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
  ``send_message`` must raise ``RuntimeError`` on CLI failure. Tested
  end-to-end against a REAL executable ``signal-cli`` stand-in program
  placed on PATH (no mock libraries).
- sms_sea.py: ``from_number`` is a required config key (a config without it is
  invalid and ``connect()`` reports "No Twilio config found."); ``is_from_bot``
  keys on the bot's number. Runtime Twilio API behavior is skipif-guarded because
  the twilio package is optional.
- nostr_sea.py: ``is_from_bot`` must key on the message contract key ``user``
  (with a ``pubkey`` fallback); the pynostr publish flow (skipif-guarded) is
  driven against a loopback WebSocket relay, and publishing with no relay
  configured is refused instead of reported as delivered.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.util import find_spec
from typing import Any

import pytest
from websockets.sync.server import ServerConnection, serve

from kiss.tests.agents.third_party_agents.conftest import install_cli_on_path
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    recording_server,
)
from kiss.tests.agents.third_party_agents.signal_cli import FAKE_SIGNAL_CLI

# The shared stand-in, writing its arguments to ``argv.json`` beside itself first.
ARGV_RECORDING_SIGNAL_CLI = f"""#!/usr/bin/env python3
import json
import sys
from pathlib import Path
Path(__file__).with_name("argv.json").write_text(json.dumps(sys.argv[1:]))
exec({FAKE_SIGNAL_CLI!r})
"""


@pytest.mark.usefixtures("isolated_kiss_home")
class TestSignalBackend(unittest.TestCase):
    """End-to-end tests driving SignalChannelBackend through a real fake signal-cli."""

    def setUp(self) -> None:
        """Install a real executable signal-cli script on PATH and a test config."""
        install_cli_on_path(self, "signal-cli", FAKE_SIGNAL_CLI)
        from kiss.agents.third_party_agents.signal.signal_sea import (
            SignalChannelBackend,
            _config,
        )

        _config.save({"phone_number": "+1BOT"})
        self._backend = SignalChannelBackend()
        self.assertTrue(self._backend.connect())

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
        """Bound state receives the foreign sender and the overflow.

        With ``limit=1`` only the first matching envelope is delivered;
        the second matching one and the foreign sender's are parked in
        ``pending_envelopes`` so the destructive read loses nothing.
        """
        state: dict = {"pending_envelopes": []}
        self._backend.bind_channel_state(state)
        messages, _ = self._backend.poll_messages("+1AAA", "", limit=1)
        self.assertEqual([m["text"] for m in messages], ["hello A1"])
        parked = state["pending_envelopes"]
        self.assertEqual(
            [(e["user"], e["text"]) for e in parked],
            [("+1AAA", "hello A2"), ("+1BBB", "hello B")],
        )

    def test_poll_with_state_delivers_queued_matching_first(self) -> None:
        """Envelopes parked on an earlier tick are delivered before new ones."""
        state: dict = {
            "pending_envelopes": [
                {"ts": "100", "user": "+1AAA", "text": "parked A0"},
                {"ts": "101", "user": "+1CCC", "text": "parked C"},
            ]
        }
        self._backend.bind_channel_state(state)
        messages, _ = self._backend.poll_messages("+1AAA", "", limit=10)
        self.assertEqual([m["text"] for m in messages], ["parked A0", "hello A1", "hello A2"])
        self.assertEqual(
            [(e["user"], e["text"]) for e in state["pending_envelopes"]],
            [("+1CCC", "parked C"), ("+1BBB", "hello B")],
        )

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
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["messages"]), 3)
        self.assertEqual(
            json.loads((cli_dir / "argv.json").read_text()),
            ["-u", "+1BOT", "-o", "json", "receive", "--timeout", "60"],
        )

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

    def test_update_contact_failure_reports_stderr(self) -> None:
        """A nonzero signal-cli exit is reported with its stderr."""
        result = json.loads(self._backend.update_contact("+FAIL", "X"))
        self.assertEqual(result, {"ok": False, "error": "Failed to update contact: invalid number"})

    def test_update_contact_missing_cli_returns_error(self) -> None:
        """A missing signal-cli binary is reported as an error, not raised."""
        self._backend._signal_cli = "/nonexistent/signal-cli"
        result = json.loads(self._backend.update_contact("+1AAA", "Ann"))
        self.assertFalse(result["ok"])
        self.assertTrue(result["error"])

    def test_list_groups_parses_json(self) -> None:
        """list_groups asks for JSON the way signal-cli accepts it and parses the groups."""
        result = json.loads(self._backend.list_groups())
        self.assertEqual(result, {"ok": True, "groups": [{"id": "G1", "name": "Family"}]})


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
        import importlib
        from urllib.parse import urlsplit, urlunsplit

        from kiss.agents.third_party_agents.sms.sms_sea import SMSChannelBackend

        twilio_rest = importlib.import_module("twilio.rest")
        twilio_http = importlib.import_module("twilio.http.http_client")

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

        class LocalTwilioHttpClient(twilio_http.TwilioHttpClient):  # type: ignore[misc, name-defined]
            """Real Twilio transport re-hosted onto the local emulator."""

            local_netloc = ""

            def request(  # noqa: PLR0913
                self,
                method: str,
                url: str,
                params: dict | None = None,
                data: dict | None = None,
                headers: dict | None = None,
                auth: tuple | None = None,
                timeout: float | None = None,
                allow_redirects: bool = False,
            ):
                """Swap the URL's host for the emulator and really send."""
                parts = urlsplit(url)
                local = urlunsplit(
                    ("http", self.local_netloc, parts.path, parts.query, parts.fragment)
                )
                return super().request(
                    method,
                    local,
                    params=params,
                    data=data,
                    headers=headers,
                    auth=auth,
                    timeout=timeout,
                    allow_redirects=allow_redirects,
                )

        with recording_server(Handler) as server:
            LocalTwilioHttpClient.local_netloc = f"127.0.0.1:{server.server_address[1]}"
            backend = SMSChannelBackend()
            backend._client = twilio_rest.Client(
                "AC" + "0" * 32,
                "invalid-token",
                http_client=LocalTwilioHttpClient(timeout=10),
            )
            backend._from_number = "+1BOT"
            messages, cursor = backend.poll_messages("+1AAA", "123.0", limit=5)
            self.assertEqual(messages, [])
            self.assertEqual(cursor, "123.0")
            # The SDK really hit the local Twilio-shaped endpoint.
            self.assertTrue(server.requests, "the emulator never received the request")
            self.assertIn("/2010-04-01/Accounts/AC", server.requests[0]["path"])
            self.assertIn("/Messages.json", server.requests[0]["path"])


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


if __name__ == "__main__":
    unittest.main()
