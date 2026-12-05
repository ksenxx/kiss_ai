# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a visitor signs in with the owner's account instead of typing the remote password.

The daemon is a real ``RemoteAccessServer`` in a KISS home of the test's own.
The tunnel server's visitor API (``/v1/visit/start``, ``/v1/visit/poll``) is a
real HTTP server on loopback that answers from a script and records what it
was asked.  The visitor is an HTTP client on loopback that sends
``X-Forwarded-For``, as a tunnel's client hands a visitor's requests over.

The deadline of a request is ``kiss.server.http_deadline.Deadline``; a
connection that its server reset before the deadline shuts it down (the
``OSError`` that ``Deadline.expire`` passes over) is in ``test_link_preview``,
whose lookups keep a connection after its answer.
"""

from __future__ import annotations

import asyncio
import http.client
import http.server
import json
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any, cast
from unittest import IsolatedAsyncioTestCase

import pytest
from websockets.asyncio.client import connect
from websockets.typing import Origin

from kiss.core.user_config import save_config
from kiss.server import tunnel_backends, visitor_login
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import nproc_limit_lowered_to_one, thread_start_can_be_starved
from kiss.tests.server._ntfy_emulator import unroutable_base_url
from kiss.tests.server.conftest import find_free_port, sign_in

PASSWORD = "Correct-Horse-Battery-1"
START, POLL = "/v1/visit/start", "/v1/visit/poll"
STARTED = {
    "login_id": "login-1",
    "verification_uri": "https://idp.example.test/activate",
    "verification_uri_complete": "https://idp.example.test/activate?user_code=WDJBMJHT",
    "user_code": "WDJBMJHT",
    "interval": 1,
    "expires_in": 600,
    "provider": "okta",
}
"""What the tunnel server answers to a start: where and with which code the visitor approves it."""
APPROVED = {"email": "owner@example.com", "provider": "okta"}
"""What it answers to a poll once the owner approved the sign-in (an older one: no ``owner``)."""
ANY_ACCOUNT = {"any_account": True, "provider": "google"}
"""What the daemon asks a start for: any account may approve, at the owner's provider."""


class _Handler(http.server.BaseHTTPRequestHandler):
    """Answer a POST from the relay's script."""

    def do_POST(self) -> None:  # noqa: N802
        """Record the request, then give the next answer scripted for its path."""
        relay = cast(_Relay, self.server)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        relay.asked.append((self.path, self.headers["Authorization"], body))
        relay.proceed.wait(30)
        script = relay.answers.get(self.path)
        if script is None:  # hang up without an answer
            self.close_connection = True
            return
        status, answer = script.pop(0) if len(script) > 1 else script[0]
        data = answer if isinstance(answer, bytes) else json.dumps(answer).encode()
        if status == -2:  # a body that never finishes: the answer, then a space a second
            self.send_response(200)
            self.send_header("Content-Length", str(visitor_login.ANSWER_MAX_BYTES))
            self.end_headers()
            self.wfile.write(data)
            self.wfile.flush()
            self._drip()
            return
        if status < 0:  # a raw answer, malformed perhaps, not from BaseHTTPRequestHandler
            self.close_connection = True
            self.wfile.write(
                data.replace(b"$AUTHORIZATION", self.headers["Authorization"].encode())
            )
            return
        self.send_response(status)
        if 300 <= status < 400:
            self.send_header("Location", f"{relay.url}/elsewhere")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_CONNECT(self) -> None:  # noqa: N802
        """As a proxy asked for a tunnel: record the request, then a status line without end."""
        cast(_Relay, self.server).asked.append((self.path, self.headers["Authorization"], None))
        self._drip()

    def _drip(self) -> None:
        """Send a space a second until the script releases the drip or the client is gone."""
        while not cast(_Relay, self.server).drip_release.wait(1):
            try:
                self.wfile.write(b" ")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                break

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Keep the test output free of the request log."""


class _Relay(http.server.ThreadingHTTPServer):
    """The tunnel server's visitor API on loopback.

    Attributes:
        url: Its ``http://`` origin.
        answers: Per path, the ``(status, body)`` answers still to give; the last
            one is given again and again.  A path that has none gets no answer.
        asked: The ``(path, Authorization, body)`` of every request, in order; a
            ``CONNECT`` has its target as the path and no body.
        connections: How many connections were made to it, with a request or without.
        proceed: Cleared to hold every answer back until it is set again.
        drip_release: Cleared to let an answer that never finishes drip, set to end it.
    """

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self.server_address[1]}"
        self.answers: dict[str, list[tuple[int, Any]]] = {START: [(200, STARTED)]}
        self.asked: list[tuple[str, str | None, Any]] = []
        self.connections = 0
        self.proceed = threading.Event()
        self.proceed.set()
        self.drip_release = threading.Event()
        self.drip_release.set()

    def get_request(self) -> tuple[Any, Any]:
        """Accept the next connection, and count it."""
        accepted = super().get_request()
        self.connections += 1
        return accepted


class TestVisitorSignIn(IsolatedAsyncioTestCase):
    """``GET /api/sign-in/start`` and ``/poll`` of a daemon whose user is signed in."""

    @pytest.fixture(autouse=True)
    def _fixtures(
        self, kiss_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A remote password, a tunnel server, and a KISS home signed in to it."""
        for name in ("KISS_RELAY_URL", "KISS_RELAY_NAME", "KISS_RELAY_LOGIN_PROVIDER"):
            monkeypatch.delenv(name, raising=False)
        self.home, self.tmp_path, self.monkeypatch, self.caplog = (
            kiss_home, tmp_path, monkeypatch, caplog,
        )
        self.relay = _Relay()
        threading.Thread(target=self.relay.serve_forever, daemon=True).start()
        save_config({"remote_password": PASSWORD, "kiss_relay_url": self.relay.url})
        sign_in(kiss_home, relay=self.relay.url)

    async def asyncSetUp(self) -> None:
        """Start the daemon, without a tunnel: the visitor's requests come over loopback."""
        self.addCleanup(self.relay.server_close)
        self.addCleanup(self.relay.shutdown)
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=find_free_port(),
            work_dir=str(self.tmp_path),
            use_tunnel=False,
            url_file=self.tmp_path / "remote-url.json",
            local_endpoint_file=self.tmp_path / "local-endpoint.json",
            ntfy_base_url=unroutable_base_url(),
            scheduler=False,
        )
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()

    def _get(self, path: str, visitor: str, *proofs: str) -> tuple[int, dict[str, Any], Any]:
        """GET *path* as the visitor at address *visitor*, with one sign-in header per proof."""
        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=30)
        try:
            conn.putrequest("GET", path, skip_host=True)
            conn.putheader("Host", "box.example.test")
            conn.putheader("X-Forwarded-For", visitor)
            for proof in proofs:
                conn.putheader(visitor_login.HEADER, proof)
            conn.endheaders()
            reply = conn.getresponse()
            return reply.status, json.loads(reply.read()), reply.headers
        finally:
            conn.close()

    async def _start(self, visitor: str = "203.0.113.9") -> tuple[int, dict[str, Any], Any]:
        """Start a sign-in as the visitor at address *visitor*."""
        return await asyncio.to_thread(self._get, "/api/sign-in/start", visitor, "start")

    async def _poll(self, ticket: str, visitor: str = "203.0.113.9") -> dict[str, Any]:
        """Poll the sign-in of *ticket*; the answer of a poll that was served."""
        status, answer, _ = await asyncio.to_thread(self._get, "/api/sign-in/poll", visitor, ticket)
        self.assertEqual(status, 200, answer)
        return answer

    async def _auth(self, *passwords: str, visitor: str = "203.0.113.9") -> list[dict[str, Any]]:
        """Open the web app's socket as *visitor* and try *passwords*: the reply to each."""
        replies = []
        async with connect(
            "ws://box.example.test/ws",
            host="127.0.0.1",
            port=self.server.port,
            origin=Origin("https://box.example.test"),
            additional_headers={"X-Forwarded-For": visitor, "X-Forwarded-Proto": "https"},
        ) as ws:
            for password in passwords:
                await ws.send(json.dumps({"type": "auth", "password": password}))
                while (reply := json.loads(await asyncio.wait_for(ws.recv(), 10)))["type"] in (
                    "update_available", "seaCommands",
                ):
                    pass
                replies.append(reply)
        return replies

    async def test_owner_gets_the_password_once_the_tunnel_server_confirms(self) -> None:
        """Start, approve, poll: the page is handed the password it then authenticates with."""
        self.caplog.set_level(logging.DEBUG)  # no log level shows a secret (see the end)
        self.assertEqual(await self._auth(""), [
            {"type": "auth_required", "signIn": "google", "signInProviders": ["google"]},
        ])
        status, started, headers = await self._start()
        self.assertEqual(status, 200)
        self.assertIn("no-store", headers["Cache-Control"])
        ticket = started.pop("ticket")
        self.assertGreaterEqual(len(ticket), 43)  # 256 bits
        self.assertEqual(
            started,
            {
                "url": STARTED["verification_uri"],
                "code": "WDJBMJHT",
                "completeUrl": STARTED["verification_uri_complete"],
                "provider": "okta",
                "interval": 1,
                "expiresIn": 600,
            },
        )
        self.assertEqual(self.relay.asked, [(START, "Bearer tenant-token", ANY_ACCOUNT)])

        self.relay.answers[POLL] = [(428, {"error": "authorization_pending"}), (200, APPROVED)]
        self.assertEqual(await self._poll(ticket), {"status": "pending"})
        asked = (POLL, "Bearer tenant-token", {"login_id": "login-1"})
        self.assertEqual(self.relay.asked[1:], [asked])
        # The tunnel server is asked no more often than it said: a poll in between waits.
        self.assertEqual(await self._poll(ticket), {"status": "pending"})
        self.assertEqual(len(self.relay.asked), 2)
        await asyncio.sleep(1.05)
        self.assertEqual(await self._poll(ticket), {
            "status": "ok", "password": PASSWORD, "user": "owner@example.com",
        })
        self.assertEqual(await self._poll(ticket), {  # a ticket is good for one answer
            "status": "expired", "error": "This sign-in has ended; start again.",
        })
        self.assertEqual(len(self.relay.asked), 3)
        self.assertEqual([reply["type"] for reply in await self._auth(PASSWORD)], ["auth_ok"])
        for secret in (ticket, "WDJBMJHT", "tenant-token", PASSWORD):
            self.assertNotIn(secret, self.caplog.text)

    async def test_another_account_is_denied_and_counts_as_a_failed_login(self) -> None:
        """What the tunnel server refuses ends the sign-in; a denial is a failed login."""
        refusal = "this account does not own the machine"
        self.relay.answers[POLL] = [
            (403, {"error": refusal}), (403, {}), (410, {}), (401, {}),
            (200, {}), (200, b"not JSON"),  # a 200 that names no owner approves nothing
            (500, {}),
        ]
        outcomes = []
        for visitor in (
            "203.0.113.9", "203.0.113.10", "203.0.113.11", "203.0.113.12",
            "203.0.113.20", "203.0.113.21",
        ):
            ticket = (await self._start(visitor))[1]["ticket"]
            outcomes.append(await self._poll(ticket, visitor))
            self.assertEqual((await self._poll(ticket, visitor))["status"], "expired", visitor)
        ended = "This sign-in has ended; start again."
        self.assertEqual(outcomes, [
            {"status": "denied", "error": refusal},
            {
                "status": "denied",
                "error": "That account is not the one this machine is signed in with.",
            },
            {"status": "expired", "error": ended},
            {"status": "error", "error": "The tunnel server refused the sign-in (HTTP 401)."},
            *[{
                "status": "error",
                "error": "The tunnel server's answer was not understood; "
                "enter the remote password.",
            }] * 2,
        ])
        # A tunnel server in trouble is asked again later; one signed out of is not asked.
        ticket = (await self._start("203.0.113.13"))[1]["ticket"]
        self.assertEqual(await self._poll(ticket, "203.0.113.13"), {"status": "pending"})
        asked = len(self.relay.asked)
        tunnel_backends.logout()
        await asyncio.sleep(1.05)
        self.assertEqual(
            await self._poll(ticket, "203.0.113.13"), {"status": "expired", "error": ended}
        )
        self.assertEqual(len(self.relay.asked), asked)
        sign_in(self.home, relay=self.relay.url)
        # Nor does an approval that arrives after the owner signed out hand out the password.
        self.relay.answers[POLL] = [(200, APPROVED)]
        ticket = (await self._start("203.0.113.14"))[1]["ticket"]
        asked = len(self.relay.asked)
        self.relay.proceed.clear()
        late = asyncio.create_task(self._poll(ticket, "203.0.113.14"))
        while len(self.relay.asked) == asked:
            await asyncio.sleep(0.02)
        tunnel_backends.logout()
        self.relay.proceed.set()
        self.assertEqual(await late, {"status": "expired", "error": ended})
        sign_in(self.home, relay=self.relay.url)

        # The denial above and three wrong passwords are four failed logins; the fifth locks.
        self.assertEqual(len(await self._auth("wrong-1", "wrong-2")), 2)
        self.assertEqual(len(await self._auth("wrong-3")), 1)
        status, started, _ = await self._start()
        self.assertEqual(status, 200)
        self.assertEqual((await self._auth("wrong-4"))[0]["type"], "auth_locked")
        for path, proof in (("start", "start"), ("poll", started["ticket"])):
            status, answer, headers = await asyncio.to_thread(
                self._get, f"/api/sign-in/{path}", "203.0.113.9", proof
            )
            self.assertEqual(
                (status, answer["error"]), (429, "Too many failed logins; try again later.")
            )
            self.assertEqual(headers["Retry-After"], str(answer["retryAfter"]))

    async def test_sign_in_that_cannot_be_offered_says_to_use_the_password(self) -> None:
        """No header, nobody signed in, a tunnel server that cannot help: an error, no ticket."""
        not_here = {"error": "This sign-in is not available here."}
        for path, proofs in (
            ("/api/sign-in/start", ()),  # a page of another site cannot send the header
            ("/api/sign-in/start", ("yes",)),
            ("/api/sign-in/start", ("start", "start")),
            ("/api/sign-in/poll", ()),
        ):
            status, answer, _ = await asyncio.to_thread(self._get, path, "203.0.113.9", *proofs)
            self.assertEqual((status, answer), (403, not_here), (path, proofs))
        self.assertEqual((await self._poll("no-such-ticket"))["status"], "expired")
        self.assertEqual(self.relay.asked, [])

        use_password = "; enter the remote password."
        refused = "The tunnel server refused the sign-in (HTTP {})" + use_password
        unreachable = "The tunnel server cannot be reached" + use_password
        for visitor, (scripted, error) in enumerate((
            ((409, {"error": "no owner"}), refused.format(409)),
            ((307, {}), refused.format(307)),  # the token follows no redirect
            ((200, {**STARTED, "verification_uri": "http://idp.test/"}), refused.format(200)),
            ((200, {**STARTED, "user_code": ""}), refused.format(200)),
            ((200, b"not JSON"), refused.format(200)),
            ((200, b"[" * 100_000), refused.format(200)),  # nor is a huge answer read
            ((404, {}), "This tunnel server cannot sign visitors in yet" + use_password),
            # A redirect to what is no URL at all is an answer that cannot be read.
            ((-1, b"HTTP/1.1 307 Elsewhere\r\nLocation: http://[\r\n\r\n"), unreachable),
            (None, unreachable),  # it hangs up
        )):
            if scripted is None:
                del self.relay.answers[START]
            else:
                self.relay.answers[START] = [scripted]
            status, reply, _ = await self._start(f"198.51.100.{visitor}")
            self.assertEqual((status, reply), (502, {"error": error}), scripted)
        self.assertEqual({path for path, _, _ in self.relay.asked}, {START})
        # Nor is a tunnel server asked that is reached only after the request's deadline:
        # nobody waits for the answer, and a poll sent then would use up an approval.
        # A deadline of a nanosecond has passed when the connection is made, which on
        # loopback takes less than the millisecond that the wait for it is rounded up to.
        # Whether its timer has run by then as well is up to the scheduler.
        asked, connections = len(self.relay.asked), self.relay.connections
        with self.monkeypatch.context() as patch:
            patch.setattr(visitor_login, "RELAY_TIMEOUT_SECONDS", 1e-9)
            status, reply, _ = await self._start("198.51.100.30")
        self.assertEqual((status, reply), (502, {"error": unreachable}))
        # Nor one whose request gets no deadline, because the daemon cannot start one more
        # thread (the two that serve the visitor exist by now): nothing is sent without one.
        if thread_start_can_be_starved():
            with nproc_limit_lowered_to_one():
                status, reply, _ = await self._start("198.51.100.31")
            self.assertEqual((status, reply), (502, {"error": unreachable}))
            self.assertIn("cannot be asked: RuntimeError", self.caplog.text)
        # Nor is one asked another way than over HTTP, as urllib would through a proxy of
        # another kind (the script, here): that connection no deadline would end.
        made = self.relay.connections
        with self.monkeypatch.context() as patch:
            patch.setenv("http_proxy", self.relay.url.replace("http", "ftp", 1))
            patch.setenv("no_proxy", "")  # whatever NO_PROXY was inherited
            status, reply, _ = await self._start("198.51.100.32")
        self.assertEqual((status, reply), (502, {"error": unreachable}))
        self.assertEqual(self.relay.connections, made, "the tunnel server was asked over FTP")
        # The tunnel server's own limit for this machine's visitors is passed on as one.
        self.relay.answers[START] = [(429, {"error": "too many"})]
        status, reply, headers = await self._start("198.51.100.40")
        self.assertEqual((status, reply), (429, {
            "error": "Too many sign-ins were started for this machine; try again later.",
            "retryAfter": 60,
        }))
        self.assertEqual(headers["Retry-After"], "60")
        self.assertEqual(len(self.relay.asked), asked + 1, "the late connection was used")
        if sys.platform == "linux":  # where a connection to loopback is made at once
            self.assertEqual(self.relay.connections, connections + 2, "no late connection")
        # It is asked no more often than it says, however seldom that is.
        self.relay.answers[START] = [(200, {**STARTED, "interval": 90})]
        self.assertEqual((await self._start("198.51.100.41"))[1]["interval"], 90)
        # An answer with the page and the code alone is enough: the rest has defaults.
        bare = {key: STARTED[key] for key in ("login_id", "verification_uri", "user_code")}
        self.relay.answers[START] = [(200, {**bare, "interval": "soon", "provider": "github"})]
        status, reply, _ = await self._start("198.51.100.50")
        self.assertEqual(status, 200)
        self.assertEqual(
            [reply[key] for key in ("completeUrl", "provider", "interval", "expiresIn")],
            ["", "google", 5, 900],
        )
        self.assertIn(f"Visitor sign-in: {self.relay.url}{START} cannot be asked", self.caplog.text)

        # Nobody signed in: the page is not offered the sign-in, and cannot start one.
        tunnel_backends.logout()
        self.assertEqual(await self._auth(""), [{"type": "auth_required"}])
        status, reply, _ = await self._start("198.51.100.99")
        self.assertEqual(status, 403)
        self.assertEqual(
            reply["error"], "Nobody is signed in on this machine" + use_password
        )
        # The private daemon admits no password, so it hands none out either.
        sign_in(self.home, relay=self.relay.url)
        self.server._local_only = True
        self.assertEqual((await self._start("198.51.100.99"))[:2], (403, not_here))

    async def test_malformed_http_does_not_put_the_tenant_credential_in_logs(self) -> None:
        """A relay-controlled parser error is logged without its reflected Authorization."""
        self.relay.answers[START] = [(-1, b"$AUTHORIZATION\r\n\r\n")]
        status, answer, _ = await self._start()
        self.assertEqual(status, 502, answer)
        self.assertNotIn("tenant-token", self.caplog.text)
        self.assertIn("BadStatusLine", self.caplog.text)
        # Nor does a saved token that no header can carry: the error for it can quote it.
        credentials = self.home / "relay" / "credentials.json"
        saved = json.loads(credentials.read_text())
        for unusable in ("tenant-token\n", "tenant-token-\u2713"):
            credentials.write_text(json.dumps({**saved, "token": unusable}))
            status, answer, _ = await self._start()
            self.assertEqual(status, 502, answer)
        self.assertNotIn("tenant-token", self.caplog.text)
        self.assertIn("ValueError", self.caplog.text)
        self.assertIn("UnicodeEncodeError", self.caplog.text)
        self.assertEqual(len(self.relay.asked), 1)

    async def test_denial_does_not_echo_the_tenant_credential(self) -> None:
        """A broken relay cannot reflect its bearer token to an unauthenticated visitor."""
        self.relay.answers[POLL] = [
            (403, {"error": "Rejected Authorization: Bearer tenant-token; try another account"})
        ]
        ticket = (await self._start())[1]["ticket"]
        answer = await self._poll(ticket)
        self.assertEqual(answer["status"], "denied")
        self.assertNotIn("tenant-token", answer["error"])
        self.assertIn("try another account", answer["error"])

    async def test_slow_drip_answers_have_a_total_deadline(self) -> None:
        """Four responsive but unfinished answers cannot monopolize every relay slot."""
        # Longer than the second between two bytes: only the total deadline ends them.
        self.monkeypatch.setattr(visitor_login, "RELAY_TIMEOUT_SECONDS", 2.0)
        self.relay.drip_release.clear()
        # One of the four is for an https:// tunnel server behind a proxy (the script,
        # too) whose answer to CONNECT never finishes: the deadline holds before TLS.
        self.monkeypatch.setenv("https_proxy", self.relay.url)
        self.monkeypatch.setenv("no_proxy", "127.0.0.1")  # whatever NO_PROXY was inherited
        self.monkeypatch.setenv("KISS_RELAY_URL", "https://relay.example.test")
        sign_in(self.home, relay="https://relay.example.test")
        waiting = [asyncio.create_task(self._start("192.0.2.3"))]
        while not self.relay.asked:
            await asyncio.sleep(0.02)
        # The proxy is asked for the tunnel and is not shown the token.
        self.assertEqual(self.relay.asked, [("relay.example.test:443", None, None)])
        self.monkeypatch.delenv("KISS_RELAY_URL")
        sign_in(self.home, relay=self.relay.url)
        answers: list[tuple[int, Any]] = [(-2, b"")] * 3
        answers.append((200, STARTED))
        self.relay.answers[START] = answers
        waiting += [
            asyncio.create_task(self._start(f"192.0.2.{index % 2 + 1}"))
            for index in range(3)
        ]
        try:
            while len(self.relay.asked) < 4:
                await asyncio.sleep(0.02)
            # Every one of the four ends at the deadline, while its answer still drips.
            cut = await asyncio.wait_for(
                asyncio.gather(*waiting), visitor_login.RELAY_TIMEOUT_SECONDS + 1
            )
            self.assertEqual([status for status, _, _ in cut], [502] * 4)
            status, answer, _ = await self._start("192.0.2.1")
            self.assertEqual(status, 200, answer)
            # What came before the deadline cut an answer off approves nothing,
            # even when those bytes read as the owner's approval.
            self.relay.answers[POLL] = [(-2, APPROVED)]
            self.assertEqual(await self._poll(answer["ticket"], "192.0.2.1"), {"status": "pending"})
            self.assertEqual(self.relay.asked[-1][0], POLL)
        finally:
            self.relay.drip_release.set()
            await asyncio.gather(*waiting, return_exceptions=True)

    async def test_extreme_expiry_and_interval_numbers_are_clamped(self) -> None:
        """A numeric answer cannot overflow the parser or outlive its sign-in."""
        cases = (
            (10**1000, 1, 900, 1),
            (10**1000, 10**1000, 900, 900),
            (0, None, 1, 1),
            (-10**1000, -10**1000, 1, 1),
        )
        for index, (expires, interval, expected_expiry, expected_interval) in enumerate(cases):
            answer = {**STARTED, "expires_in": expires}
            if interval is not None:
                answer["interval"] = interval
            else:
                answer.pop("interval")
            self.relay.answers[START] = [(200, answer)]
            status, reply, _ = await self._start(f"198.51.100.{150 + index}")
            self.assertEqual(status, 200, reply)
            self.assertEqual(
                (reply["expiresIn"], reply["interval"]),
                (expected_expiry, expected_interval),
            )

    async def test_starts_are_limited(self) -> None:
        """Three starts per address in the window, 32 that wait in all, four requests at once.

        A sign-in waits 2 s and the window lasts as long; both last four
        times longer each time the 34 starts took the machine longer than
        that (3 s on a Windows machine whose daemon, the first of its
        process, was still loading its commands).
        """
        lifetime = 2
        while (tickets := await self._starts_past_both_limits(lifetime)) is None:
            lifetime *= 4
        await asyncio.sleep(lifetime + 0.1)  # the sign-ins end unanswered, the window has passed
        self.assertEqual((await self._poll(tickets[0], f"203.0.{lifetime}.9"))["status"], "expired")
        self.assertEqual((await self._start(f"203.0.{lifetime}.9"))[0], 200)

        # Four requests to the tunnel server at once; a fifth visitor is sent to the password.
        self.relay.proceed.clear()
        asked = len(self.relay.asked)
        waiting = [
            asyncio.create_task(self._start(f"192.0.2.{visitor}")) for visitor in range(4)
        ]
        while len(self.relay.asked) < asked + 4:
            await asyncio.sleep(0.02)
        status, answer, _ = await self._start("192.0.2.200")
        self.assertEqual(status, 502, answer)
        self.assertEqual(len(self.relay.asked), asked + 4)
        self.relay.proceed.set()
        self.assertEqual([(await task)[0] for task in waiting], [200] * 4)

    async def _starts_past_both_limits(self, lifetime: int) -> list[str] | None:
        """Start sign-ins that wait *lifetime* seconds, in a window as long, past both limits.

        Returns:
            The tickets of the three sign-ins of the address that started a
            fourth, or None when the starts took longer than *lifetime*:
            a sign-in had ended by the last start, or a start had left the
            window, and that one was missing for the refusal.  They have
            all ended then when this returns.
        """
        self.monkeypatch.setattr(visitor_login, "START_WINDOW_SECONDS", float(lifetime))
        self.relay.answers[START] = [(200, {**STARTED, "expires_in": lifetime, "interval": 0.2})]
        asked, began = len(self.relay.asked), time.monotonic()
        own = [await self._start(f"203.0.{lifetime}.9") for _ in range(4)]
        asked = len(self.relay.asked) - asked
        others = [(await self._start(f"198.51.{lifetime}.{visitor}"))[0] for visitor in range(29)]
        status, answer, _ = await self._start(f"198.51.{lifetime}.200")
        if time.monotonic() - began >= lifetime:
            await asyncio.sleep(lifetime + 0.1)
            return None
        self.assertEqual([status for status, _, _ in own], [200, 200, 200, 429])
        _, refused, headers = own[3]
        self.assertEqual(
            refused["error"], "Too many sign-ins were started from this address; try again later."
        )
        self.assertIn(refused["retryAfter"], range(1, lifetime + 2))
        self.assertEqual(headers["Retry-After"], str(refused["retryAfter"]))
        self.assertEqual(asked, 3, "a refused start asked the tunnel server")
        # With the three of the first address: 32 sign-ins wait for their visitors.
        self.assertEqual(others, [200] * 29)
        self.assertEqual(
            (status, answer),
            (429, {"error": "Too many sign-ins are waiting; try again in a minute.",
                   "retryAfter": 60}),
        )
        return [answer["ticket"] for _, answer, _ in own[:3]]
