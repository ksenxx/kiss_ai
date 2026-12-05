# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a machine and its visitors sign in at the real KISS tunnel server.

``test_visitor_login`` and ``test_users`` test the daemon against a stand-in
of the tunnel server, which answers what the contract says.  Here the daemon
meets the tunnel server itself, ``kiss-relay`` built from this tree
(:mod:`kiss.tests.server.real_relay`): the machine is signed in by the tunnel
server's client, and each visitor's sign-in goes from the daemon's two routes
to ``/v1/visit/start`` and ``/v1/visit/poll`` of the real server.  The one
stand-in is the identity provider, where the test approves or refuses as the
person the sign-in was shown to
(:mod:`kiss.tests.server.identity_provider`).  No browser: the pages are
websockets that speak as ``transport.js`` does.
"""

from __future__ import annotations

import json
import urllib.request

from kiss.core.user_config import load_config
from kiss.server import tunnel_backends, users
from kiss.tests.server.identity_provider import HOST, Person
from kiss.tests.server.real_relay import (  # noqa: F401  (the two fixtures of the case)
    RealRelayCase,
    relay_binary,
    tunnel_server,
)
from kiss.tests.server.test_visitor_login import PASSWORD
from kiss.tests.server.users_harness import GUEST, OWNER

THIRD = "third@example.net"
"""A second user the owner lets sign in."""
STRANGER = "stranger@example.net"
"""Somebody with an account at the identity provider whom the owner did not let in."""
ACCESS_DENIED = "login denied: the identity provider answered access_denied"
"""What the tunnel server says of a sign-in that its person refused."""
NOT_VOUCHED_FOR = (
    "login denied: the identity provider does not vouch for this account's e-mail address"
)
"""What the tunnel server says of an account whose address the provider has not verified."""


class TestVisitorsAtTheRealTunnelServer(RealRelayCase):
    """The owner, a guest, a stranger and somebody who refuses knock at one machine."""

    async def test_the_tunnel_servers_client_signs_the_machine_in(self) -> None:
        """What the client saved is what the daemon reads, and the tunnel server knows it."""
        saved = json.loads((self.home / "relay" / "credentials.json").read_text())
        token = saved["token"]
        self.assertEqual(
            {name: saved[name] for name in ("relay", "name", "requested", "email", "provider")},
            {
                "relay": self.real.secure_url, "name": "box", "requested": "box", "email": OWNER,
                "provider": "okta",
            },
        )
        self.assertEqual(tunnel_backends.account(), OWNER)
        self.assertEqual(tunnel_backends.account_provider(), "okta")
        self.assertEqual(tunnel_backends.relay_token(), (self.real.secure_url, token))
        config = load_config()
        self.assertEqual(
            (config["kiss_relay_url"], config["kiss_relay_name"], config["remote_password"]),
            (self.real.secure_url, "box", PASSWORD),
        )
        self.assertEqual(config["kiss_relay_login_provider"], "okta")

        # The tunnel server knows the token as that of the name it granted to the owner.
        asked = urllib.request.Request(
            f"{self.real.url}/v1/whoami", headers={"Authorization": f"Bearer {token}"},
        )
        with urllib.request.urlopen(asked, timeout=30) as answered:
            self.assertEqual(json.load(answered)["name"], "box")
        granted = self.real.audit("login_success")
        self.assertEqual(
            [(line["email"], line["tenant"], line["provider"]) for line in granted],
            [(OWNER, "box", "okta")],
        )
        self.assertEqual(granted[0]["subject"], Person(OWNER).subject)

        # The daemon tells its pages who owns the machine and how a visitor signs in.
        self.assertEqual(
            await self.refused(""),
            {"type": "auth_required", "signIn": "okta", "signInProviders": ["okta"]},
        )
        owner = await self.open_page(PASSWORD)
        await owner.send("getTunnelStatus")
        status = await owner.event("tunnelStatus")
        self.assertEqual(
            (status["account"], status["provider"], status["server"], status["name"]),
            (OWNER, "okta", self.real.secure_url, "box"),
        )

    async def test_the_owner_signs_in_as_a_visitor_and_gets_in_as_the_owner(self) -> None:
        """The owner's account, approved at the provider, is handed the remote password."""
        answer = await self.sign_in_as(OWNER)
        self.assertEqual(answer, {"status": "ok", "password": PASSWORD, "user": OWNER})
        confirmed = self.real.audit("visit_success")
        self.assertEqual(
            [(line["email"], line["tenant"], line.get("reason")) for line in confirmed],
            [(OWNER, "box", None)],
        )

        # The page that presents what it was handed is the owner's, and may do what an owner may.
        page = await self.open_page(answer["password"])
        told = await page.event("users")
        self.assertEqual((told["me"], told["isOwner"]), (OWNER, True))
        self.assertEqual(
            [(row["email"], row["owner"], row["online"]) for row in told["users"]],
            [(OWNER, True, True)],
        )
        self.assertGreater(told["users"][0]["lastLogin"], 0)
        await page.send("setAllowedUsers", emails=[GUEST])
        status = await page.event("tunnelStatus")
        self.assertEqual((status["allowedUsers"], status["isOwner"]), ([GUEST], True))

    async def test_an_allowed_guest_gets_a_session_and_a_socket_that_works(self) -> None:
        """Let in by the owner, a guest signs in with their own account and uses the machine."""
        owner = await self.open_page(PASSWORD)
        await owner.send("setAllowedUsers", emails=[GUEST])
        await owner.event("tunnelStatus", allowedUsers=[GUEST])
        self.assertEqual(
            await self.refused(""),
            {"type": "auth_required", "signIn": "okta", "signInProviders": ["okta", "google"]},
        )

        answer = await self.sign_in_as(GUEST)
        token = answer["password"]
        self.assertEqual(answer, {"status": "ok", "password": token, "user": GUEST})
        self.assertNotEqual(token, PASSWORD)
        self.assertEqual(
            json.loads((self.home / "users.json").read_text())["sessions"],
            {users.token_digest(token): GUEST},
        )
        # The tunnel server said whose account it is, and that the machine is not theirs.
        confirmed = self.real.audit("visit_success")
        self.assertEqual([(line["email"], line["tenant"]) for line in confirmed], [(GUEST, "box")])
        self.assertIn("the tenant's machine decides", confirmed[0]["reason"])

        # The session is the guest's: each page is told who it is and who else is here.
        guest = await self.open_page(token, visitor="203.0.113.50")
        both = ((OWNER, True), (GUEST, True))
        told_owner, told_guest = await owner.users(*both), await guest.users(*both)
        self.assertEqual((told_owner["me"], told_owner["isOwner"]), (OWNER, True))
        self.assertEqual(
            (told_guest["me"], told_guest["isOwner"], told_guest["chat"]), (GUEST, False, True),
        )
        self.assertEqual(told_guest["users"], told_owner["users"])
        await guest.send("getTunnelStatus")
        status = await guest.event("tunnelStatus")
        self.assertEqual((status["isOwner"], status["account"]), (False, OWNER))

        # Its socket works: what the guest writes to the owner goes through the tunnel server.
        await guest.send("userChatOpen", peer=OWNER)
        opened = await guest.event("userChatOpened", peer=OWNER)
        await guest.send(
            "userChatSend", conversation=opened["conversation"], text="hello", clientId="c-1",
        )
        heard = (await owner.event("userChatEvent", kind="message"))["message"]
        self.assertEqual((heard["sender"], heard["text"]), (GUEST, "hello"))

        # The guest's page leaves: the owner's is told.
        await guest.socket.close()
        await owner.users((OWNER, True), (GUEST, False))

    async def test_a_stranger_is_refused_and_told_so(self) -> None:
        """An account that the tunnel server confirms and the owner did not let in gets nothing."""
        owner = await self.open_page(PASSWORD)
        await owner.send("setAllowedUsers", emails=[GUEST])
        await owner.event("tunnelStatus", allowedUsers=[GUEST])
        visitor = "203.0.113.77"
        answer = await self.sign_in_as(STRANGER, visitor=visitor)
        self.assertEqual(answer, {"status": "denied", "error": users.NOT_ALLOWED})
        # The tunnel server confirmed who it is; it is the machine that refused.
        self.assertEqual([line["email"] for line in self.real.audit("visit_success")], [STRANGER])
        self.assertEqual(self.real.audit("visit_denied"), [])
        self.assertEqual(json.loads((self.home / "users.json").read_text())["sessions"], {})
        # The roster lists whom the owner let in, who has yet to sign in, and not who tried.
        await owner.send("getUsers")
        listed = (await owner.event("users"))["users"]
        self.assertEqual(
            [(row["email"], row["online"], row["lastLogin"] > 0) for row in listed],
            [(OWNER, True, False), (GUEST, False, False)],
        )
        # The refused sign-in counts as a failed login of the address it came from.
        tries = [(await self.refused(f"wrong-{n}", visitor))["type"] for n in range(4)]
        self.assertEqual(tries, ["auth_required"] * 3 + ["auth_locked"])

    async def test_who_refuses_at_the_provider_is_told_so(self) -> None:
        """A refusal, and an address nobody vouches for: the page is told in the server's words."""
        assert self.real.issuer is not None
        begun = await self.begin_sign_in()
        self.assertEqual(begun["status"], 200, begun)
        page = f"https://{HOST}/activate"
        self.assertEqual(
            (begun["url"], begun["completeUrl"], begun["provider"], begun["interval"]),
            (page, f"{page}?user_code={begun['code']}", "okta", 1),
        )
        self.assertEqual(self.real.issuer.codes[-1], begun["code"])
        self.real.issuer.refuse(begun["code"])
        self.assertEqual(await self.outcome(begun), {"status": "denied", "error": ACCESS_DENIED})
        # The sign-in is over: its ticket gets nobody in later.
        self.assertEqual((await self.outcome(begun))["status"], "expired")

        # The owner's own address from an account that the provider does not vouch for.
        begun = await self.begin_sign_in()
        self.real.issuer.approve(begun["code"], Person(OWNER, verified=False))
        self.assertEqual(await self.outcome(begun), {"status": "denied", "error": NOT_VOUCHED_FOR})
        self.assertEqual(
            [line["reason"] for line in self.real.audit("visit_denied")],
            [ACCESS_DENIED.removeprefix("login denied: "),
             NOT_VOUCHED_FOR.removeprefix("login denied: ")],
        )
        self.assertEqual(self.real.audit("visit_success"), [])
        self.assertFalse((self.home / "users.json").exists())

    async def test_the_roster_and_the_users_event_name_who_signed_in(self) -> None:
        """Three people on four devices: each page is told who it is and who the others are."""
        owner = await self.open_page(PASSWORD)
        await owner.send("setAllowedUsers", emails=[GUEST, THIRD])
        await owner.event("tunnelStatus", allowedUsers=[GUEST, THIRD])
        guest = await self.open_page((await self.sign_in_as(GUEST))["password"], "203.0.113.50")
        third = await self.open_page((await self.sign_in_as(THIRD))["password"], "203.0.113.51")
        everyone = ((OWNER, True), (GUEST, True), (THIRD, True))
        told = [await page.users(*everyone) for page in (owner, guest, third)]
        self.assertEqual(
            [(event["me"], event["isOwner"]) for event in told],
            [(OWNER, True), (GUEST, False), (THIRD, False)],
        )
        for event in told:
            self.assertEqual(event["users"], told[0]["users"])
        self.assertEqual([row["owner"] for row in told[0]["users"]], [True, False, False])
        self.assertEqual([row["lastLogin"] > 0 for row in told[0]["users"]], [False, True, True])

        # The owner signs in on a second device: the same person, listed once, now with a date.
        second = await self.open_page((await self.sign_in_as(OWNER))["password"], "203.0.113.10")
        await second.send("getUsers")  # nobody came or went: a page asks who is here
        listed = (await second.users(*everyone))["users"]
        self.assertEqual((listed[0]["email"], listed[0]["lastLogin"] > 0), (OWNER, True))
        # The third user leaves; the others are told, the roster keeps the name.
        await third.socket.close()
        for page in (owner, guest, second):
            await page.users((OWNER, True), (GUEST, True), (THIRD, False))
        # What the tunnel server recorded is those three sign-ins, in their order.
        self.assertEqual(
            [line["email"] for line in self.real.audit("visit_success")], [GUEST, THIRD, OWNER],
        )
