# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: several users of one machine: who may sign in, their sessions, who is here.

The harness is ``users_harness``: a real daemon signed in to a scripted
tunnel server, and real websockets that reach it as visitors from the
Internet do.  The owner gets in with the remote password; a user the owner
allowed signs in with an account and gets a session token.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import stat
import struct
import sys
import threading
from collections.abc import Iterator
from typing import Any

import pytest

from kiss.agents.sorcar import machines
from kiss.core import guard_proxy, user_config
from kiss.core.user_config import load_config, save_config
from kiss.server import tunnel_backends, users, web_server
from kiss.tests.conftest import IS_WINDOWS, is_root
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.server.parallel_agent_harness import StandInModelServer, tool_call_response
from kiss.tests.server.test_audit1101r10_link_answer_is_its_own import _stand_in
from kiss.tests.server.test_visitor_login import PASSWORD, START
from kiss.tests.server.users_harness import (
    EVENT_SECONDS,
    GUEST,
    OWNER,
    Page,
    UsersCase,
    needs_sandbox,
)

WRONG = {"type": "error", "code": "auth_failed", "text": "Wrong password."}
"""What a page whose credential is no longer good is told before its socket is closed."""
OWNER_ONLY = {"type": "error", "text": "Only the owner of this machine can change this."}
"""What a guest is answered for a command that only the owner may send."""
BABY_TV = "/simpleapp/ws"
"""Where the Baby TV page makes its calls, one socket each."""
PASSWORD_WRITER = """
import json, os, sys
from pathlib import Path
from kiss.core.file_lock import exclusive_file_lock

home = Path(os.environ["KISS_HOME"])
with exclusive_file_lock(home / ".config.lock"):
    print("locked", flush=True)
    sys.stdin.readline()
    stored = json.loads((home / "config.json").read_text())
    (home / "config.new").write_text(json.dumps({**stored, "remote_password": sys.argv[1]}))
    os.replace(home / "config.new", home / "config.json")
"""
"""Another process that changes the settings, as the installer does.

It holds the lock of ``config.json``, says so, and at the next line it reads stores its
argument as the remote password and lets the lock go.
"""


AUTH_OK = {"type": "auth_ok", "local": False, "echoesGeneration": True}
"""How a daemon stand-in lets this daemon's link in."""


@pytest.fixture(scope="module", autouse=True)
def _stop_the_guard_proxy() -> Iterator[None]:
    """End the proxy helper that the programs of this module's guests ran behind."""
    yield
    guard_proxy._stop()


def daemon_without_users(cmd: dict[str, Any]) -> list[dict[str, Any]]:
    """Answer *cmd* as a daemon from before machines told their users: it knows no such command."""
    if cmd["type"] == "ping":
        return [{"type": "pong"}]
    return [{"type": "error", "text": f"Unknown command: {cmd['type']}"}]


async def signed_in(page: Page, row: int, *listed: tuple[str, bool]) -> dict[str, Any]:
    """Return the next ``users`` event of *page* that says when a user signed in.

    Args:
        page: The page that is told.
        row: Where the user is in the event's list.
        listed: The ``(address, online)`` of each user the event lists, in its order.
    """
    while True:
        event = await page.users(*listed)
        if event["users"][row]["lastLogin"]:
            return event


class _HeldModel(StandInModelServer):
    """The daemon's transcription model: its answer, no words, waits for ``released``.

    ``holding`` is set once the model was asked.
    """

    def __init__(self) -> None:
        self.holding = threading.Event()
        self.released = threading.Event()
        super().__init__(self.answer)

    def answer(self, request: dict[str, Any]) -> dict[str, Any]:
        """Return the model's answer to *request* once the test lets it."""
        self.holding.set()
        self.released.wait(120)
        return tool_call_response("none", {})


class TestUsers(UsersCase):
    """The owner and the users the owner allowed on one daemon."""

    async def test_an_allowed_user_signs_in_to_a_session_of_their_own(self) -> None:
        """Allowed by the owner, a user signs in, gets a token, connects and is listed for all."""
        self.caplog.set_level(logging.DEBUG)  # no log level shows a secret (see the end)
        owner = await self.open_page(PASSWORD)
        alone = {"email": OWNER, "owner": True, "online": True, "lastLogin": 0}
        self.assertEqual(
            await owner.event("users"),
            {"type": "users", "me": OWNER, "isOwner": True, "chat": True, "users": [alone]},
        )
        self.assertEqual(
            await self.refused(""),
            {"type": "auth_required", "signIn": "google", "signInProviders": ["google"]},
        )

        # The owner lists a user: the address lower-cased and once, blank entries left out.
        await owner.send("setAllowedUsers", emails=[" Guest@Example.ORG ", GUEST, "  "])
        status = await owner.event("tunnelStatus")
        self.assertEqual((status["allowedUsers"], status["isOwner"]), ([GUEST], True))
        self.assertEqual(load_config()["allowed_users"], [GUEST])
        self.assertEqual(
            await self.refused(""),
            {"type": "auth_required", "signIn": "google", "signInProviders": ["google", "okta"]},
        )
        # The user is on the list at once, before they ever signed in.
        await owner.send("getUsers")
        never = {"email": GUEST, "owner": False, "online": False, "lastLogin": 0}
        self.assertEqual((await owner.event("users"))["users"], [alone, never])

        # The user signs in with the provider they picked and is handed a session token,
        answer = await self.sign_in_as(GUEST, provider="okta")
        token = answer["password"]
        self.assertEqual(answer, {"status": "ok", "password": token, "user": GUEST})
        self.assertGreaterEqual(len(token), 43)  # 32 random bytes
        self.assertNotEqual(token, PASSWORD)
        asked = {"any_account": True, "provider": "okta"}
        self.assertEqual(self.relay.asked[0], (START, "Bearer tenant-token", asked))
        # of which the daemon keeps the SHA-256, in a file of its user's alone,
        stored = self.home / "users.json"
        self.assertEqual(
            json.loads(stored.read_text())["sessions"], {users.token_digest(token): GUEST},
        )
        # (Windows has no mode bits: the file is its user's alone through the profile's ACL)
        self.assertTrue(IS_WINDOWS or stat.S_IMODE(stored.stat().st_mode) == 0o600)
        # and the list says from then on when they signed in.
        await signed_in(owner, 1, (OWNER, True), (GUEST, False))

        # A page that presents the token is that user's: each page is told who it is.
        guest = await self.open_page(token, visitor="203.0.113.50")
        both = ((OWNER, True), (GUEST, True))
        told_owner, told_guest = await owner.users(*both), await guest.users(*both)
        self.assertEqual((told_owner["me"], told_owner["isOwner"]), (OWNER, True))
        self.assertEqual(
            (told_guest["me"], told_guest["isOwner"], told_guest["chat"]), (GUEST, False, True),
        )
        self.assertEqual(told_guest["users"], told_owner["users"])
        await guest.send("getUsers")
        self.assertEqual(await guest.event("users"), told_guest)
        await guest.send("getTunnelStatus")
        status = await guest.event("tunnelStatus")
        self.assertEqual(
            (status["allowedUsers"], status["isOwner"], status["account"]), ([GUEST], False, OWNER),
        )

        # The user's page leaves: the owner's is told they are offline.
        await guest.socket.close()
        await owner.users((OWNER, True), (GUEST, False))
        for secret in (token, PASSWORD, "tenant-token"):
            self.assertNotIn(secret, self.caplog.text)

    @needs_sandbox
    async def test_only_the_owner_changes_who_gets_in(self) -> None:
        """A guest is refused the owner's commands and is never shown the remote password."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        commands: tuple[tuple[str, dict[str, Any]], ...] = (
            ("setAllowedUsers", {"emails": []}),
            ("setTunnelMode", {"mode": "quick"}),
            ("startTunnelLogin", {"provider": "google"}),
            ("tunnelLogout", {}),
            ("saveConfig", {"config": {"remote_password": "Another-Horse-2"}}),
            ("saveConfig", {"config": {"allowed_users": ["x@example.net"], "max_budget": 3}}),
        )
        for kind, fields in commands:
            await guest.send(kind, **fields)
            self.assertEqual(await guest.event("error"), OWNER_ONLY, (kind, fields))
        await guest.send("tunnelLogout", tabId="tab-1")
        self.assertEqual(await guest.event("error"), {**OWNER_ONLY, "tabId": "tab-1"})
        config = load_config()
        self.assertEqual((config["remote_password"], config["allowed_users"]), (PASSWORD, [GUEST]))
        self.assertNotEqual(config["max_budget"], 3)
        self.assertEqual(tunnel_backends.account(), OWNER)

        # The settings of the machine are its owner's: a guest's save changes none of them,
        # and the settings a guest is shown carry no password.
        await guest.send("getConfig")
        self.assertEqual((await guest.event("configData"))["config"]["remote_password"], "")
        budget = config["max_budget"]
        for sent in ({"max_budget": 7}, "no settings"):
            await guest.send("saveConfig", config=sent)
            shown = (await guest.event("configData"))["config"]
            self.assertEqual((shown["max_budget"], shown["remote_password"]), (budget, ""))
        self.assertEqual(load_config()["max_budget"], budget)
        # Settings sent to every page at once are the owner's: no page of a guest gets them.
        self.server._printer.broadcast({"type": "configData", "config": {"remote_password": "x"}})
        self.assertEqual((await owner.event("configData"))["config"]["remote_password"], "x")
        await guest.send("getConfig")  # answered after whatever was sent to the page before
        shown = (await guest.event("configData"))["config"]
        self.assertEqual((shown["max_budget"], shown["remote_password"]), (budget, ""))
        # The owner's own carry it as before.
        await owner.send("getConfig")
        self.assertEqual((await owner.event("configData"))["config"]["remote_password"], PASSWORD)

        # A page whose save finds another password stored than before is told the new one.
        # Not a guest's, whose save stores nothing of the machine's: here another process
        # has stored one since the guest's page was last shown the settings.
        writer = await asyncio.create_subprocess_exec(
            sys.executable, "-c", PASSWORD_WRITER, "Another-Horse-2",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        )
        to_writer, from_writer = writer.stdin, writer.stdout
        assert to_writer is not None and from_writer is not None  # both are pipes
        self.addAsyncCleanup(writer.wait)
        self.addCleanup(to_writer.close)
        # (the line ends as the platform's text streams end one: ``\r\n`` on Windows)
        self.assertEqual((await from_writer.readline()).strip(), b"locked")
        to_writer.write(b"\n")
        self.assertEqual(await writer.wait(), 0)
        await guest.send("saveConfig", config={"max_budget": 8})
        heard: list[dict[str, Any]] = []
        async with asyncio.timeout(EVENT_SECONDS):
            while not heard or heard[-1]["type"] != "configData":
                heard.append(json.loads(await guest.socket.recv()))
        self.assertNotIn("remotePasswordChanged", [event["type"] for event in heard])
        shown = heard[-1]["config"]
        self.assertEqual((shown["max_budget"], shown["remote_password"]), (budget, ""))
        # The owner's page that saves a password is told it, as before; the guest stays in.
        owner = await self.open_page("Another-Horse-2")
        await owner.send("saveConfig", config={"remote_password": "Third-Horse-3"})
        self.assertEqual((await owner.event("remotePasswordChanged"))["password"], "Third-Horse-3")
        await guest.send("getUsers")
        self.assertEqual((await guest.event("users"))["me"], GUEST)

    async def test_the_trajectory_data_is_that_of_the_test_s_own_jobs(self) -> None:
        """The daemon of a test lists the jobs of the test's directory, not the checkout's.

        The jobs of the checkout the tests run from are found by a walk of
        all of it, which lasts as long as the checkout is large: longer
        than a request waits, where a task left millions of directories.
        """
        (self.jobs / "job_2024_01_01_00_00_00_1").mkdir()
        basic = base64.b64encode(f"trajectories:{PASSWORD}".encode()).decode()
        status, body = await asyncio.to_thread(
            self.get, "/api/jobs", "203.0.113.9", "Authorization", f"Basic {basic}",
        )
        self.assertEqual(
            (status, json.loads(body)),
            (200, [{"name": "job_2024_01_01_00_00_00_1", "trajectory_count": 0}]),
        )

    async def test_a_session_ends_with_its_user_and_with_remote_access(self) -> None:
        """Off the list, or with remote access off, a token gets nobody in and its pages end."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        token = guest.credential
        # The token opens its user's own pages and nothing else: the trajectory data, asked
        # over HTTP, is of every job on the machine, so the owner's password alone gets it.
        self.assertEqual(await self.jobs_status(token), 403)
        self.assertEqual(await self.jobs_status("no-such-token", "203.0.113.70"), 401)

        # Taken off the list, the user leaves it and their page is shut out, unasked.
        await owner.send("setAllowedUsers", emails=[])
        await owner.users((OWNER, True))
        self.assertEqual(await guest.shut_out(), WRONG)
        self.assertEqual(json.loads((self.home / "users.json").read_text())["sessions"], {})
        self.assertEqual(await self.jobs_status(token, "203.0.113.71"), 401)
        # The token is a wrong password from then on: the fifth try locks its address out.
        tries = [(await self.refused(token, "203.0.113.60"))["type"] for _ in range(5)]
        self.assertEqual(tries, ["auth_required"] * 4 + ["auth_locked"])

        # Allowed again, the user signs in anew; the token of before stays ended.
        guest = await self.guest_page(owner, "203.0.113.61")
        self.assertEqual((await self.refused(token, "203.0.113.62"))["type"], "auth_required")
        # With remote access off (no remote password) the page is shut out and no token gets in,
        await owner.send("saveConfig", config={"remote_password": ""})
        self.assertEqual(await guest.shut_out(), WRONG)
        self.assertEqual((await self.refused(guest.credential))["code"], "localhost_only")
        self.assertEqual(await self.jobs_status(guest.credential), 403)
        # and with it on again the session is as good as before.
        save_config({"remote_password": PASSWORD})
        guest = await self.open_page(guest.credential, "203.0.113.61")
        self.assertEqual((await guest.users((OWNER, False), (GUEST, True)))["me"], GUEST)

    async def test_the_pages_are_told_when_the_list_is_edited_by_hand(self) -> None:
        """``allowed_users`` changed in ``config.json`` by something else: every page follows."""
        owner = await self.open_page(PASSWORD)
        pages = (owner, await self.open_local_page())
        guest = await self.guest_page(owner)
        for page in pages:
            await page.users((OWNER, True), (GUEST, True))
        await guest.socket.close()
        for page in pages:
            await page.users((OWNER, True), (GUEST, False))
        # Taken off the list while no page of theirs is open, so no connection ends with it.
        # Their session does, as when the owner's command takes them off.
        save_config({"allowed_users": []})
        for page in pages:
            await page.users((OWNER, True))
        self.assertEqual(json.loads((self.home / "users.json").read_text())["sessions"], {})
        # Listed again, the user is back on the roster: when they last signed in is still known.
        save_config({"allowed_users": [GUEST]})
        for page in pages:
            await page.users((OWNER, True), (GUEST, False))
        # The token of before stays ended: the user signs in anew.
        self.assertEqual((await self.refused(guest.credential))["type"], "auth_required")

        # The events of two changes go out in the order of the changes: a roster is read where
        # it is sent.  The owner adds a user while somebody else is sending (the test holds that
        # place), and the list is emptied by hand before the add's turn comes.  What the add
        # tells the pages then, up to its own reply, is the list of now and not the one it left.
        late = "late@example.org"
        with self.server._users_sent_lock:
            await owner.send("addAllowedUser", email=late)
            while late not in load_config().get("allowed_users", []):
                await asyncio.sleep(0.02)
            await asyncio.sleep(0.3)
            save_config({"allowed_users": []})
        told: dict[str, Any] = {}
        while told.get("email") != late:
            told = await owner.event("users")
            self.assertEqual([row["email"] for row in told["users"]], [OWNER])

    async def test_a_user_taken_off_the_list_is_still_known_as_a_guest(self) -> None:
        """``guests_ever``: the allowed users and everybody taken off since, however that was."""
        other, third = "other@example.net", "third@example.net"
        stored = self.home / "users.json"
        self.assertEqual(self.server._users.guests_ever(), [])
        owner = await self.open_page(PASSWORD)
        # The address the owner is signed in with is no guest's, listed or taken off.
        await owner.send("setAllowedUsers", emails=[OWNER, GUEST, other])
        await owner.event("tunnelStatus", allowedUsers=[GUEST, other, OWNER])
        self.assertEqual(self.server._users.guests_ever(), [GUEST, other])
        # Taken off by the owner's command,
        await owner.send("setAllowedUsers", emails=[other])
        await owner.event("tunnelStatus", allowedUsers=[other])
        kept = json.loads(stored.read_text())
        self.assertEqual((kept["allowedUsers"], kept["formerUsers"]), ([other], [GUEST, OWNER]))
        # in the settings file by something else while the daemon runs,
        save_config({"allowed_users": [third]})
        await owner.users((OWNER, True), (third, False))
        self.assertEqual(self.server._users.guests_ever(), [GUEST, other, third])
        # or while no daemon runs, which the next one notices: a guest stays one.
        await self.server.stop_async()
        save_config({"allowed_users": [GUEST]})
        await self.start_daemon()
        self.assertEqual(self.server._users.guests_ever(), [GUEST, other, third])
        kept = json.loads(stored.read_text())
        self.assertEqual(
            (kept["allowedUsers"], kept["formerUsers"]), ([GUEST], [GUEST, other, OWNER, third]),
        )
        self.assertTrue(IS_WINDOWS or stat.S_IMODE(stored.stat().st_mode) == 0o600)

        # A settings file that cannot be read names nobody and takes nobody off.  It does not
        # tell who the owner is either, so the owner's address is one that was listed.
        await self.server.stop_async()
        user_config.CONFIG_PATH.write_text("{")
        self.assertEqual(users.Users().guests_ever(), [GUEST, other, OWNER, third])
        self.assertEqual(json.loads(stored.read_text()), kept)
        # What is no address in users.json is left out.
        stored.write_text(json.dumps({"allowedUsers": "all", "formerUsers": [" A@B.org ", 7, "x"]}))
        self.assertEqual(users.Users().guests_ever(), ["a@b.org"])

    async def test_every_frame_of_a_guest_carries_a_token_of_that_guest(self) -> None:
        """Another token of the user is as good; the password and another user's are not."""
        other = "other@example.net"
        owner = await self.open_page(PASSWORD)
        await owner.send("setAllowedUsers", emails=[GUEST, other])
        await owner.event("tunnelStatus")
        first = (await self.sign_in_as(GUEST))["password"]
        second = (await self.sign_in_as(GUEST))["password"]
        theirs = (await self.sign_in_as(other))["password"]
        self.assertNotEqual(first, second)

        page = await self.open_page(first, "203.0.113.50")
        page.credential = second
        await page.send("getUsers")
        self.assertEqual((await page.event("users"))["me"], GUEST)
        for credential in (PASSWORD, theirs, ""):
            page = await self.open_page(first, "203.0.113.50")
            page.credential = credential
            await page.send("getUsers")
            self.assertEqual(await page.shut_out(), WRONG, credential)

    async def test_a_user_holds_twenty_sessions_at_most(self) -> None:
        """One sign-in more ends the oldest session: its page is shut out, its token is wrong."""
        owner = await self.open_page(PASSWORD)
        oldest = await self.guest_page(owner)
        tokens = [(await self.sign_in_as(GUEST))["password"] for _ in range(users.MAX_SESSIONS)]
        self.assertEqual(await oldest.shut_out(), WRONG)
        self.assertEqual((await self.refused(oldest.credential))["type"], "auth_required")
        sessions = json.loads((self.home / "users.json").read_text())["sessions"]
        self.assertEqual(list(sessions), [users.token_digest(token) for token in tokens])
        await self.open_page(tokens[0], "203.0.113.50")

    async def test_a_restarted_daemon_knows_its_users(self) -> None:
        """Sessions and the list survive a restart; a damaged file holds what is whole in it."""
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        token = guest.credential
        signed_in = (await guest.users((OWNER, True), (GUEST, True)))["users"][1]["lastLogin"]
        await self.server.stop_async()
        await self.start_daemon()
        guest = await self.open_page(token, "203.0.113.50")
        listed = await guest.users((OWNER, False), (GUEST, True))
        self.assertEqual((listed["me"], listed["users"][1]["lastLogin"]), (GUEST, signed_in))

        stored = self.home / "users.json"
        digest = users.token_digest(token)
        whole = {"lastLogin": {GUEST: 12, OWNER: "?"}, "sessions": {digest: GUEST, "x": 7, "y": ""}}
        for damaged in ("not JSON", "[]", json.dumps({"lastLogin": [], "sessions": "none"})):
            await self.server.stop_async()
            stored.write_text(damaged)
            await self.start_daemon()
            self.assertEqual((await self.refused(token, "203.0.113.51"))["type"], "auth_required")
            owner = await self.open_page(PASSWORD)
            # The user is still allowed, and so listed; when they signed in is not known.
            rows = (await owner.event("users"))["users"]
            self.assertEqual(
                [(row["email"], row["lastLogin"]) for row in rows], [(OWNER, 0), (GUEST, 0)],
                damaged,
            )
        await self.server.stop_async()
        stored.write_text(json.dumps(whole))
        await self.start_daemon()
        guest = await self.open_page(token, "203.0.113.50")
        listed = await guest.users((OWNER, False), (GUEST, True))
        self.assertEqual([row["lastLogin"] for row in listed["users"]], [0, 12])
        # The next sign-in replaces the file with what the daemon holds.
        again = (await self.sign_in_as(GUEST))["password"]
        kept = json.loads(stored.read_text())
        self.assertEqual(kept["sessions"], {digest: GUEST, users.token_digest(again): GUEST})
        self.assertEqual(list(kept["lastLogin"]), [GUEST])

        # A file that cannot be written costs a session the next restart, nothing else.
        stored.unlink()
        stored.mkdir()
        with self.assertLogs("kiss.server.users", logging.WARNING) as logged:
            unsaved = (await self.sign_in_as(GUEST))["password"]
        self.assertIn("Could not save the user sessions", logged.output[0])
        await self.open_page(unsaved, "203.0.113.52")
        await self.server.stop_async()
        await self.start_daemon()
        self.assertEqual((await self.refused(unsaved, "203.0.113.53"))["type"], "auth_required")

    async def test_an_account_that_is_not_allowed_is_refused_and_counted(self) -> None:
        """Neither the owner nor allowed: denied, a failed login; the owner gets the password."""
        owner = await self.open_page(PASSWORD)
        await owner.send("setAllowedUsers", emails=[GUEST])
        await owner.event("tunnelStatus")
        visitor = "203.0.113.77"
        denied = {
            "status": "denied",
            "error": "That account is not allowed to sign in to this machine.",
        }
        self.assertEqual(await self.sign_in_as("stranger@example.net", visitor=visitor), denied)
        tries = [(await self.refused(f"wrong-{n}", visitor))["type"] for n in range(4)]
        self.assertEqual(tries, ["auth_required"] * 3 + ["auth_locked"])
        self.assertEqual(json.loads((self.home / "users.json").read_text())["sessions"], {})

        # A tunnel server that says the account is the owner's, and an older one that
        # confirms no other account and so says nothing: the owner gets the password.
        for says in (True, None):
            answer = await self.sign_in_as("Owner@Example.com", owner=says)
            self.assertEqual(answer, {"status": "ok", "password": PASSWORD, "user": OWNER}, says)
        await signed_in(owner, 0, (OWNER, True), (GUEST, False))

        # The owner's address from an account that does not own the machine (the owner
        # signed in with the other provider) is an address like any other: refused until
        # it is on the list, then a session of that address, which the roster lists once.
        self.assertEqual(await self.sign_in_as(OWNER, owner=False, provider="okta"), denied)
        await owner.send("setAllowedUsers", emails=[GUEST, OWNER])
        await owner.event("tunnelStatus", allowedUsers=[GUEST, OWNER])
        answer = await self.sign_in_as(OWNER, owner=False, provider="okta")
        self.assertEqual((answer["status"], answer["user"]), ("ok", OWNER))
        self.assertNotEqual(answer["password"], PASSWORD)
        other = await self.open_page(answer["password"], "203.0.113.78")
        await other.send("getUsers")
        mine = await other.event("users")
        self.assertEqual((mine["me"], mine["isOwner"]), (OWNER, False))
        self.assertEqual(
            [(row["email"], row["owner"]) for row in mine["users"]],
            [(OWNER, True), (GUEST, False)],
        )

    @pytest.mark.skipif(is_root(), reason="root reads a file of mode 000")
    async def test_a_list_that_cannot_be_kept_changes_nothing(self) -> None:
        """What is no list of addresses, and a settings file that takes no write: the reason."""
        owner = await self.open_local_page()
        for emails, reason in (
            (GUEST, "The allowed users must be a list of e-mail addresses."),
            (["no address"], "Not an e-mail address: no address"),
            ([GUEST, 7], "Not an e-mail address: 7"),
            ([f"user{n}@example.org" for n in range(101)], "At most 100 users can be allowed."),
        ):
            await owner.send("setAllowedUsers", emails=emails)
            self.assertEqual(await owner.event("error"), {"type": "error", "text": reason})
        settings = user_config.CONFIG_PATH
        settings.chmod(0)
        self.addCleanup(settings.chmod, 0o600)
        await owner.send("setAllowedUsers", emails=[GUEST])
        self.assertIn("Could not save the allowed users: ", (await owner.event("error"))["text"])
        settings.chmod(0o600)
        self.assertNotIn("allowed_users", load_config())
        await owner.send("getUsers")
        self.assertEqual(
            [(row["email"], row["online"]) for row in (await owner.event("users"))["users"]],
            [(OWNER, True)],
        )

    async def test_the_owner_adds_one_user_by_address(self) -> None:
        """``addAllowedUser``: listed for every page at once, no session ends; a refusal says why.

        Nobody is added while the machine is signed out of the tunnel server.
        """
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        other, written = "other@example.net", " Other@Example.NET "
        # The answer names the address as it was written and lists the user, who never signed in.
        await owner.send("addAllowedUser", email=written)
        answer = await owner.event("users", email=written)
        self.assertEqual((answer["me"], answer["isOwner"], "error" in answer), (OWNER, True, False))
        self.assertEqual(
            [(row["email"], row["online"], row["lastLogin"] > 0) for row in answer["users"]],
            [(OWNER, True, False), (GUEST, True, True), (other, False, False)],
        )
        self.assertEqual(load_config()["allowed_users"], [GUEST, other])
        # Every page is told, the guest's too, whose session did not end.
        told = await guest.users((OWNER, True), (GUEST, True), (other, False))
        self.assertEqual((told["me"], told["isOwner"], "email" in told), (GUEST, False, False))
        # Allowed already, however it is written: nothing changes, and that is no failure.
        await owner.send("addAllowedUser", email=other.upper())
        self.assertNotIn("error", await owner.event("users", email=other.upper()))
        self.assertEqual(load_config()["allowed_users"], [GUEST, other])
        # The new user signs in as every allowed user does.
        self.assertEqual((await self.sign_in_as(other))["user"], other)

        # What is refused says why in the event that answers it, and changes nothing.
        for email, reason in (
            ("no address", "Not an e-mail address: no address"),
            (7, "Not an e-mail address: 7"),
            ("  ", "Enter an e-mail address."),
        ):
            await owner.send("addAllowedUser", email=email)
            answer = await owner.event("users", error=reason)
            self.assertEqual(answer["email"], email if isinstance(email, str) else "")
            self.assertEqual(len(answer["users"]), 3)
        await guest.send("addAllowedUser", email="friend@example.net")
        answer = await guest.event("users", email="friend@example.net")
        self.assertEqual(
            (answer["error"], answer["me"], answer["isOwner"]), (users.OWNER_ONLY, GUEST, False),
        )
        self.assertEqual(load_config()["allowed_users"], [GUEST, other])

        # A hundred users at most; and nobody is added while nobody owns the machine.
        save_config({"allowed_users": [f"user{n}@example.org" for n in range(100)]})
        await owner.send("addAllowedUser", email=other)
        full = await owner.event("users", email=other)
        self.assertEqual(full["error"], "At most 100 users can be allowed.")
        save_config({"allowed_users": [GUEST]})
        (self.home / "relay" / "credentials.json").unlink()
        here = await self.open_local_page()
        await here.send("addAllowedUser", email=other)
        signed_out = await here.event("users", email=other)
        self.assertEqual(
            (signed_out["error"], signed_out["me"], signed_out["isOwner"]),
            (users.NO_OWNER, "", True),
        )
        # Who was allowed is still listed; nobody of them can sign in until the owner has.
        self.assertEqual(
            [(row["email"], row["owner"]) for row in signed_out["users"]], [(GUEST, False)],
        )
        self.assertEqual(load_config()["allowed_users"], [GUEST])

    @pytest.mark.skipif(is_root(), reason="root reads a file of mode 000")
    async def test_a_user_who_cannot_be_kept_is_not_added(self) -> None:
        """A settings file that takes no write: the answer says so, and nobody is listed."""
        owner = await self.open_local_page()
        settings = user_config.CONFIG_PATH
        settings.chmod(0)
        self.addCleanup(settings.chmod, 0o600)
        await owner.send("addAllowedUser", email=GUEST)
        answer = await owner.event("users", email=GUEST)
        self.assertIn("Could not save the allowed users: ", answer["error"])
        settings.chmod(0o600)
        self.assertNotIn("allowed_users", load_config())
        await owner.send("getUsers")
        listed = await owner.event("users", me=OWNER)
        self.assertEqual([row["email"] for row in listed["users"]], [OWNER])

    async def test_an_event_for_a_user_reaches_each_of_their_pages(self) -> None:
        """``send_to_user``: every open page of the user, and of nobody else."""
        owner = await self.open_page(PASSWORD)
        second = await self.open_local_page()
        guest = await self.guest_page(owner)
        self.assertTrue(self.server._users.in_roster(GUEST))
        self.assertFalse(self.server._users.in_roster("stranger@example.net"))
        self.assertEqual(len(self.server._users.connections(OWNER)), 2)
        self.assertEqual(self.server._users.connections(""), [])

        self.server.send_to_user(OWNER, {"type": "notice", "text": "for the owner"})
        self.server.send_to_user(GUEST, {"type": "notice", "text": "for the guest"})
        self.server.send_to_user("stranger@example.net", {"type": "notice", "text": "nobody"})
        told = ((owner, "for the owner"), (second, "for the owner"), (guest, "for the guest"))
        for page, text in told:
            self.assertEqual((await page.event("notice"))["text"], text)

    async def test_a_registered_machine_answers_the_owner_alone(self) -> None:
        """The registered machines are the owner's: what a guest sends to one is refused here."""
        remote = await asyncio.to_thread(
            start_remote_daemon, self.tmp_path / "remote-home", password="pw-remote",
        )
        self.addCleanup(remote.stop)
        owner = await self.open_page(PASSWORD)
        guest = await self.guest_page(owner)
        await owner.send(
            "machineAction", action="add", name="box", address=remote.url,
            machinePassword="pw-remote",
        )
        self.assertEqual((await owner.event("machines"))["error"], "")
        # The machine answers this daemon, which it takes for its owner.
        await owner.send("getConfig", machine="box")
        config = await owner.event("configData", forwarded=True)
        self.assertEqual(config["config"]["remote_password"], "pw-remote")
        await owner.send("getTunnelStatus", machine="box")
        self.assertIs((await owner.event("tunnelStatus", forwarded=True))["isOwner"], True)
        # So a guest of this daemon would be its owner there too: whatever a guest sends
        # to the machine, to read or to change, is refused here, before it is forwarded.
        asked: tuple[tuple[str, dict[str, Any]], ...] = (
            ("getConfig", {}), ("getTunnelStatus", {}), ("getBrandLogos", {}),
            ("setTunnelMode", {"mode": "tailscale"}),
        )
        for kind, fields in asked:
            await guest.send(kind, machine="box", **fields)
            self.assertEqual(await guest.event("error"), OWNER_ONLY, kind)
        # A sidebar subpanel's command is refused in that panel's own reply, which is
        # empty and carries the reason: the panel shows it where it shows its list.  The
        # Users panel's names the sender as this daemon stamped their command, as ever.
        await guest.send("getUsers", machine="box")
        self.assertEqual(
            await guest.event("users", error=users.OWNER_ONLY),
            {
                "type": "users", "me": GUEST, "isOwner": False, "chat": False, "users": [],
                "error": users.OWNER_ONLY,
            },
        )

        # The machine's users are its own, asked through this daemon: nobody is signed in
        # to the tunnel server there.  It says who the page's user is to it, as it takes
        # that user's commands: by the address this daemon forwards them with, its owner.
        nobody = {
            "type": "users", "me": "", "chat": False, "users": [], "machine": "box",
            "forwarded": True,
        }
        await owner.send("getUsers", machine="box")
        self.assertEqual(
            await owner.event("users", forwarded=True), {**nobody, "me": OWNER, "isOwner": True},
        )
        # The owner adds a user there, and the machine says why not, to the same user as it
        # named before; a guest's command is refused here, by this daemon's own event.
        friend = "friend@example.net"
        await owner.send("addAllowedUser", machine="box", email=friend)
        self.assertEqual(
            await owner.event("users", forwarded=True),
            {**nobody, "me": OWNER, "isOwner": True, "email": friend, "error": users.NO_OWNER},
        )
        await guest.send("addAllowedUser", machine="box", email=friend)
        refused = await guest.event("users", email=friend)
        self.assertEqual(
            (refused["error"], refused["me"], "forwarded" in refused),
            (users.OWNER_ONLY, GUEST, False),
        )
        # A machine that is gone has no users to show, and says so.
        await asyncio.to_thread(remote.stop)
        await owner.send("addAllowedUser", machine="box", email=friend)
        gone = await owner.event("users", forwarded=True)
        self.assertEqual(
            (gone["users"], gone["isOwner"], gone["email"], gone["machine"]),
            ([], False, friend, "box"),
        )
        self.assertTrue(gone["error"])
        self.assertEqual(load_config()["allowed_users"], [GUEST])

        # A machine whose daemon is from before machines told their users refuses either
        # command: it has nobody to show, in an event with every field and the reason.
        old, machine, _ = _stand_in(self.tmp_path, AUTH_OK, daemon_without_users)
        self.addCleanup(old.shutdown)
        self.addCleanup(machines.close_links)  # first, so that the stand-in is hung up on in order
        await owner.send(
            "machineAction", action="add", name="old", address=machine.url,
            machinePassword=machine.password,
        )
        self.assertEqual((await owner.event("machines", action="add", name="old"))["error"], "")
        empty = {**nobody, "machine": "old", "isOwner": False}
        await owner.send("getUsers", machine="old")
        self.assertEqual(
            await owner.event("users", forwarded=True),
            {**empty, "error": "Unknown command: getUsers"},
        )
        await owner.send("addAllowedUser", machine="old", email=friend)
        self.assertEqual(
            await owner.event("users", forwarded=True),
            {**empty, "email": friend, "error": "Unknown command: addAllowedUser"},
        )

    @pytest.mark.skipif(web_server.simpleapp is None, reason="this installation has no Baby TV")
    async def test_the_baby_tv_page_calls_for_the_owner_alone(self) -> None:
        """The app works as the owner: a guest's call is refused before the app hears of it."""
        owner = await self.open_page(PASSWORD)
        token = (await self.guest_page(owner)).credential
        refused = {"error": users.OWNER_ONLY}
        dance = {"method": "dance", "params": {}}
        for admitted, credential, answer in (
            (PASSWORD, PASSWORD, {"error": "unknown call: dance"}),  # the app's own answer
            (token, token, refused),
            (token, PASSWORD, WRONG),
        ):
            tv = await self.open_page(admitted, "203.0.113.80", BABY_TV)
            await tv.socket.send(json.dumps({**dance, "password": credential}))
            self.assertEqual(await tv.shut_out(), answer)

        # A guest's recording is not transcribed with the owner's key: the model never hears it.
        model = _HeldModel()
        self.addCleanup(model.stop)
        self.addCleanup(model.released.set)
        environment = self.enterContext(pytest.MonkeyPatch.context())
        environment.setenv("OPENAI_API_KEY", "k")
        environment.setenv("OPENAI_BASE_URL", model.url)
        noise = base64.b64encode(struct.pack("<2h", 12000, -12000) * 8000).decode()
        voice = {"method": "voice", "params": {"audio": noise}}
        tv = await self.open_page(token, "203.0.113.80", BABY_TV)
        await tv.socket.send(json.dumps({**voice, "password": token}))
        self.assertEqual(await tv.shut_out(), refused)
        self.assertFalse(model.holding.is_set())
        # The owner's is.
        tv = await self.open_page(PASSWORD, "203.0.113.80", BABY_TV)
        await tv.socket.send(json.dumps({**voice, "password": PASSWORD}))
        heard = await asyncio.to_thread(model.holding.wait, 60)
        self.assertTrue(heard, "the owner's recording never reached the model")
        model.released.set()
        self.assertEqual(await tv.shut_out(), {"result": {"text": ""}})

        # A guest the owner took off the list is no guest any more: wrong, not refused.
        tv = await self.open_page(token, "203.0.113.80", BABY_TV)
        await owner.send("setAllowedUsers", emails=[])
        await owner.users((OWNER, True))
        await tv.socket.send(json.dumps({**dance, "password": token}))
        self.assertEqual(await tv.shut_out(), WRONG)

    async def test_the_page_loads_the_view_of_a_chat_between_users(self) -> None:
        """The page names the four files of that view; a file that is absent loads nothing."""
        status, page = await asyncio.to_thread(self.get, "/", "203.0.113.9", "Accept", "text/html")
        self.assertEqual(status, 200)
        for name in ("userChat.css", "userChatEmoji.js", "userChatFormat.js", "userChat.js"):
            self.assertIn(f"/{name}?v=", page.decode(), name)
        # The view is built apart from the page: while a file of it is absent, its tag
        # loads an empty document instead of failing the page.
        self.assertEqual(web_server._optional_media_url("userChatAbsent.css"), "data:text/css,")
        self.assertEqual(
            web_server._optional_media_url("userChatAbsent.js"), "data:text/javascript,",
        )
