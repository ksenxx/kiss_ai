# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the doors of the daemon that a guest of the machine comes through.

A guest is somebody the owner lets sign in with an account of their own.
The daemon is the one of ``users_harness``: in this process, with a
remote password; its pages are sockets and the guest signs in through
the stand-in tunnel server.  The stores, the sandbox and git are the
real ones, so the module is skipped on a machine without a sandbox.

- The page's file commands (``openFile``, ``saveFile``, ``listDir``,
  ``checkPaths``, ``fsAction``) and its git commands work for a guest in
  the guest's own work folder and in a folder the owner lends
  (``guest_dirs``).  Outside them they are refused or say that nothing
  is there, also through a link the guest put in their folder.  The
  owner's are as before.
- A connection of a guest holds the guest's store open.  The store is
  sealed once the last one is gone and when the daemon stops, and a
  store a dead daemon left open is sealed before the next one serves.
- What a page is sent at ``ready`` is its user's: a guest gets nothing
  of the owner's (the custom models with their keys, the Browser tabs,
  the owner's notifications).
- The notification of the stores that could not be sealed goes to the
  owner's pages alone.  So does, at every ``ready`` until the owner
  dismisses it, the one of what the guests' sandbox cannot prevent.
- A guest's voice clip is not kept among the machine's recordings.

Baby TV and ``/api/jobs``, the two doors that take no command, are in
``test_users.py``.

Not reached by a test, because nothing real makes them happen in one:
the refusal of a guest's command that is handled outside a guest
context (``_cmd_work_dir``; dispatch always enters it), a file that
stops being a regular one between the check and the write
(``_write_guest_file``), a sandbox that refuses at the file action
itself (``fsAction``; the path checks answer first), a machine that
cannot seal stores (``_GuestStoreHold.take``; this module is skipped
there), a look of the watchdog at the stores that fails, the web port
picked again because its loopback alias was taken, a second daemon in
the process whose roster a stopping one leaves alone
(``_stop_guest_services``), and a ``gitStatus`` that names the worktree
of a task (it takes a finished task).
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kiss.core import guard_proxy, guest, sandbox, user_context
from kiss.core.config import machine_home
from kiss.server import access, sandbox_limits, user_store, users, web_server
from kiss.server.fs_actions import _PINS
from kiss.server.speech import voice_debug_dir
from kiss.tests.server.test_visitor_login import PASSWORD
from kiss.tests.server.users_harness import EVENT_SECONDS, GUEST, Page, UsersCase

pytestmark = pytest.mark.skipif(
    sandbox.available() != "", reason=f"no sandbox on this machine: {sandbox.available()}"
)

OUTSIDE = "is outside the folders a guest of this machine may read"
"""How the refusal of a path that is not a guest's to read goes on, after the path."""
NOT_IN_WORKSPACE = "Not inside the workspace: "
"""How the refusal of a file action outside the Explorer's folder begins."""
NOT_FROM_EXPLORER = "a guest's files cannot be changed from the Explorer on this system"
"""The refusal of a guest's change where no folder is pinned (macOS: ``fs_actions._PINS``)."""
GIT_IDENTITY = {
    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com",
}
"""Who commits in the repositories of these tests."""
SILENCE = base64.b64encode(b"\x01\x00" * 16000).decode("ascii")
"""A second of sound that holds no speech: the daemon asks no model about it."""


@pytest.fixture(scope="module", autouse=True)
def _stop_the_guard_proxy() -> Iterator[None]:
    """End the proxy helper that the programs of this module's guests ran behind."""
    yield
    guard_proxy._stop()


async def answer(page: Page, kind: str, reply: str, /, **fields: Any) -> dict[str, Any]:
    """Send the command *kind* with *fields* and return the event of type *reply* that follows."""
    await page.send(kind, **fields)
    return await page.event(reply)


async def until(page: Page, kind: str) -> list[dict[str, Any]]:
    """Return every event *page* is sent up to the next one of type *kind*, that one included."""
    events: list[dict[str, Any]] = []
    async with asyncio.timeout(EVENT_SECONDS):
        while not events or events[-1]["type"] != kind:
            events.append(json.loads(await page.socket.recv()))
    return events


async def at_ready(page: Page) -> list[dict[str, Any]]:
    """Return what *page* is sent for its ``ready``.

    The last events of a ``ready`` (the tips, the notifications) are
    queued behind ``focusInput``, so the page asks who is here next and
    reads up to that answer.
    """
    await page.send("ready")
    events = await until(page, "focusInput")
    await page.send("getUsers")
    return events + await until(page, "users")


def machines_browser_tabs(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the lists of the Browser tabs of this machine among *events*.

    Not the list of the pages that tabs show on other machines
    (``remote``), which ``ServerApi`` sends after every ``ready``.
    """
    return [e for e in events if e["type"] == "browserTabs" and not e.get("remote")]


def sandbox_notices(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the notices of the sandbox's limits among *events*, without the time of each."""
    return [
        {name: value for name, value in event.items() if name != "ts"}
        for event in events
        if event.get("id") == sandbox_limits.NOTICE_ID
    ]


def commit(repo: Path, subject: str) -> str:
    """Make *repo* a repository with one commit named *subject* and return the commit's id."""
    repo.mkdir()
    env = {**os.environ, **GIT_IDENTITY}
    for args in (["init", "-q", "-b", "main"], ["commit", "-q", "--allow-empty", "-m", subject]):
        subprocess.run(["git", *args], cwd=repo, env=env, check=True)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True,
    )
    return head.stdout.strip()


def seal_what_nobody_holds() -> None:
    """Seal the stores nobody holds, as the daemon does when one was idle for a minute."""
    user_store.default().seal_idle(time.monotonic() + user_store.IDLE_SECONDS + 1)


class GuestDoorsCase(UsersCase):
    """A daemon whose owner lends the guests one folder, ``lent``, beside a file of the owner's.

    Attributes:
        lent: The folder of the owner setting ``guest_dirs``, with ``notes.txt`` in it.
        secret: A file of the owner's in the daemon's work folder.
    """

    def settings(self) -> dict[str, Any]:
        """Return the owner's settings: the folder lent to the guests."""
        self.lent = self.tmp_path / "lent"
        self.lent.mkdir()
        (self.lent / "notes.txt").write_text("LENT-NOTES")
        self.secret = self.tmp_path / "owner.txt"
        self.secret.write_text("OWNER-SECRET")
        return {"guest_dirs": [str(self.lent)]}

    async def pages(self) -> tuple[Page, Page, Path]:
        """Return a page of the owner, one of the guest, and the guest's work folder."""
        owner = await self.open_page(PASSWORD)
        visitor = await self.guest_page(owner)
        work = Path((await answer(visitor, "listDir", "dirListing"))["root"])
        home = os.path.realpath(user_store.default().context(GUEST).home)
        self.assertEqual(str(work), os.path.join(home, "work"))
        return owner, visitor, work

    async def make(self, visitor: Page, work: Path, action: str, name: str) -> None:
        """Have the guest make the file or folder *name* in *work* from the Explorer.

        Where the Explorer pins no folder it changes nothing of a guest's and says
        so; the entry is then made as a program of the guest's would make it.
        """
        made = await answer(visitor, "fsAction", "fsResult", action=action, path=str(work),
                            name=name)
        if _PINS:
            self.assertEqual((made.get("ok"), made["path"]), (True, str(work / name)))
            return
        self.assertEqual(made.get("error"), f"{action} failed: {NOT_FROM_EXPLORER}")
        self.assertFalse(os.path.lexists(work / name))
        if action == "newFile":
            (work / name).touch()
        else:
            (work / name).mkdir()


class TestGuestDoors(GuestDoorsCase):
    """What a guest's page reaches of the machine's files, repositories, stores and events."""

    async def test_a_guests_file_commands_stay_in_the_guests_folders(self) -> None:
        """A guest makes, saves, opens, lists and searches files where they work, nowhere else."""
        owner, visitor, work = await self.pages()
        mine = str(work / "a.txt")
        await self.make(visitor, work, "newFile", "a.txt")
        saved = await answer(visitor, "saveFile", "fileSaved", path="a.txt", content="mine")
        self.assertEqual((saved["ok"], saved["path"]), (True, mine))
        opened = await answer(visitor, "openFile", "fileContent", path="a.txt")
        self.assertEqual(
            (opened["path"], opened["content"], opened["version"]),
            (mine, "mine", saved["version"]),
        )
        self.assertEqual((work / "a.txt").read_text(), "mine")
        # A save names the text it replaces: another one is a conflict, the guest's as anyone's.
        stale = await answer(visitor, "saveFile", "fileSaved", path="a.txt", content="other",
                             version="0" * 64)
        self.assertEqual((stale["ok"], stale.get("conflict")), (False, True))
        found = await answer(visitor, "fsAction", "fsResult", action="findInFolder",
                             path=str(work), query="mine")
        self.assertEqual(found["text"], "a.txt:1:mine\n")
        listed = await answer(visitor, "listDir", "dirListing")
        self.assertEqual([entry["name"] for entry in listed["entries"]], ["a.txt"])
        # ``~`` is the guest's home, and a prompt that is only the path of a file opens
        # that file.  A report is a file that a task of the tab wrote: this tab ran none.
        opened = await answer(visitor, "openFile", "fileContent", path="~/work/a.txt")
        self.assertEqual(opened["content"], "mine")
        report = await answer(visitor, "openFile", "fileContent", path="a.txt", report=True,
                              since=0)
        self.assertEqual(report["error"], "File not found: a.txt")
        await visitor.send("submit", prompt="a.txt", tabId="tab-g")
        self.assertEqual(await visitor.event("promptOpened"),
                         {"type": "promptOpened", "tabId": "tab-g"})
        self.assertEqual((await visitor.event("fileContent"))["content"], "mine")

        # The folder the owner lends is a work folder too.
        notes = str(self.lent / "notes.txt")
        lent = {"workDir": str(self.lent)}
        listed = await answer(visitor, "listDir", "dirListing", path=str(self.lent), **lent)
        self.assertEqual([entry["path"] for entry in listed["entries"]], [notes])
        opened = await answer(visitor, "openFile", "fileContent", path=notes, **lent)
        self.assertEqual(opened["content"], "LENT-NOTES")
        saved = await answer(visitor, "saveFile", "fileSaved", path=notes, content="read", **lent)
        self.assertTrue(saved["ok"], saved)
        exist = await answer(visitor, "checkPaths", "pathsExist", paths=[notes], **lent)
        self.assertEqual(exist["results"], {notes: True})
        self.assertEqual((self.lent / "notes.txt").read_text(), "read")

        # Nothing of the owner's is opened, changed, listed, found or said to exist: not
        # by its path, and not through a link that the guest's program left in their folder.
        os.symlink(self.secret, work / "link.txt")
        os.symlink(self.tmp_path, work / "linkdir")
        secret = str(self.secret)
        for path in (secret, "link.txt", "linkdir/owner.txt"):
            opened = await answer(visitor, "openFile", "fileContent", path=path)
            self.assertIn(OUTSIDE, opened["error"], path)
            self.assertNotIn("content", opened)
            report = await answer(visitor, "openFile", "fileContent", path=path, report=True,
                                  since=0)
            self.assertIn(OUTSIDE, report["error"], path)
            saved = await answer(visitor, "saveFile", "fileSaved", path=path, content="GUEST")
            self.assertEqual((saved["ok"], OUTSIDE in saved["error"]), (False, True), path)
        # A prompt that is only the path of a file of the owner's opens nothing: it is a
        # prompt like any other, and this one asks for a model that is the owner's alone.
        await visitor.send("submit", prompt=secret, tabId="tab-g", model="cc/opus")
        events = await until(visitor, "result")
        self.assertFalse([e for e in events if e["type"] in ("promptOpened", "fileContent")])
        self.assertIn('"cc/opus" is not available to a guest', events[-1]["text"])
        await visitor.event("status", running=False, tabId="tab-g")
        for path in (str(self.tmp_path), str(work / "linkdir")):
            listed = await answer(visitor, "listDir", "dirListing", path=path)
            self.assertIn(OUTSIDE, listed["error"], path)
            self.assertNotIn("entries", listed)
        # A link is a file in the guest's Explorer, whatever it points to and however the
        # folder is sorted: followed, it would tell what is where on the machine.  A
        # folder that the guest made is a folder.
        await self.make(visitor, work, "newFolder", "sub")
        names = ["a.txt", "link.txt", "linkdir"]
        for order in ("name-desc", "modified-desc", "created-asc"):
            listed = await answer(visitor, "listDir", "dirListing", sort=order)
            self.assertEqual(sorted((e["name"], e["isDir"]) for e in listed["entries"]),
                             [*((name, False) for name in names), ("sub", True)], order)
        # The time a link is sorted by is its own, not the older one of the owner's file.
        os.utime(self.secret, (1, 1))
        os.utime(work / "a.txt", (2, 2))
        listed = await answer(visitor, "listDir", "dirListing", sort="modified-asc")
        self.assertEqual([e["name"] for e in listed["entries"]][:2], ["sub", "a.txt"])
        folder = await answer(visitor, "openFile", "fileContent", path="~/work")
        self.assertEqual(
            (folder["isDirectory"], folder["content"].split()),
            (True, [f"{work}:", f"{work / 'sub'}/", *(str(work / name) for name in names)]),
        )
        # What a guest may read and not write (an installed program) is not saved over.
        saved = await answer(visitor, "saveFile", "fileSaved", path="/usr/bin/env", content="x")
        self.assertEqual((saved["ok"], "a guest of this machine may write" in saved["error"]),
                         (False, True), saved)
        asked = [secret, "link.txt", "linkdir/owner.txt", notes, "a.txt"]
        exist = await answer(visitor, "checkPaths", "pathsExist", paths=asked)
        self.assertEqual(exist["results"], {**dict.fromkeys(asked, False), "a.txt": True})
        refused: tuple[tuple[str, dict[str, str]], ...] = (
            ("newFile", {"path": str(self.tmp_path), "name": "planted.txt"}),
            ("findInFolder", {"path": str(self.tmp_path), "query": "OWNER"}),
            ("findInFolder", {"path": str(work / "linkdir"), "query": "OWNER"}),
            ("delete", {"path": secret}),
            ("delete", {"path": str(work / "linkdir" / "owner.txt")}),
            ("copy", {"path": secret, "dest": str(work)}),
            ("move", {"path": mine, "dest": str(self.tmp_path)}),
            ("compare", {"path": mine, "dest": str(work / "link.txt")}),
        )
        for action, fields in refused:
            result = await answer(visitor, "fsAction", "fsResult", action=action, **fields)
            self.assertIn(NOT_IN_WORKSPACE, result["error"], (action, fields))
            self.assertNotIn("OWNER-SECRET", json.dumps(result))
        self.assertEqual(self.secret.read_text(), "OWNER-SECRET")
        self.assertFalse((self.tmp_path / "planted.txt").exists())
        self.assertFalse((self.tmp_path / "a.txt").exists())
        self.assertEqual(sorted(os.listdir(work)), ["a.txt", "link.txt", "linkdir", "sub"])

        # The owner's commands are as they were: the file, the folder, the search.
        opened = await answer(owner, "openFile", "fileContent", path=secret)
        self.assertEqual(opened["content"], "OWNER-SECRET")
        saved = await answer(owner, "saveFile", "fileSaved", path=secret, content="OWNER-2")
        self.assertTrue(saved["ok"], saved)
        listed = await answer(owner, "listDir", "dirListing", path=str(self.lent))
        self.assertEqual([entry["name"] for entry in listed["entries"]], ["notes.txt"])
        found = await answer(owner, "fsAction", "fsResult", action="findInFolder",
                             path=str(self.lent), query="read")
        self.assertEqual(found["text"], "notes.txt:1:read\n")
        exist = await answer(owner, "checkPaths", "pathsExist", paths=[secret, mine])
        self.assertEqual(exist["results"], {secret: True, mine: True})

    async def test_a_guests_git_commands_run_in_the_guests_repositories(self) -> None:
        """A guest sees and changes a repository in their folder; the owner's is not looked at."""
        owner, visitor, work = await self.pages()
        repo = work / "repo"
        sha = commit(repo, "guest commit")
        theirs = commit(self.tmp_path / "theirs", "OWNER-COMMIT")
        here = {"workDir": str(repo)}
        status = await answer(visitor, "gitStatus", "gitStatus", **here)
        self.assertEqual((status["repo"], status["branch"], status["changes"]),
                         (str(repo), "main", []))
        log = await answer(visitor, "gitLog", "gitLog", **here)
        self.assertEqual([(c["sha"], c["subject"]) for c in log["commits"]],
                         [(sha, "guest commit")])
        shown = await answer(visitor, "gitShow", "gitShow", sha=sha, **here)
        self.assertEqual((shown["subject"], shown["text"].splitlines()[0]),
                         ("guest commit", f"commit {sha}"))
        tagged = await answer(visitor, "gitAction", "gitActionResult", action="createTag",
                              sha=sha, name="v1", **here)
        self.assertEqual((tagged.get("ok"), tagged["repo"]), (True, str(repo)))
        tags = subprocess.run(["git", "tag"], cwd=repo, check=True, capture_output=True, text=True)
        self.assertEqual(tags.stdout.split(), ["v1"])

        # The working tree is read inside the repository: a file as it is, a link as the
        # text git keeps for it, never what it points to.  A worktree of the repository
        # that lies outside the guest's folders is not listed.
        (repo / "f.txt").write_text("two")
        os.symlink(self.secret, repo / "leak.txt")
        for path, text in (("f.txt", "two"), ("leak.txt", str(self.secret))):
            shown = await answer(visitor, "gitShow", "gitShow", sha="", path=path, mode="diff",
                                 **here)
            self.assertEqual((shown["originalMissing"], shown["modified"]), (True, text))
        subprocess.run(["git", "worktree", "add", "-q", "-b", "side", str(self.tmp_path / "side")],
                       cwd=repo, check=True)
        status = await answer(visitor, "gitStatus", "gitStatus", **here)
        self.assertEqual([tree["path"] for tree in status["worktrees"]], [str(repo)])
        # A repository whose settings send git to the owner's folder (``core.worktree``)
        # shows nothing of that folder.
        astray = work / "astray"
        commit(astray, "astray")
        subprocess.run(["git", "config", "core.worktree", str(self.tmp_path)], cwd=astray,
                       check=True)
        for kind, fields in (
            ("gitStatus", {}),
            ("gitShow", {"sha": "", "path": "owner.txt", "mode": "diff"}),
        ):
            result = await answer(visitor, kind, kind, workDir=str(astray), **fields)
            self.assertTrue(result["error"], result)
            self.assertNotIn("owner.txt", json.dumps({**result, "path": ""}))
            self.assertNotIn("OWNER-SECRET", json.dumps(result))

        # A folder that is not the guest's to work in is not the folder the command runs
        # in: the guest's own work folder is, and it is no repository.
        there = {"workDir": str(self.tmp_path / "theirs")}
        no_repository = f"Not a git repository: {work}"
        for kind, reply, fields in (
            ("gitStatus", "gitStatus", {}),
            ("gitLog", "gitLog", {}),
            ("gitShow", "gitShow", {"sha": theirs}),
            ("gitAction", "gitActionResult", {"action": "createTag", "sha": theirs, "name": "x"}),
        ):
            result = await answer(visitor, kind, reply, **there, **fields)
            self.assertEqual((result["workDir"], result["error"]), (str(work), no_repository))
            self.assertNotIn("OWNER-COMMIT", json.dumps(result))
        tags = subprocess.run(["git", "tag"], cwd=self.tmp_path / "theirs", check=True,
                              capture_output=True, text=True)
        self.assertEqual(tags.stdout, "")

        # The owner's are as they were.
        log = await answer(owner, "gitLog", "gitLog", **there)
        self.assertEqual([c["subject"] for c in log["commits"]], ["OWNER-COMMIT"])

    async def test_a_guests_store_is_open_while_a_page_of_theirs_is_connected(self) -> None:
        """A connection holds the store; it is sealed after the last, and when the daemon stops."""
        _, first, work = await self.pages()
        # The daemon told the modules that guard a guest who the guests are and which
        # port is its own.
        self.assertIs(access._roster, self.server._users)
        self.assertIn(self.server.port, guest._blocked_ports)
        store = user_store.default().context(GUEST).store
        sealed = store.parent / "store.kpq"
        second = await self.open_page(first.credential, "203.0.113.51")
        await answer(second, "listDir", "dirListing")
        await first.socket.close()
        async with asyncio.timeout(EVENT_SECONDS):
            while len(self.server._users.connections(GUEST)) > 1:
                await asyncio.sleep(0.05)
        for _ in range(10):  # the first page gives its hold back in these moments
            await asyncio.to_thread(seal_what_nobody_holds)
            self.assertTrue(store.is_dir() and not sealed.exists())
            await asyncio.sleep(0.05)

        await second.socket.close()
        async with asyncio.timeout(EVENT_SECONDS):
            while store.exists():
                await asyncio.to_thread(seal_what_nobody_holds)
                await asyncio.sleep(0.05)
        self.assertTrue(sealed.is_file())

        # A store that cannot be opened (the key beside it is another user's): the guest
        # gets in all the same, to see what is shared with them.  Nothing that needs the
        # store is sent at ``ready``, and a command of theirs that needs it says why.
        key = store.parent / "store.pub"
        own = key.read_bytes()
        stranger = user_store.UserStores().acquire("stranger@example.net").parent
        key.write_bytes((stranger / "store.pub").read_bytes())
        shut = await self.open_page(first.credential, "203.0.113.52")
        got = await at_ready(shut)
        kinds = [event["type"] for event in got]
        self.assertTrue({"models", "configData", "error"}.isdisjoint(kinds), kinds)
        self.assertLessEqual({"inputHistory", "tipsData", "tabs_state"}, set(kinds))
        why = f"store.pub of {store.parent.name} is not the public key of its seed"
        self.assertEqual((await answer(shut, "listDir", "error"))["text"], why)
        await shut.socket.close()
        key.write_bytes(own)

        # A page that connects later opens it again; the daemon seals it as it stops, and
        # the next daemon seals a store that a daemon which died left open.
        third = await self.open_page(first.credential, "203.0.113.52")
        await answer(third, "listDir", "dirListing")
        self.assertTrue(store.is_dir())
        await self.server.stop_async()
        self.assertTrue(sealed.is_file() and not store.exists())
        self.assertIsNone(access._roster)
        left_open = user_store.UserStores().acquire("friend@example.net")
        self.assertTrue(left_open.is_dir())
        await self.start_daemon()
        self.assertTrue((left_open.parent / "store.kpq").is_file() and not left_open.exists())
        # The guest's session outlived the daemon, and so did their work folder.
        back = await self.open_page(first.credential, "203.0.113.52")
        self.assertEqual((await answer(back, "listDir", "dirListing"))["root"], str(work))
        self.assertTrue(store.is_dir())

    async def test_a_page_is_sent_what_is_its_users_at_ready(self) -> None:
        """A guest's ``ready`` brings nothing of the owner's; the owner's brings it as before."""
        owner, visitor, work = await self.pages()
        await owner.send("saveMyModel", name="owners-model", endpoint="http://127.0.0.1:9/v1",
                         apiKey="sk-OWNER-KEY")
        models = await owner.event("myModelsData")
        self.assertIn("sk-OWNER-KEY", json.dumps(models))

        got = await at_ready(visitor)
        kinds = {event["type"] for event in got}
        self.assertLessEqual({"models", "inputHistory", "configData", "tipsData"}, kinds)
        # Nor the Browser tabs of this machine or the pages open on the owner's other machines.
        self.assertTrue(
            kinds.isdisjoint({"myModelsData", "notification", "error", "browserTabs"}), kinds,
        )
        self.assertNotIn("sk-OWNER-KEY", json.dumps(got))
        config = next(event for event in got if event["type"] == "configData")["config"]
        self.assertEqual((config["remote_password"], config["work_dir"]), ("", str(work)))

        got = await at_ready(owner)
        kinds = {event["type"] for event in got}
        self.assertLessEqual({"models", "myModelsData", "tipsData"}, kinds)
        self.assertEqual(len(machines_browser_tabs(got)), 1)
        self.assertIn({"type": "browserTabs", "remote": True, "tabs": []}, got)
        self.assertIn("sk-OWNER-KEY", json.dumps(got))
        [told] = sandbox_notices(got)

        # An event the daemon sends to no page in particular is the owner's.
        self.server._printer.broadcast({"type": "notification", "id": "n1", "message": "owner's"})
        self.assertEqual((await owner.event("notification"))["id"], "n1")
        await visitor.send("getUsers")
        self.assertNotIn("notification", [event["type"] for event in await until(visitor, "users")])
        # One that the code of a guest's command or task sends is that guest's.
        with user_context.use(user_store.default().context(GUEST)):
            self.server._printer.broadcast({"type": "notification", "id": "n2", "message": "hers"})
        self.assertEqual((await visitor.event("notification"))["id"], "n2")
        await owner.send("getUsers")
        self.assertNotIn("notification", [event["type"] for event in await until(owner, "users")])

        # The owner is told at every ``ready`` what the sandbox of the guests' programs cannot
        # prevent, so a page that left before it read the notice loses nothing, until they
        # tick "Do not show this again".  A guest cannot tick it for them.
        await visitor.send("dismissNotice", id=told["id"])
        self.assertEqual((await visitor.event("error"))["text"], users.OWNER_ONLY)
        self.assertEqual(sandbox_notices(await at_ready(owner)), [told])
        self.assertIs(told["dontShowAgain"], True)
        await owner.send("dismissNotice", id=told["id"])
        closed = {"type": "notification", "id": told["id"], "close": True}
        self.assertEqual(await owner.event("notification", id=told["id"]), closed)
        self.assertEqual(sandbox_notices(await at_ready(owner)), [])
        # What was dismissed is kept in the machine home, not in the daemon: the next daemon
        # does not tell the same sentences, and tells other ones (another kernel, another
        # version).  A dismissal that cannot be kept closes the toast all the same.
        await self.server.stop_async()
        await self.start_daemon()
        owner = await self.open_page(PASSWORD)
        self.assertEqual(sandbox_notices(await at_ready(owner)), [])
        kept = machine_home() / sandbox_limits.SANDBOX_LIMITS_DISMISSED
        kept.write_text("of other sentences")
        self.assertEqual(sandbox_notices(await at_ready(owner)), [told])
        kept.unlink()
        kept.mkdir()
        await owner.send("dismissNotice", id=told["id"])
        self.assertEqual(await owner.event("notification", id=told["id"]), closed)

    async def test_a_guests_voice_clip_is_not_kept(self) -> None:
        """The machine keeps the owner's last clips to replay a false wake word, no guest's."""
        owner, visitor, _ = await self.pages()
        heard = await answer(visitor, "voiceTranscribe", "voiceSpeech", audio=SILENCE)
        self.assertEqual(heard["text"], "")
        self.assertEqual(list(voice_debug_dir().glob("*")), [])
        heard = await answer(owner, "voiceTranscribe", "voiceSpeech", audio=SILENCE)
        self.assertEqual(heard["text"], "")
        self.assertEqual(sorted(kept.suffix for kept in voice_debug_dir().iterdir()),
                         [".json", ".wav"])


class TestUnsealedStoresNotice(GuestDoorsCase):
    """The owner is told of a store that could not be sealed, by a daemon that looks often."""

    async def asyncSetUp(self) -> None:
        """Start a daemon whose watchdog looks twice a second."""
        patch = pytest.MonkeyPatch()
        self.addCleanup(patch.undo)
        patch.setattr(web_server, "TUNNEL_CHECK_INTERVAL", 0.5)
        await super().asyncSetUp()

    async def test_the_owner_alone_is_told_of_a_store_that_could_not_be_sealed(self) -> None:
        """The notice names the guest and the reason, and is closed once the store is sealed."""
        owner, visitor, _ = await self.pages()
        folder = user_store.default().context(GUEST).store.parent
        friend = user_store.UserStores().acquire("friend@example.net").parent
        own = (folder / "store.pub").read_bytes()
        (folder / "store.pub").write_bytes((friend / "store.pub").read_bytes())
        self.addCleanup((folder / "store.pub").write_bytes, own)
        await visitor.socket.close()
        async with asyncio.timeout(EVENT_SECONDS):
            while not user_store.default().unsealed():
                await asyncio.to_thread(seal_what_nobody_holds)
                await asyncio.sleep(0.05)
        why = f"store.pub of {folder.name} is not the public key of its seed"
        told = await owner.event("notification", id=web_server.UNSEALED_STORES_NOTICE_ID)
        self.assertEqual((told["severity"], told["sticky"]), ("error", True))
        self.assertIn(f"\u2022 {GUEST}: {why}", told["message"])
        # The watchdog looks again and has nothing new to say: the owner is told once, so
        # what the pages get next for this notice is its close (at the end).
        await asyncio.sleep(2 * web_server.TUNNEL_CHECK_INTERVAL)

        # A page of the owner that connects now is told at its ``ready``; a guest's never.
        later = await self.open_local_page()
        notices = [event for event in await at_ready(later) if event["type"] == "notification"]
        self.assertIn(told, [{k: v for k, v in event.items() if k != "ts"} for event in notices])
        visitor = await self.open_page(visitor.credential, "203.0.113.53")
        kinds = [event["type"] for event in await at_ready(visitor)]
        self.assertNotIn("notification", kinds)

        # Sealed at last: the notice is closed on the owner's pages.
        await visitor.socket.close()
        (folder / "store.pub").write_bytes(own)
        async with asyncio.timeout(EVENT_SECONDS):
            while user_store.default().unsealed():
                await asyncio.to_thread(seal_what_nobody_holds)
                await asyncio.sleep(0.05)
        for page in (owner, later):
            closed = await page.event("notification", id=web_server.UNSEALED_STORES_NOTICE_ID)
            self.assertEqual(closed, {
                "type": "notification", "id": web_server.UNSEALED_STORES_NOTICE_ID, "close": True,
            })
