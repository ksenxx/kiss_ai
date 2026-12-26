# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: the Git Commit button of a tab picked onto a registered machine.

A real local daemon and a real remote daemon (``box``, a subprocess
with its own home and working directory).  An ``autocommitAction``
stamped ``machine`` commits the folder on the machine, not the local
daemon's, and the outcome comes back to the local client as the
usual toast plus ``autocommit_done``.
"""

from __future__ import annotations

import asyncio
import shlex
import time
from pathlib import Path
from typing import Any

from kiss.tests.server.conftest import run_git_checked
from kiss.tests.server.remote_tabs_probe import machine_of
from kiss.tests.server.test_remote_machine_settings import (
    REPLY_SECONDS,
    RemoteMachineCase,
    _as_another_client,
)

_git = run_git_checked

# A pre-commit hook that says it was entered, then holds the commit until
# the test releases it (a minute at most, should the test never do).
_HELD_HOOK = (
    "#!/bin/sh\n"
    ": > {entered}\n"
    "i=0\n"
    'while [ ! -e {release} ] && [ "$i" -lt 600 ]; do sleep 0.1; i=$((i + 1)); done\n'
    ": > {left}\n"
)


def _make_repo(path: Path) -> None:
    """Turn the existing folder *path* into a git repo with one commit."""
    _git(path, "init", "-q")
    _git(path, "config", "user.email", "t@t")
    _git(path, "config", "user.name", "t")
    _git(path, "config", "commit.gpgsign", "false")
    (path / "f.txt").write_text("one\n")
    _git(path, "add", "-A")
    _git(path, "commit", "-qm", "init")


class _HeldCommit:
    """A pre-commit hook in *repo* that holds every commit there until :meth:`release`."""

    def __init__(self, repo: Path, markers: Path) -> None:
        markers.mkdir()
        self.entered = markers / "entered"
        self.left = markers / "left"
        self._release = markers / "release"
        hook = repo / ".git" / "hooks" / "pre-commit"
        # Bytes: /bin/sh reads LF lines, whatever the platform's newline.
        # Each marker single-quoted: a ``$`` or space in the path stays literal.
        hook.write_bytes(_HELD_HOOK.format(
            entered=shlex.quote(str(self.entered)),
            release=shlex.quote(str(self._release)),
            left=shlex.quote(str(self.left)),
        ).encode())
        hook.chmod(0o755)

    def release(self) -> None:
        """Let the held commit (and any later one) go on."""
        self._release.touch()


async def _appears(path: Path, what: str) -> None:
    """Wait for *path* to exist (``REPLY_SECONDS`` at most); *what* names it in the failure."""
    deadline = time.monotonic() + REPLY_SECONDS
    while not path.exists():
        assert time.monotonic() < deadline, f"{what} within {REPLY_SECONDS:g} s"
        await asyncio.sleep(0.05)


async def _git_off_loop(path: Path, *args: str) -> str:
    """Run ``git *args`` in *path* on a worker thread: the local daemon runs on the loop."""
    return await asyncio.to_thread(_git, path, *args)


async def _head(path: Path) -> str:
    """The commit id of HEAD in *path*."""
    return (await _git_off_loop(path, "rev-parse", "HEAD")).strip()


async def _subject(path: Path) -> str:
    """The first non-empty line of HEAD's commit message, as the outcome toast names it."""
    message = await _git_off_loop(path, "log", "-1", "--format=%B")
    return next(line.strip() for line in message.splitlines() if line.strip())


class TestGitCommitOnMachine(RemoteMachineCase):
    """``autocommitAction`` stamped ``machine`` commits on that machine."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        # Off the loop: the local daemon runs on it.
        await asyncio.to_thread(_make_repo, self.box_work)
        await asyncio.to_thread(_make_repo, self.home_work)
        (self.home_work / "f.txt").write_text("home change\n")

    async def _commit_outcome(self, cmd: dict[str, Any]) -> list[dict[str, Any]]:
        """Send *cmd* and return every message up to and including its ``autocommit_done``."""
        done = await self._ask(cmd, "autocommit_done")
        return [*self.skipped, done]

    async def _assert_home_untouched(self, home_before: str) -> None:
        """Assert the local repo is still at *home_before* with its one change uncommitted."""
        head = await _head(self.home_work)
        self.assertEqual(head, home_before, "the local repo must not be committed")
        status = await _git_off_loop(self.home_work, "status", "--porcelain")
        self.assertEqual(status.strip(), "M f.txt")

    async def test_commit_lands_on_the_machine(self) -> None:
        (self.box_work / "f.txt").write_text("one\ntwo\n")
        (self.box_work / "new.txt").write_text("on the box\n")
        box_before, home_before = await _head(self.box_work), await _head(self.home_work)

        seen = await self._commit_outcome({
            "type": "autocommitAction", "tabId": "t-box",
            "workDir": str(self.box_work), "machine": "box",
        })

        notes = [m for m in seen if m.get("type") == "notification"]
        self.assertEqual(notes[0]["message"], "Committing on box…")
        self.assertEqual(notes[0]["tabId"], "t-box")
        self.assertEqual(notes[0]["id"], "manual-commit:t-box")
        done = seen[-1]
        self.assertTrue(done["success"], done)
        self.assertTrue(done["committed"], done)
        self.assertTrue(done["manual"], done)
        self.assertEqual(done["tabId"], "t-box")
        self.assertEqual(done["workDir"], str(self.box_work))
        self.assertTrue(done["message"].startswith("box: Committed: "), done)
        self.assertEqual(notes[-1]["message"], done["message"])
        self.assertEqual(notes[-1]["severity"], "info")
        self.assertIn("commitMessage", done)

        box_after = await _head(self.box_work)
        self.assertNotEqual(box_after, box_before, "the box repo must have a new commit")
        status = await _git_off_loop(self.box_work, "status", "--porcelain")
        self.assertEqual(status.strip(), "")
        shown = await _git_off_loop(self.box_work, "show", "--stat", "--format=%B", "HEAD")
        self.assertIn("new.txt", shown)
        await self._assert_home_untouched(home_before)

    async def test_empty_folder_is_the_machines_own(self) -> None:
        (self.box_work / "f.txt").write_text("one\ntwo\n")
        box_before, home_before = await _head(self.box_work), await _head(self.home_work)

        seen = await self._commit_outcome({
            "type": "autocommitAction", "tabId": "t-box", "workDir": "", "machine": "box",
        })

        done = seen[-1]
        self.assertTrue(done["committed"], done)
        self.assertEqual(done["workDir"], str(self.box_work))
        self.assertNotEqual(await _head(self.box_work), box_before)
        await self._assert_home_untouched(home_before)

    async def test_clean_machine_folder_is_a_noop(self) -> None:
        box_before, home_before = await _head(self.box_work), await _head(self.home_work)

        seen = await self._commit_outcome({
            "type": "autocommitAction", "tabId": "t-box",
            "workDir": str(self.box_work), "machine": "box",
        })

        done = seen[-1]
        self.assertTrue(done["success"], done)
        self.assertFalse(done["committed"], done)
        self.assertEqual(done["message"], "box: Nothing to commit.")
        self.assertEqual(await _head(self.box_work), box_before)
        await self._assert_home_untouched(home_before)

    async def test_unknown_machine_is_reported(self) -> None:
        home_before = await _head(self.home_work)

        seen = await self._commit_outcome({
            "type": "autocommitAction", "tabId": "t-nowhere",
            "workDir": str(self.home_work), "machine": "nowhere",
        })

        done = seen[-1]
        self.assertFalse(done["success"], done)
        self.assertFalse(done["committed"], done)
        self.assertEqual(done["tabId"], "t-nowhere")
        self.assertEqual(done["message"], "no machine named 'nowhere'")
        notes = [m for m in seen if m.get("type") == "notification"]
        self.assertEqual(notes[-1]["severity"], "error")
        self.assertEqual(notes[-1]["message"], done["message"])
        await self._assert_home_untouched(home_before)

    async def test_another_tabs_outcome_on_the_machine_is_not_taken(self) -> None:
        """A commit of another tab on the machine, by its own client, is not this tab's answer."""
        # A pre-commit hook holds the box's commit of this tab's folder
        # while another of the box's clients commits a clean repo for
        # another tab: the box broadcasts that instant ``autocommit_done``
        # to its browsers while the link is still waiting, and it must
        # not pass for this tab's outcome.
        held = _HeldCommit(self.box_work, Path(self.tmpdir) / "hook")
        (self.box_work / "f.txt").write_text("one\ntwo\n")
        other = Path(self.tmpdir) / "box-other"
        other.mkdir()
        await asyncio.to_thread(_make_repo, other)
        box_before = await _head(self.box_work)

        await self._send({
            "type": "autocommitAction", "tabId": "t-box",
            "workDir": str(self.box_work), "machine": "box",
        })
        try:
            await _appears(held.entered, "the box's commit reached its pre-commit hook")
            # The other tab's outcome arrives while this tab's commit is held.
            await asyncio.to_thread(
                _as_another_client, self.remote.url,
                [{"type": "autocommitAction", "tabId": "t-other", "workDir": str(other)}],
                "autocommit_done",
            )
            self.assertFalse(held.left.exists(), "the hook let the commit go unreleased")
        finally:
            held.release()
        done = await self._next("autocommit_done")

        self.assertEqual(done["tabId"], "t-box")
        self.assertTrue(done["committed"], done)
        self.assertTrue(done["message"].startswith("box: Committed: "), done)
        self.assertNotEqual(await _head(self.box_work), box_before)
        self.assertEqual((await _git_off_loop(other, "status", "--porcelain")).strip(), "")

    async def test_a_bound_tab_is_told_once(self) -> None:
        """A tab bound to the machine relays its tab-stamped events; the outcome comes once."""
        await self._send({
            "type": "resumeSession", "tabId": "t-box", "machine": "box", "id": "no-such-chat",
        })
        remote_tabs = self.server._server_api.remote_tabs
        for _ in range(200):
            if machine_of(remote_tabs, "t-box") == "box":
                break
            await asyncio.sleep(0.05)
        self.assertEqual(machine_of(remote_tabs, "t-box"), "box", "the tab is bound to the box")
        (self.box_work / "f.txt").write_text("one\ntwo\n")

        seen = await self._commit_outcome({
            "type": "autocommitAction", "tabId": "t-box",
            "workDir": str(self.box_work), "machine": "box",
        })
        self.assertTrue(seen[-1]["committed"], seen[-1])
        # The relay would deliver the machine's tab-stamped toasts and
        # outcome on this connection too, after the link's reply.  A
        # Git Commit of the (now clean) folder by the box's own client
        # is broadcast to the box's browsers, the relay among them,
        # after those frames: its relayed outcome fences the sequence.
        mark = len(self.skipped)
        await asyncio.to_thread(
            _as_another_client, self.remote.url,
            [{"type": "autocommitAction", "tabId": "t-box", "workDir": str(self.box_work)}],
            "autocommit_done",
        )
        fence = await self._next("autocommit_done")
        self.assertEqual(fence["tabId"], "t-box")
        self.assertFalse(fence["committed"], fence)
        relayed = self.skipped[mark:]
        toasts = [m["message"] for m in seen if m.get("type") == "notification"]
        self.assertEqual(
            toasts, ["Committing on box…", f"box: Committed: {await _subject(self.box_work)}"],
        )
        # Up to the fence the relay carried the fence's own toast alone:
        # neither the first commit's toasts nor its outcome came twice.
        self.assertEqual(
            [m["message"] for m in relayed if m.get("type") == "notification"],
            ["Nothing to commit."],
        )
        self.assertEqual([m for m in relayed if m.get("type") == "autocommit_done"], [])
        dones = [m for m in seen if m.get("type") == "autocommit_done"]
        self.assertEqual(len(dones), 1, dones)

    async def test_a_commit_already_running_on_the_machine_is_reported(self) -> None:
        """The machine's own in-flight commit of the tab answers the link at once."""
        held = _HeldCommit(self.box_work, Path(self.tmpdir) / "hook")
        (self.box_work / "f.txt").write_text("one\ntwo\n")
        box_before = await _head(self.box_work)
        # The box's own client starts the commit, held in its hook, and
        # stays connected until that commit's outcome.
        own_commit = asyncio.create_task(asyncio.to_thread(
            _as_another_client, self.remote.url,
            [{"type": "autocommitAction", "tabId": "t-box", "workDir": str(self.box_work)}],
            "autocommit_done",
        ))
        try:
            await _appears(held.entered, "the box's own commit reached its pre-commit hook")

            seen = await self._commit_outcome({
                "type": "autocommitAction", "tabId": "t-box",
                "workDir": str(self.box_work), "machine": "box",
            })

            done = seen[-1]
            self.assertFalse(done["success"], done)
            self.assertEqual(done["message"], "box: A Git Commit of this tab is already running.")
            self.assertEqual(
                await _head(self.box_work), box_before,
                "answered while the box's own commit still ran",
            )
        finally:
            # Pass or fail, the box's own commit ends before the daemons
            # are stopped: its client gets an outcome within one deadline.
            held.release()
            await asyncio.wait_for(own_commit, REPLY_SECONDS)
        # The outcome the client saw may be a broadcast of another; the
        # commit itself is over once HEAD has moved.
        deadline = time.monotonic() + REPLY_SECONDS
        while await _head(self.box_work) == box_before:
            assert time.monotonic() < deadline, "the box's own commit never landed"
            await asyncio.sleep(0.05)
