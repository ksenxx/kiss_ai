# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: forwarded commands a machine may take longer than a request's budget on.

A real local daemon and a real remote daemon registered as ``box``,
whose working directory is a git repository with a ``post-checkout``
hook that runs past :data:`~kiss.agents.sorcar.machines.REQUEST_TIMEOUT`
(as a Git LFS or dependency-install hook does).  The Source Control
graph's "Checkout (Detached)" on the machine runs git, so the hook:

* the ``gitAction`` reply is the machine's own result, not a "did not
  answer: no gitActionResult within 8s" error while the checkout
  completes there anyway;
* while it is pending, another surface's Explorer request to the
  machine is answered at once (the action waits on a link lane of its
  own), and afterwards the machine is not backed off as down.

A reader who opens a folded panel of the machine's transcript
(``getTaskEvents``) is answered at once while the machine is seconds
away from answering a sidebar subpanel: the fetch has an ``events``
link lane of its own.  It used to share the subpanels' ``panels`` lane,
where it waited for the machine's app probe at every click on a chat.
The slow subpanel request here is the machine's own ``add`` of an
address that accepts the connection and never answers.

The settings sheet's ``getClaudeCodeStatus`` / ``getCodexStatus`` and
the model picker's ``getClaudeCodeUsage`` are
waited for as long as the machine's own bound on ``claude auth status``
/ ``codex login status`` (20 s / 30 s).  A CLI that slow cannot be had
end to end: it takes a stand-in ``claude`` / ``codex`` executable (a
test double), so for them the test checks only that the forwarded probe
is the machine's answer.
"""

from __future__ import annotations

import asyncio
import json
import shlex
import socket
import time
from pathlib import Path

from kiss.agents.sorcar import machines as mach
from kiss.tests.conftest import posix_only
from kiss.tests.local_ws import open_local_connection
from kiss.tests.server.conftest import assert_repo_root, run_git_checked
from kiss.tests.server.test_remote_machine_settings import RemoteMachineCase

_HOOK_SECONDS = mach.REQUEST_TIMEOUT + 2
# The most the hook waits for the test's release after its sleep.
_HOOK_HOLD_TENTHS = 600


def _make_repo(work: Path, marks: Path) -> str:
    """Make *work* a repository of two commits with a slow ``post-checkout`` hook.

    The hook touches ``started`` in *marks*, sleeps ``_HOOK_SECONDS``,
    waits for ``release`` there (a minute at most) and touches ``done`` if it
    came: a hold that ran out fails the hook, so the checkout fails too.

    Returns:
        The first commit's sha.
    """
    run_git_checked(work, "init", "-q")
    assert_repo_root(work)
    for key, value in (
        ("user.email", "t@t"), ("user.name", "t"), ("commit.gpgsign", "false"),
    ):
        run_git_checked(work, "config", key, value)
    for text in ("one", "two"):
        (work / "f.txt").write_text(text + "\n")
        run_git_checked(work, "add", "-A")
        run_git_checked(work, "commit", "-qm", text)
    started, release, done = (
        shlex.quote(str(marks / name)) for name in ("started", "release", "done")
    )
    hook = work / ".git" / "hooks" / "post-checkout"
    hook.write_text(
        f"#!/bin/sh\ntouch {started}\nsleep {_HOOK_SECONDS:g}\nn=0\n"
        f"while [ ! -e {release} ] && [ $n -lt {_HOOK_HOLD_TENTHS} ]; do\n"
        "    sleep 0.1; n=$((n + 1))\ndone\n"
        f"[ -e {release} ] && touch {done}\n",
    )
    hook.chmod(0o755)
    return run_git_checked(work, "rev-parse", "HEAD~1").strip()


async def _appeared(path: Path, seconds: float) -> None:
    """Wait until *path* exists, *seconds* at most."""
    async with asyncio.timeout(seconds):
        while not path.exists():
            await asyncio.sleep(0.05)


class TestSlowMachineForwards(RemoteMachineCase):
    """A machine's slow Git action and CLI probes are waited for, on lanes of their own."""

    @posix_only("the slow git hook is a POSIX shell script")
    async def test_a_slow_git_action_is_answered_and_holds_up_nothing(self) -> None:
        marks = Path(self.tmpdir)
        first_sha = await asyncio.to_thread(_make_repo, self.box_work, marks)
        # Released at the latest when the test ends, so the hook ends too.
        self.addCleanup((marks / "release").touch)
        started = time.monotonic()
        await self._send({
            "type": "gitAction", "action": "checkoutDetached", "sha": first_sha,
            "workDir": str(self.box_work), "tabId": "tab-box", "token": "act", "machine": "box",
        })
        # The checkout runs on the machine, and its hook holds it there
        # until the test releases it.
        await _appeared(marks / "started", 60)
        # Meanwhile another surface browses the machine: answered while
        # the action is held, not queued behind it on the machine's link.
        reader, writer = await open_local_connection(self.server)
        self.addCleanup(writer.close)
        try:
            writer.write(json.dumps({
                "type": "listDir", "path": str(self.box_work), "token": "tree",
                "machine": "box",
            }).encode("utf-8") + b"\n")
            await writer.drain()
            listing = await self._next("dirListing", reader=reader)
        finally:
            (marks / "release").touch()
        self.assertEqual(listing.get("error", ""), "")
        self.assertEqual(listing["machine"], "box")
        self.assertIn("f.txt", [entry["name"] for entry in listing["entries"]])

        acted = await self._next("gitActionResult")
        self.assertEqual(acted.get("error", ""), "")
        self.assertEqual(acted["machine"], "box")
        self.assertTrue(acted["ok"])
        self.assertEqual(acted["token"], "act")
        # The action really outlasted a request's usual budget.
        self.assertTrue((marks / "done").exists())
        self.assertGreater(time.monotonic() - started, mach.REQUEST_TIMEOUT)
        head = await asyncio.to_thread(run_git_checked, self.box_work, "rev-parse", "HEAD")
        self.assertEqual(head.strip(), first_sha)
        # The machine was not backed off as down: the next request goes through.
        status = await self._ask({
            "type": "gitStatus", "workDir": str(self.box_work), "token": "scm", "machine": "box",
        }, "gitStatus")
        self.assertEqual(status.get("error", ""), "")
        self.assertEqual(status["machine"], "box")

    async def test_a_folded_panels_events_do_not_wait_for_a_subpanel(self) -> None:
        silent = socket.socket()
        silent.bind(("127.0.0.1", 0))
        silent.listen(1)
        silent.settimeout(60)
        self.addCleanup(silent.close)
        await self._send({
            "type": "machineAction", "action": "add", "name": "typo", "machine": "box",
            "address": f"https://127.0.0.1:{silent.getsockname()[1]}", "machinePassword": "pw",
        })
        # The machine is dialling the address, whose TLS handshake never
        # comes: its ``machines`` reply holds its ``panels`` lane from here.
        held, _ = await asyncio.to_thread(silent.accept)
        self.addCleanup(held.close)
        piece = await self._ask({
            "type": "getTaskEvents", "taskId": "no-such-task", "tabId": "tab-box",
            "token": "lazy-1", "machine": "box",
        }, "taskEventsPiece")
        # Answered while the dial was held: the add had not been answered.
        early = [
            msg for msg in self.skipped
            if msg.get("type") == "machines" and msg.get("forwarded")
            and msg.get("action") == "add"
        ]
        self.assertEqual(early, [], "the panel's events waited for the subpanel's reply")
        self.assertEqual(piece.get("error", ""), "")
        self.assertEqual(
            (piece["machine"], piece["token"], piece["events"]), ("box", "lazy-1", []),
        )
        held.close()  # the machine's dial fails now
        added = await self._next("machines", forwarded=True)
        self.assertEqual((added["action"], added["name"]), ("add", "typo"))
        self.assertIn("is unreachable", added["error"])

    async def test_cli_status_probes_are_the_machines_answers(self) -> None:
        for cmd_type, reply_type in (
            ("getClaudeCodeStatus", "claudeCodeStatus"), ("getCodexStatus", "codexStatus"),
            ("getClaudeCodeUsage", "claudeCodeUsage"),
        ):
            reply = await self._ask_box({"type": cmd_type}, reply_type)
            self.assertEqual(reply["machine"], "box")
            # ``installed`` is the machine's status report, never in a
            # link failure's reply.
            self.assertIn("installed", reply, reply)
