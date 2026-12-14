# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the machine list (``getMachines``, ``machineAction``)
and the Schedule subpanel's action buttons, over the local connection of
a real daemon.

* ``getMachines`` lists the local machine first (always reachable, at
  the daemon's own address and port) and then every registered
  machine, pinged through its daemon link: a real remote daemon
  (:mod:`kiss.tests.remote_daemon`) is reachable, a machine nobody
  listens at the URL of and an older version's entry with an SSH login
  nobody serves are unreachable with the reason; the pings are cached
  and ``refresh`` pings again.  Each row carries the fingerprint of the
  machine's key (the local row this machine's own), empty for an older
  version's entry, which has no key until it is enrolled.
* ``machineAction`` adds (after a real handshake: a wrong password is
  refused), removes and renames machines, answering with the fresh
  list; the reply to an ``add`` that worked says what it did
  (``info``), the reply to a ``rename`` both names.  An action it does
  not know is refused and changes nothing.
* A registry that changed, whoever wrote it, is pushed to every page
  at once: without waiting for a machine that hangs, and while the
  pings of an earlier change are still under way.
* ``cronAction`` pauses, resumes, edits, runs and removes a stored cron
  job, answering with the fresh ``cronJobs`` list and the error text of
  a refused action.

Not reached: the ``except`` of
``RemoteAccessServer._push_changed_registry`` (a push that fails is
logged, since the watch does not wait for it).  Nothing in the push
fails without a test double: a registry that cannot be read is an
empty one, and a machine that cannot be reached is a row of the list.
"""

from __future__ import annotations

import asyncio
import json
import math
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

from kiss.agents.sorcar import cron_agent, machine_channel
from kiss.agents.sorcar import machines as mach
from kiss.core import user_config
from kiss.core.locked import locked_call
from kiss.core.user_config import load_config, save_config
from kiss.server import sidebar_panels
from kiss.server.web_server import (
    MACHINES_LISTING_GRACE_SECONDS,
    MACHINES_REGISTRY_POLL_SECONDS,
    RemoteAccessServer,
)
from kiss.tests.conftest import find_free_port
from kiss.tests.local_ws import _generate_self_signed_cert, open_local_connection
from kiss.tests.remote_daemon import RemoteDaemon, start_remote_daemon
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_sidebar_panels import _step_wall_clock_back

# What the page of another daemon on the same ``config.json`` does when it picks a machine.
_PICK_ELSEWHERE = """
from kiss.core.user_config import save_config
save_config({"last_machine": "elsewhere"})
"""


def _writes_the_config(local: dict[str, Any]) -> bool:
    """Pause matcher at ``locked_call``: a write of ``config.json``, before it takes its locks."""
    return local["lock"] is user_config._config_lock


def _fingerprint(daemon: RemoteDaemon) -> str:
    """The fingerprint of the key *daemon* signs its links with, read from its own home.

    The daemon makes its keys when the first machine dials it: there is
    nothing to read before a machine was added.
    """
    public = (daemon.home / "keys" / "machine.sig.pub").read_bytes()
    return mach.key_fingerprint(machine_channel.encoded(public))


#: A key no daemon answers with: the entry of a machine that was added and
#: is never heard (an entry without a key is an older version's, which a
#: link enrols before it dials).
_UNHEARD_KEY = machine_channel.encoded(b"the key of no daemon")


def _forget_machine_pings() -> None:
    """Drop the cached machine pings (and host names) so the next report pings anew."""
    with sidebar_panels._machines_lock:
        sidebar_panels._machines_pinged_at = -math.inf
        mach._hosts.clear()


class TestMachinesAndCronActions(IsolatedAsyncioTestCase):
    """One local daemon, one remote daemon, one registry, one cron store."""

    async def asyncSetUp(self) -> None:
        # Cleanups, each registered as its resource starts, not asyncTearDown:
        # unittest skips the tear-down when the set-up fails.  They run
        # last-registered first: the registry is emptied before the pings
        # are forgotten, as the tear-down did.
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.saved_jobs = cron_agent.load_jobs()
        self.addCleanup(cron_agent.save_jobs, self.saved_jobs)
        cron_agent.save_jobs([])
        mach.save_machines([])
        _forget_machine_pings()
        self.addCleanup(_forget_machine_pings)
        self.addCleanup(mach.save_machines, [])
        self.remote = await asyncio.to_thread(
            start_remote_daemon, Path(self.tmpdir) / "remote-home", password="pw-remote",
        )
        self.addCleanup(self.remote.stop)
        certfile = Path(self.tmpdir) / "cert.pem"
        keyfile = Path(self.tmpdir) / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=find_free_port(), certfile=str(certfile),
            keyfile=str(keyfile), url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
        )
        # Registered before the start: one that fails part-way is stopped too.
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()
        self.reader, self.writer = await open_local_connection(self.server)
        self.addCleanup(self.writer.close)

    async def _ask(self, cmd: dict[str, Any], reply_type: str) -> dict[str, Any]:
        """Send *cmd* and return the first *reply_type* message."""
        self.writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await self.writer.drain()
        for _ in range(100):
            line = await asyncio.wait_for(self.reader.readline(), timeout=90.0)
            assert line, "local connection closed"
            msg: dict[str, Any] = json.loads(line.decode("utf-8"))
            if msg.get("type") == reply_type:
                return msg
        raise AssertionError(f"no {reply_type} reply")

    async def _machines(self, **fields: Any) -> dict[str, Any]:
        return await self._ask({"type": "getMachines", **fields}, "machines")

    async def _registry_pushes_settled(self) -> None:
        """Read the pushes the test's own writes to ``machines.json`` trigger.

        The daemon polls the registry every ``MACHINES_REGISTRY_POLL_SECONDS``
        and pushes a ``machines`` list, shaped like a ``getMachines``
        reply, at every change it sees; a push computed between two of
        the test's writes would otherwise be read as the reply to the
        listing asked right after them.  Waits for the push that lists
        every registered machine with what its ping said (the daemon
        first lists a machine it is still pinging as ``checking``, when
        the pings take long): it follows the last write, and no other
        can come until the registry changes again.
        """
        names = [socket.gethostname().split(".")[0], *(m.name for m in mach.load_machines())]
        while True:
            pushed = await self._next_pushed("machines", MACHINES_REGISTRY_POLL_SECONDS + 30.0)
            rows = pushed["machines"]
            if [row["name"] for row in rows] == names and all(
                row["status"] != "checking" for row in rows
            ):
                return

    async def test_get_machines_lists_local_then_registered_with_status(self) -> None:
        """The local row leads; a live remote is reachable, dead addresses are not."""
        await asyncio.to_thread(mach.add_and_introduce, "box", self.remote.url, "pw-remote")
        dead_port = find_free_port()
        mach.save_machines([
            *mach.load_machines(),
            mach.Machine(name="dead", url=f"https://127.0.0.1:{dead_port}", key=_UNHEARD_KEY),
            # An older version's entry: no key, an ssh login to enrol over.
            mach.Machine(name="sshbox", ssh=f"nobody@127.0.0.1:{dead_port}"),
        ])
        await self._registry_pushes_settled()
        reply = await self._machines()
        self.assertEqual((reply["action"], reply["error"]), ("", ""))
        rows = {row["name"]: row for row in reply["machines"]}
        self.assertEqual(
            [row["name"] for row in reply["machines"]],
            [socket.gethostname().split(".")[0], "box", "dead", "sshbox"],
        )
        local = reply["machines"][0]
        self.assertEqual(local["local"], True)
        self.assertEqual(local["status"], "reachable")
        self.assertEqual(local["ip"], "127.0.0.1")
        self.assertEqual(local["port"], self.server.port)
        self.assertEqual(local["address"], f"https://127.0.0.1:{self.server.port}")
        # What a person compares with the fingerprint box shows for this machine.
        self.assertRegex(local["fingerprint"], r"^[0-9a-f]{4}(-[0-9a-f]{4}){3}$")
        self.assertEqual(local["fingerprint"], mach.own_fingerprint())
        box = rows["box"]
        self.assertEqual(box["local"], False)
        self.assertEqual(box["status"], "reachable")
        self.assertEqual(box["error"], "")
        self.assertEqual(box["ip"], "127.0.0.1")
        self.assertEqual(box["port"], self.remote.port)
        self.assertEqual(box["address"], self.remote.url)
        self.assertEqual(box["fingerprint"], _fingerprint(self.remote))
        self.assertNotEqual(box["fingerprint"], local["fingerprint"])
        dead = rows["dead"]
        self.assertEqual(dead["status"], "unreachable")
        self.assertIn("dead", dead["error"])
        self.assertEqual((dead["ip"], dead["port"]), ("127.0.0.1", dead_port))
        self.assertEqual(dead["fingerprint"], mach.key_fingerprint(_UNHEARD_KEY))
        sshbox = rows["sshbox"]
        self.assertEqual(sshbox["status"], "unreachable")
        self.assertEqual(sshbox["address"], f"ssh nobody@127.0.0.1:{dead_port}")
        self.assertEqual(sshbox["ip"], "127.0.0.1")
        self.assertEqual(sshbox["port"], 0, "an entry without a URL is dialled nowhere")
        self.assertEqual(sshbox["fingerprint"], "", "an entry that never enrolled has no key")
        self.assertIn("sshbox", sshbox["error"])
        # The pings are cached: a second request serves the same probe,
        # and `refresh` pings again.
        pinged_at = sidebar_panels._machines_pinged_at
        await self._machines()
        self.assertEqual(sidebar_panels._machines_pinged_at, pinged_at)
        refreshed = await self._machines(refresh=True)
        refreshed_at = sidebar_panels._machines_pinged_at
        self.assertGreater(refreshed_at, pinged_at)
        self.assertEqual(
            [row["status"] for row in refreshed["machines"]],
            ["reachable", "reachable", "unreachable", "unreachable"],
        )
        # A report with an unreachable machine is served for
        # MACHINES_DOWN_TTL_SECONDS only (not the full TTL): a machine
        # back within seconds (the laptop woke) is not shown red for a
        # minute.  Ageing the probe past the short window makes the
        # next request ping again; the dead rows cost no dial (the links
        # are backed off), so it answers at once.
        with sidebar_panels._machines_lock:
            sidebar_panels._machines_pinged_at -= sidebar_panels.MACHINES_DOWN_TTL_SECONDS
        started = time.monotonic()
        repinged = await self._machines()
        self.assertLess(time.monotonic() - started, mach.REQUEST_TIMEOUT)
        self.assertGreater(sidebar_panels._machines_pinged_at, refreshed_at)
        self.assertEqual(
            [row["status"] for row in repinged["machines"]],
            ["reachable", "reachable", "unreachable", "unreachable"],
        )

    async def _next_pushed(self, reply_type: str, timeout: float) -> dict[str, Any]:
        """Return the next *reply_type* message the daemon sends unasked."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            line = await asyncio.wait_for(
                self.reader.readline(), timeout=max(0.1, deadline - time.monotonic()),
            )
            assert line, "local connection closed"
            msg: dict[str, Any] = json.loads(line.decode("utf-8"))
            if msg.get("type") == reply_type:
                return msg
        raise AssertionError(f"no {reply_type} pushed within {timeout}s")

    async def test_a_registry_written_behind_the_daemon_is_pushed_to_every_client(self) -> None:
        """A machine added by another process (a /machine add task, the CLI) is pushed unasked."""
        reply = await self._machines()
        self.assertEqual(len(reply["machines"]), 1, "only the local row to begin with")
        # Another process registers a machine: the daemon notices the
        # rewritten machines.json and sends the fresh list without a
        # getMachines, so each surface's list of machines takes in
        # the newcomer.
        await asyncio.to_thread(mach.add_and_introduce, "box", self.remote.url, "pw-remote")
        pushed = await self._next_pushed("machines", 15.0)
        self.assertEqual((pushed["action"], pushed["error"]), ("", ""))
        self.assertEqual([row["name"] for row in pushed["machines"]][1:], ["box"])
        self.assertEqual(pushed["machines"][1]["status"], "reachable")
        # Removal is pushed too.
        await asyncio.to_thread(mach.remove_and_tell, "box")
        gone = await self._next_pushed("machines", 15.0)
        self.assertEqual([row["name"] for row in gone["machines"]][1:], [])
        # An unchanged registry pushes nothing more.
        with self.assertRaises((AssertionError, asyncio.TimeoutError)):
            await self._next_pushed("machines", 5.0)

    async def test_every_page_lists_a_changed_registry_at_once(self) -> None:
        """A page's list follows the registry without waiting for a machine that hangs.

        The drop-down of an open page lists what the daemon pushes.  The
        push used to wait for the ping of every machine: with one that
        takes its whole handshake budget to fail, a machine added or
        removed showed seconds later.  The daemon now sends the
        registry as it is, the machines it has not pinged yet as
        ``checking``, when the pings take longer than
        ``web_server.MACHINES_LISTING_GRACE_SECONDS``, and the pinged
        list after.  Nor does it wait for those pings before it looks
        at the registry again: a change made meanwhile is listed as
        soon, and the list pinged for the registry before it is not
        sent.
        """
        host = socket.gethostname().split(".")[0]
        _answers, other_writer = await open_local_connection(self.server)
        self.addCleanup(other_writer.close)
        await asyncio.to_thread(mach.add_and_introduce, "box", self.remote.url, "pw-remote")
        await self._registry_pushes_settled()
        # Something listens there and never answers: the link's dial
        # ends with its handshake budget.
        silent = socket.socket()
        self.addCleanup(silent.close)
        silent.bind(("127.0.0.1", 0))
        silent.listen()
        entry = mach.Machine(
            name="silent", url=f"https://127.0.0.1:{silent.getsockname()[1]}", key=_UNHEARD_KEY,
        )
        # Written behind the daemon, as a ``/machine add`` task or the CLI writes it.
        mach.save_machines([*mach.load_machines(), entry])
        written = time.monotonic()
        # A page asks for the list at that moment: its report is the
        # one that dials the machine, for as long as the dial lasts.
        self.writer.write(
            json.dumps({"type": "getMachines", "refresh": True, "generation": 7}).encode()
            + b"\n"
        )
        await self.writer.drain()
        listed = await self._next_pushed("machines", 60.0)
        waited = time.monotonic() - written
        self.assertEqual(
            [(row["name"], row["status"]) for row in listed["machines"]],
            [(host, "reachable"), ("box", "reachable"), ("silent", "checking")],
        )
        self.assertEqual((listed["action"], listed["error"]), ("", ""))
        # The daemon lists within its poll and its grace (1.5 s).  The
        # bound here is the one that tells that from a list held for
        # the dial (its whole budget) on a machine other suites load.
        self.assertLess(waited, mach.REQUEST_TIMEOUT - 2.0, "listed before the dial gave up")
        row = listed["machines"][2]
        self.assertEqual(
            (row["address"], row["ip"], row["port"], row["label"], row["local"], row["error"]),
            (entry.url, "127.0.0.1", silent.getsockname()[1], "silent", False, ""),
        )
        self.assertEqual(row["fingerprint"], mach.key_fingerprint(_UNHEARD_KEY))
        # A machine registered while that one is still dialled (nothing
        # listens at its address: its own dial fails at once).
        late = mach.Machine(
            name="late", url=f"https://127.0.0.1:{find_free_port()}",
            key=machine_channel.encoded(b"the key of another"),
        )
        mach.save_machines([*mach.load_machines(), late])
        written = time.monotonic()
        relisted = await self._next_pushed("machines", 60.0)
        # At worst the poll and twice the grace (2.5 s: the watch may be
        # waiting out the first change's grace), with room for the load;
        # the dial that is under way lasts longer than this bound.
        self.assertLess(
            time.monotonic() - written,
            MACHINES_REGISTRY_POLL_SECONDS + MACHINES_LISTING_GRACE_SECONDS + 2.5,
            "listed while the first change's pings were still under way",
        )
        self.assertEqual(
            [row["name"] for row in relisted["machines"]], [host, "box", "silent", "late"],
        )
        # The list that was asked for before ``late`` was registered,
        # and pinged across that change, is of the registry as it is
        # when it is sent: it does not take ``late`` off the pages again.
        # The other list is the one pinged for the registry as it is now.
        lists = [await self._next_pushed("machines", 60.0) for _ in range(2)]
        answered = next(sent for sent in lists if sent.get("generation") == 7)
        self.assertEqual(
            [row["name"] for row in answered["machines"]], [host, "box", "silent", "late"],
        )
        pinged = next(sent for sent in lists if sent is not answered)
        self.assertEqual(
            [(row["name"], row["status"]) for row in pinged["machines"]],
            [
                (host, "reachable"), ("box", "reachable"), ("silent", "unreachable"),
                ("late", "unreachable"),
            ],
        )
        self.assertIn("silent", pinged["machines"][2]["error"])
        # Another page of the owner removes a machine, then adds it
        # again: this page is told at once, with what the last ping
        # said of the machines that stay.
        for action, names in (
            ("remove", ["silent", "late"]), ("add", ["silent", "late", "box"]),
        ):
            other_writer.write(json.dumps({
                "type": "machineAction", "action": action, "name": "box",
                "address": self.remote.url, "machinePassword": "pw-remote",
            }).encode("utf-8") + b"\n")
            await other_writer.drain()
            asked = time.monotonic()
            pushed = await self._next_pushed("machines", 60.0)
            self.assertLess(time.monotonic() - asked, mach.REQUEST_TIMEOUT - 2.0)
            self.assertEqual([row["name"] for row in pushed["machines"]][1:], names)
            self.assertEqual(pushed["action"], "", "a push, not the other page's answer")
            # The pinged list follows a listing sent ahead of the pings.
            if any(row["status"] == "checking" for row in pushed["machines"]):
                await self._registry_pushes_settled()

    async def test_an_address_named_machine_is_labelled_by_its_host_name(self) -> None:
        """An address-registered machine reads as its daemon's host name; a chosen name stays."""
        # A machine has one entry in the registry (it is known by its key):
        # the machine with the chosen name is a second daemon.
        other = await asyncio.to_thread(
            start_remote_daemon, Path(self.tmpdir) / "remote2-home", password="pw-remote2",
        )
        self.addCleanup(other.stop)
        await asyncio.to_thread(mach.add_and_introduce, "", self.remote.url, "pw-remote")
        await asyncio.to_thread(mach.add_and_introduce, "box", other.url, "pw-remote2")
        mach.save_machines([
            *mach.load_machines(),
            mach.Machine(
                name="dead", url=f"https://127.0.0.1:{find_free_port()}", key=_UNHEARD_KEY,
            ),
        ])
        await self._registry_pushes_settled()
        host = socket.gethostname().split(".")[0]
        reply = await self._machines()
        self.assertEqual(
            [(row["name"], row["label"]) for row in reply["machines"]],
            [(host, host), ("127.0.0.1", host), ("box", "box"), ("dead", "dead")],
        )
        # The host name of the last answered ping serves while the
        # machine is down.  Refresh pings although the wall clock stepped
        # back since, which leaves the cached ping an hour in the future.
        self.remote.stop()
        _step_wall_clock_back(3600.0)
        down = await self._machines(refresh=True)
        rows = {row["name"]: row for row in down["machines"]}
        self.assertEqual(rows["127.0.0.1"]["status"], "unreachable")
        self.assertEqual(rows["127.0.0.1"]["label"], host)
        self.assertEqual(rows["box"]["label"], "box")
        down_at = sidebar_panels._machines_pinged_at
        # The label is as fresh as the daemon's knowledge, not as the
        # cached ping: a host name learnt meanwhile (a history fetch)
        # shows on the cached report.
        registered = next(m for m in mach.load_machines() if m.name == "127.0.0.1")
        mach.note_host(registered, "renamed-host")
        cached = await self._machines()
        self.assertEqual(sidebar_panels._machines_pinged_at, down_at, "the same ping")
        rows = {row["name"]: row for row in cached["machines"]}
        self.assertEqual(rows["127.0.0.1"]["label"], "renamed-host")

    async def test_a_refresh_asked_for_during_a_ping_pings_again(self) -> None:
        """A report asked for with ``refresh`` holds a ping made after it was asked for.

        The cached ping was dated when it ended.  A refresh asked for
        while an older report was still at work, its machines heard
        already, found a ping newer than itself and returned what that
        report had heard: a machine stopped in between was reachable
        (``test_machine_brand`` in a loaded run).
        """
        await asyncio.to_thread(mach.add_and_introduce, "box", self.remote.url, "pw-remote")
        _forget_machine_pings()
        report = sidebar_panels.machines_report
        with Pause(sidebar_panels._resolve_ip.__code__, lambda _entered: True) as heard:
            first = asyncio.create_task(asyncio.to_thread(report, "127.0.0.1", 1))
            self.assertTrue(await asyncio.to_thread(heard.paused.wait, 30))
            await asyncio.to_thread(self.remote.stop)
            second = asyncio.create_task(asyncio.to_thread(report, "127.0.0.1", 1, True))
            await asyncio.sleep(0.5)  # asked for, and waiting for the first report
            heard.release()
        reports = await asyncio.gather(first, second)
        heard_as = [next(row["status"] for row in rows if row["name"] == "box") for rows in reports]
        self.assertEqual(heard_as, ["reachable", "unreachable"])

    async def _act(self, cmd: dict[str, Any]) -> dict[str, Any]:
        """Send the ``machineAction`` *cmd* and return its reply.

        The reply is the ``machines`` message that carries the action.
        The daemon also sends the list unasked, with an empty
        ``action``, when it sees ``machines.json`` changed, after its
        own ``add`` and ``remove`` too (:meth:`_registry_pushes_settled`):
        such a push may come before the reply, and is not it.
        """
        self.writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await self.writer.drain()
        while True:
            reply = await self._next_pushed("machines", 90.0)
            if reply["action"] == cmd["action"]:
                return reply

    async def test_machine_action_adds_after_a_handshake_and_removes(self) -> None:
        """A wrong password is refused and registers nothing; add and remove send the list."""
        refused = await self._act(
            {
                "type": "machineAction", "action": "add", "name": "box",
                "address": self.remote.url, "machinePassword": "wrong",
            },
        )
        self.assertNotEqual(refused["error"], "")
        self.assertEqual([row["name"] for row in refused["machines"]][1:], [])
        self.assertEqual(mach.load_machines(), [])
        added = await self._act(
            {
                "type": "machineAction", "action": "add", "name": "",
                "address": self.remote.url, "machinePassword": "pw-remote",
            },
        )
        self.assertEqual((added["action"], added["error"]), ("add", ""))
        names = [row["name"] for row in added["machines"]]
        self.assertEqual(names[1:], ["127.0.0.1"], "an empty name defaults to the host")
        self.assertEqual(added["machines"][1]["status"], "reachable")
        # The reply says what the add did: where the machine is dialled and
        # the fingerprint of the key it answered with (the row's, too).
        fingerprint = _fingerprint(self.remote)
        self.assertEqual(
            added["info"], f"Added 127.0.0.1: dialled at {self.remote.url}, key {fingerprint}.",
        )
        self.assertEqual(added["machines"][1]["fingerprint"], fingerprint)
        self.assertNotIn("info", refused)
        # An action the panel does not know is refused and changes
        # nothing: the machine it names stays registered as it was.
        registered = mach.load_machines()
        bogus = await self._act(
            {"type": "machineAction", "action": "shrink", "name": "127.0.0.1"},
        )
        self.assertEqual(bogus["error"], "unknown action 'shrink'")
        self.assertEqual(bogus["name"], "127.0.0.1")
        self.assertNotIn("info", bogus)
        self.assertEqual([row["name"] for row in bogus["machines"]], names)
        self.assertEqual(mach.load_machines(), registered)
        # A name the registry refuses says why and changes nothing; the
        # machine's own name is no change, and no page is told of one.
        rename = {"type": "machineAction", "action": "rename", "name": "127.0.0.1"}
        for new_name, why in (("not a name", "Invalid machine name"), (names[0], "this machine")):
            unnamed = await self._act({**rename, "newName": new_name})
            self.assertIn(why, unnamed["error"])
            self.assertNotIn("info", unnamed)
        unchanged = await self._act({**rename, "newName": " 127.0.0.1 "})
        self.assertEqual((unchanged["error"], mach.load_machines()), ("", registered))
        self.assertNotIn("info", unchanged)
        # A new name is answered with both; nothing here is bound to the
        # machine, picked for it or recorded for it, and nothing else is sent.
        renamed = await self._act({**rename, "newName": "lab"})
        self.assertEqual((renamed["error"], renamed["info"]), ("", "127.0.0.1 is now called lab."))
        self.assertEqual([row["name"] for row in renamed["machines"]], [names[0], "lab"])
        removed = await self._act({"type": "machineAction", "action": "remove", "name": "lab"})
        self.assertEqual(removed["error"], "")
        self.assertNotIn("info", removed)
        self.assertEqual(len(removed["machines"]), 1)
        self.assertEqual(mach.load_machines(), [])
        missing = await self._act(
            {"type": "machineAction", "action": "remove", "name": "127.0.0.1"},
        )
        self.assertEqual(missing["error"], "no machine named '127.0.0.1'")
        # A malformed address (a port that is no number) is refused with
        # a reply too, not swallowed by the transport.
        malformed = await self._act(
            {
                "type": "machineAction", "action": "add", "name": "bad",
                "address": "https://127.0.0.1:abc", "machinePassword": "x",
            },
        )
        self.assertIn("is not a machine address", malformed["error"])
        self.assertEqual(mach.load_machines(), [])
        # A machine that does not answer cannot be told that it was removed
        # and keeps this machine registered: the reply says what is left to do.
        await self._act(
            {
                "type": "machineAction", "action": "add", "name": "box",
                "address": self.remote.url, "machinePassword": "pw-remote",
            },
        )
        await asyncio.to_thread(self.remote.stop)
        untold = await self._act({"type": "machineAction", "action": "remove", "name": "box"})
        self.assertEqual((untold["error"], mach.load_machines()), ("", []))
        self.assertRegex(
            untold["info"],
            r"^Removed machine 'box' from this machine only\. It could not be told \(.+\), so it "
            r"still has this machine registered: remove this machine there as well\.$",
        )

    async def _sent_until(self, field: str, value: Any = None) -> list[dict[str, Any]]:
        """Return what the daemon sends up to the first message with *field* (*value*, if given)."""
        sent: list[dict[str, Any]] = []
        async with asyncio.timeout(30.0):
            while True:
                line = await self.reader.readline()
                assert line, "local connection closed"
                sent.append(json.loads(line.decode("utf-8")))
                if field in sent[-1] and value in (None, sent[-1][field]):
                    return sent

    def _assert_followed_once(self, sent: list[dict[str, Any]], name: str, new_name: str) -> None:
        """Check that *sent* heads new chats to *new_name* and tells of that one rename only."""
        self.assertIn(
            ("machineChanged", new_name), [(msg["type"], msg.get("machine")) for msg in sent],
        )
        self.assertEqual(
            [msg["renamed"] for msg in sent if "renamed" in msg],
            [{"name": name, "newName": new_name}],
        )

    async def test_the_rename_of_a_machine_known_by_no_key_is_followed(self) -> None:
        """What is filed under the name follows the rename of an entry without a key, one time.

        The daemon knows a machine by its key, and an entry an older
        version wrote, which has none until the machine is reached, by
        its address.  Whoever renames it, the machine new chats are
        headed to follows and every page is told once: the command
        while a report's pings hold it up after its write (the registry
        watch sees the rename first), another process (a ``/machine
        rename`` task, the CLI), and the command on its own.  So does
        the rename by another process that also reaches the machine
        for the first time before this daemon looks again: the entry
        has its key by then, and is the one at the address still.
        A machine picked while a rename is being followed stays picked:
        the follow is held (a :class:`Pause` hook) where it heads new
        chats to the new name, and goes on once the page has picked.
        So does one picked by another process (a second daemon on the
        same ``config.json``) once this daemon has read the file: the
        follow is held again, as it goes to write.
        """
        silent = mach.Machine("old", url=f"https://127.0.0.1:{find_free_port()}")
        await asyncio.to_thread(mach.save_machines, [silent])
        await self._registry_pushes_settled()
        self.addCleanup(save_config, {"last_machine": ""})
        await self._ask({"type": "setMachine", "machine": "old"}, "machineChanged")
        rename = {"type": "machineAction", "action": "rename", "name": "old", "newName": "new"}
        # The lock a report holds while it pings: the command waits for
        # it once the registry is written.
        with sidebar_panels._machines_lock:
            self.writer.write(json.dumps(rename).encode("utf-8") + b"\n")
            await self.writer.drain()
            sent = await self._sent_until("renamed")
        sent += await self._sent_until("action", "rename")
        self.assertEqual((sent[-1]["error"], sent[-1]["info"]), ("", "old is now called new."))
        self._assert_followed_once(sent, "old", "new")

        await asyncio.to_thread(mach.rename_machine, "new", "newer")
        self._assert_followed_once(await self._sent_until("renamed"), "new", "newer")

        again = {**rename, "name": "newer", "newName": "last"}
        self.writer.write(json.dumps(again).encode("utf-8") + b"\n")
        await self.writer.drain()
        sent = await self._sent_until("action", "rename")
        self.assertEqual((sent[-1]["error"], sent[-1]["info"]), ("", "newer is now called last."))
        self._assert_followed_once(sent, "newer", "last")

        enrolled = mach.Machine("enrolled", url=silent.url, key=_UNHEARD_KEY)
        await asyncio.to_thread(mach.save_machines, [enrolled])
        self._assert_followed_once(await self._sent_until("renamed"), "last", "enrolled")

        set_machine = self.server._agent_server._cmd_set_machine.__code__
        with Pause(set_machine, lambda local: local["cmd"]["machine"] == "moved") as follow:
            await asyncio.to_thread(mach.rename_machine, "enrolled", "moved")
            self.assertTrue(await asyncio.to_thread(follow.paused.wait, 30))
            picked = await self._ask({"type": "setMachine", "machine": "picked"}, "machineChanged")
            self.assertEqual(picked["machine"], "picked")
            follow.release()
            sent = await self._sent_until("renamed")
        self.assertNotIn("machineChanged", [msg["type"] for msg in sent])
        self.assertEqual(load_config()["last_machine"], "picked")

        await self._ask({"type": "setMachine", "machine": "moved"}, "machineChanged")
        elsewhere = [sys.executable, "-c", _PICK_ELSEWHERE]
        with Pause(locked_call.__code__, _writes_the_config) as write:
            await asyncio.to_thread(mach.rename_machine, "moved", "again")
            self.assertTrue(await asyncio.to_thread(write.paused.wait, 30))
            await asyncio.to_thread(subprocess.run, elsewhere, check=True, timeout=60)
            write.release()
            sent = await self._sent_until("renamed")
        self.assertNotIn("machineChanged", [msg["type"] for msg in sent])
        self.assertEqual(load_config()["last_machine"], "elsewhere")

    async def test_cron_action_edits_the_stored_job_and_reports_errors(self) -> None:
        """Pause, resume, update, run now and remove answer with the fresh list."""
        cron_agent.save_jobs([{
            "id": "j1", "name": "Nightly", "schedule": "every 1d", "command": "echo night",
            "enabled": True, "next_run_at": time.time() + 3600,
        }])

        async def act(**fields: Any) -> dict[str, Any]:
            return await self._ask({"type": "cronAction", "jobId": "j1", **fields}, "cronJobs")

        paused = await act(action="pause")
        self.assertEqual((paused["action"], paused["error"]), ("pause", ""))
        self.assertEqual(paused["jobs"][0]["enabled"], False)
        # A command without a generation is answered with 0 (the page
        # then matches the reply to its save by action and job).
        self.assertEqual(paused["generation"], 0)
        resumed = await act(action="resume")
        self.assertEqual(resumed["jobs"][0]["enabled"], True)
        # The page stamps each save with a generation and matches the
        # reply on it: the reply echoes the one it was asked with,
        # whether the save went through or was refused.
        updated = await act(
            action="update", name="Morning", schedule="every 2h", what="echo morning",
            generation=7,
        )
        self.assertEqual(updated["error"], "")
        self.assertEqual(updated["generation"], 7)
        row = updated["jobs"][0]
        self.assertEqual(
            (row["name"], row["schedule"], row["what"]), ("Morning", "every 2h", "echo morning"),
        )
        refused = await act(
            action="update", name="Morning", schedule="whenever", what="x", generation=8,
        )
        self.assertTrue(refused["error"].startswith("Unsupported schedule 'whenever':"))
        self.assertEqual(refused["generation"], 8)
        self.assertEqual(refused["jobs"][0]["schedule"], "every 2h")
        ran = await act(action="run_now")
        self.assertEqual(ran["error"], "")
        for _ in range(200):
            if "j1" not in cron_agent.running_job_ids():
                break
            await asyncio.sleep(0.05)
        self.assertEqual(cron_agent.load_jobs()[0]["last_summary"], "morning")
        removed = await act(action="remove")
        self.assertEqual(removed["error"], "")
        self.assertEqual(removed["jobs"], [])
        missing = await act(action="pause")
        self.assertEqual(missing["error"], "no job with id 'j1'")
        self.assertEqual(missing["jobs"], [])
        # The header's + form: `create` needs no jobId and carries the
        # kind; the reply lists the new job (an error leaves the list).
        created = await act(
            action="create", jobId="", name="Night", schedule="every 1d",
            what="echo night", kind="command", generation=9,
        )
        self.assertEqual(created["error"], "")
        self.assertEqual(created["generation"], 9)
        (row,) = created["jobs"]
        self.assertEqual(
            (row["name"], row["schedule"], row["kind"], row["what"]),
            ("Night", "every 1d", "command", "echo night"),
        )
        refused = await act(
            action="create", name="Night", schedule="every 1d", what="echo night",
            kind="command",
        )
        self.assertTrue(refused["error"].startswith("duplicate: job "), refused["error"])
        self.assertEqual(len(refused["jobs"]), 1)
