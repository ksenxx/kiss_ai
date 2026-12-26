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
  refused) and removes machines, answering with the fresh list; the
  reply to an ``add`` that worked says what it did (``info``). A rename
  from an older page or an unknown action is refused and changes nothing.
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
import sys
import tempfile
import time
from pathlib import Path
from types import FrameType
from typing import Any
from unittest import IsolatedAsyncioTestCase

import pytest

from kiss.agents.sorcar import cron_agent, machine_channel
from kiss.agents.sorcar import machines as mach
from kiss.server import sidebar_panels
from kiss.server.web_server import (
    MACHINES_LISTING_GRACE_SECONDS,
    MACHINES_REGISTRY_POLL_SECONDS,
    RemoteAccessServer,
)
from kiss.tests.conftest import refused_port
from kiss.tests.local_ws import _generate_self_signed_cert, open_local_connection
from kiss.tests.remote_daemon import RemoteDaemon, start_remote_daemon
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_sidebar_panels import _step_wall_clock_back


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


def _status_of_box(rows: list[dict[str, Any]]) -> str:
    """Return the status that the report *rows* has for the machine ``box``."""
    return next(str(row["status"]) for row in rows if row["name"] == "box")


def _forget_machine_pings() -> None:
    """Drop the cached machine pings (and host names) so the next report pings anew."""
    with sidebar_panels._machines_lock:
        sidebar_panels._machines_pinged_at = -math.inf
        sidebar_panels._machines_cache = []
        mach._hosts.clear()


def _reports_asked() -> int:
    """Count the threads inside ``machines_report`` that have dated their request.

    A report past its ``requested_at`` while another holds the lock is
    queued on that lock: what the tests wait for instead of a sleep.
    """
    code = sidebar_panels.machines_report.__code__
    asked = 0
    for frame in sys._current_frames().values():
        caller: FrameType | None = frame
        while caller is not None and caller.f_code is not code:
            caller = caller.f_back
        if caller is not None and "requested_at" in caller.f_locals:
            asked += 1
    return asked


async def _until_registry_pushes_end() -> None:
    """Wait until no pinged registry push of the daemon's watch runs; fail after 60 seconds.

    The watch sends the registry unpinged first when its pings outlast
    ``MACHINES_LISTING_GRACE_SECONDS``: the pinged list follows it.  A
    push still running at the deadline fails the test (``TimeoutError``)
    instead of letting its late list pass for silence.
    """
    code = RemoteAccessServer._push_changed_registry.__code__
    pushes = [
        task for task in asyncio.all_tasks()
        if getattr(task.get_coro(), "cr_code", None) is code
    ]
    if pushes:
        async with asyncio.timeout(60):
            await asyncio.wait(pushes)


async def _until_reports_asked(count: int) -> None:
    """Wait, 30 seconds at most, until *count* reports have dated their request."""
    async with asyncio.timeout(30):
        while _reports_asked() < count:
            await asyncio.sleep(0.01)


class TestMachinesAndCronActions(IsolatedAsyncioTestCase):
    """One local daemon, one remote daemon, one registry, one cron store."""

    async def asyncSetUp(self) -> None:
        # Cleanups, each registered as its resource starts, not asyncTearDown:
        # unittest skips the tear-down when the set-up fails.  They run
        # last-registered first: the registry is emptied before the pings
        # are forgotten, as the tear-down did.
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        # Past the raw generations some tests send themselves.
        self.generation = 100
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
            host="127.0.0.1", port=0, certfile=str(certfile),
            keyfile=str(keyfile), url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
        )
        # Registered before the start: one that fails part-way is stopped too.
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()
        self.reader, self.writer = await open_local_connection(self.server)
        self.addCleanup(self.writer.close)

    async def _receive(self, fields: dict[str, Any], timeout: float) -> dict[str, Any]:
        """Return the next message that carries every item of *fields*.

        *timeout* bounds the whole wait, however many other frames come
        meanwhile: on expiry ``TimeoutError`` names the last of them.  A
        closed connection fails the test at once.
        """
        last: dict[str, Any] | None = None
        try:
            async with asyncio.timeout(timeout):
                while True:
                    line = await self.reader.readline()
                    assert line, "local connection closed"
                    msg: dict[str, Any] = json.loads(line.decode("utf-8"))
                    if fields.items() <= msg.items():
                        return msg
                    last = msg
        except TimeoutError:
            raise TimeoutError(
                f"no message with {fields} within {timeout}s; last other frame: {last}",
            ) from None

    async def _ask(self, cmd: dict[str, Any], reply_type: str, **match: Any) -> dict[str, Any]:
        """Send *cmd* and return the first *reply_type* message carrying *match*."""
        self.writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await self.writer.drain()
        return await self._receive({"type": reply_type, **match}, 90.0)

    async def _machines(self, **fields: Any) -> dict[str, Any]:
        """Ask for the list of machines and return the reply to this request.

        Each request carries a generation of its own, which its reply
        echoes: a list pushed unasked carries none, so it is never taken
        for the answer.
        """
        self.generation += 1
        cmd = {"type": "getMachines", "generation": self.generation, **fields}
        return await self._ask(cmd, "machines", generation=self.generation)

    async def _registry_pushes_settled(self) -> dict[str, Any]:
        """Read the pushes the test's own writes to ``machines.json`` trigger.

        The daemon polls the registry every ``MACHINES_REGISTRY_POLL_SECONDS``
        and pushes a ``machines`` list, shaped like a ``getMachines``
        reply, at every change it sees; a push computed between two of
        the test's writes would otherwise be read as the reply to the
        listing asked right after them.  Waits for the push that lists
        every registered machine with what its ping said (the daemon
        first lists a machine it is still pinging as ``checking``, when
        the pings take long), and returns it: it follows the last write,
        and no other can come until the registry changes again.
        """
        names = [socket.gethostname().split(".")[0], *(m.name for m in mach.load_machines())]
        deadline = time.monotonic() + MACHINES_REGISTRY_POLL_SECONDS + 30.0
        while True:
            pushed = await self._next_pushed("machines", max(0.0, deadline - time.monotonic()))
            rows = pushed["machines"]
            if [row["name"] for row in rows] == names and all(
                row["status"] != "checking" for row in rows
            ):
                return pushed

    async def test_get_machines_lists_local_then_registered_with_status(self) -> None:
        """The local row leads; a live remote is reachable, dead addresses are not."""
        await asyncio.to_thread(mach.add_and_introduce, "box", self.remote.url, "pw-remote")
        dead_port = self.enterContext(refused_port())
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
        return await self._receive({"type": reply_type}, timeout)

    async def test_a_registry_written_behind_the_daemon_is_pushed_to_every_client(self) -> None:
        """A machine added by another process (a /machine add task, the CLI) is pushed unasked."""
        reply = await self._machines()
        self.assertEqual(len(reply["machines"]), 1, "only the local row to begin with")
        # Another process registers a machine: the daemon notices the
        # rewritten machines.json and sends the fresh list without a
        # getMachines, so each surface's list of machines takes in
        # the newcomer.
        # The first push may be provisional (``checking`` while the ping
        # runs): the settled one says what the ping heard.
        await asyncio.to_thread(mach.add_and_introduce, "box", self.remote.url, "pw-remote")
        pushed = await self._registry_pushes_settled()
        self.assertEqual((pushed["action"], pushed["error"]), ("", ""))
        self.assertEqual([row["name"] for row in pushed["machines"]][1:], ["box"])
        self.assertEqual(pushed["machines"][1]["status"], "reachable")
        # Removal is pushed too.
        await asyncio.to_thread(mach.remove_and_tell, "box")
        gone = await self._registry_pushes_settled()
        self.assertEqual([row["name"] for row in gone["machines"]][1:], [])
        # That list may be the unpinged one: the pinged list follows it.
        # A reply asked once the push has ended comes after all it sent.
        await _until_registry_pushes_end()
        await self._machines()
        # An unchanged registry pushes nothing more: only silence passes,
        # a closed connection fails.
        with self.assertRaises(TimeoutError):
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
            name="late", url=f"https://127.0.0.1:{self.enterContext(refused_port())}",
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
                name="dead", url=f"https://127.0.0.1:{self.enterContext(refused_port())}",
                key=_UNHEARD_KEY,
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

        The cached ping was once dated only when it ended.  A refresh asked for
        while an older report was still at work, its machines heard
        already, found a ping newer than itself and returned what that
        report had heard: a machine stopped in between was reachable
        (``test_machine_brand`` in a loaded run).

        The log names the machine once when it stops answering, with
        the reason its row shows, and once when it answers again: a
        failed ping leaves nothing else to tell later why a machine
        was shown as unreachable.
        """
        await asyncio.to_thread(mach.add_and_introduce, "box", self.remote.url, "pw-remote")
        # The daemon's own ping of the new registry is over before the
        # pause goes in: the ping it holds is the first report's.
        await self._registry_pushes_settled()
        _forget_machine_pings()
        report = sidebar_panels.machines_report
        with self.assertLogs(sidebar_panels.logger, "INFO") as logged:
            with Pause(sidebar_panels._resolve_ip.__code__, lambda _entered: True) as heard:
                first = asyncio.create_task(asyncio.to_thread(report, "127.0.0.1", 1))
                self.assertTrue(await asyncio.to_thread(heard.paused.wait, 30))
                await asyncio.to_thread(self.remote.stop)
                second = asyncio.create_task(asyncio.to_thread(report, "127.0.0.1", 1, True))
                await _until_reports_asked(2)
                heard.release()
            reports = await asyncio.gather(first, second)
            self.assertFalse(heard.expired, "the first report's ping was held past its limit")
            heard_as = [_status_of_box(rows) for rows in reports]
            self.assertEqual(heard_as, ["reachable", "unreachable"])
            # Still away at the next ping: it is not named a second time.
            again = await asyncio.to_thread(report, "127.0.0.1", 1, True)
            self.assertEqual(_status_of_box(again), "unreachable")
            self.remote = await asyncio.to_thread(
                start_remote_daemon, self.remote.home, password="pw-remote", port=self.remote.port,
            )
            self.addCleanup(self.remote.stop)
            deadline = time.monotonic() + 60
            # Its link waits out the back-off of the failed dial first.
            while _status_of_box(await asyncio.to_thread(report, "127.0.0.1", 1, True)) == (
                "unreachable"
            ):
                self.assertLess(time.monotonic(), deadline, "box did not answer again")
                await asyncio.sleep(0.5)
        error = next(row["error"] for row in reports[1] if row["name"] == "box")
        self.assertEqual(
            [(record.levelname, record.getMessage()) for record in logged.records],
            [
                ("WARNING", f"Machine box does not answer its ping: {error}"),
                ("INFO", "Machine box answers its ping again"),
            ],
        )

    async def test_a_report_queued_behind_a_ping_slower_than_the_ttl_shares_it(self) -> None:
        """The cached ping is aged from when it ended: a report that waited for it pings no more."""
        await asyncio.to_thread(mach.add_and_introduce, "box", self.remote.url, "pw-remote")
        # The daemon's push of the new registry (a refresh) would ping again after the first.
        await self._registry_pushes_settled()
        _forget_machine_pings()
        report = sidebar_panels.machines_report
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(sidebar_panels, "MACHINES_STATUS_TTL_SECONDS", 0.5)
            patch.setattr(sidebar_panels, "MACHINES_DOWN_TTL_SECONDS", 0.5)
            with Pause(sidebar_panels._resolve_ip.__code__, lambda _entered: True) as heard:
                first = asyncio.create_task(asyncio.to_thread(report, "127.0.0.1", 1))
                self.assertTrue(await asyncio.to_thread(heard.paused.wait, 30))
                await asyncio.sleep(0.6)  # the round outlasts the TTL
                asked_at = time.monotonic()
                second = asyncio.create_task(asyncio.to_thread(report, "127.0.0.1", 1))
                await _until_reports_asked(2)
                heard.release()
            await asyncio.gather(first, second)
        self.assertFalse(heard.expired, "the first report's ping was held past its limit")
        self.assertLess(sidebar_panels._machines_ping_started_at, asked_at)

    async def _act(self, cmd: dict[str, Any]) -> dict[str, Any]:
        """Send the ``machineAction`` *cmd* and return its reply.

        The reply is the ``machines`` message that carries the action.
        The daemon also sends the list unasked, with an empty
        ``action``, when it sees ``machines.json`` changed, after its
        own ``add`` and ``remove`` too (:meth:`_registry_pushes_settled`):
        such a push may come before the reply, and is not it.
        """
        return await self._ask(cmd, "machines", action=cmd["action"])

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
        # An older page may still ask for a rename. It gets a clear refusal,
        # the original listing, and a working connection to delete from.
        denied = await self._act({
            "type": "machineAction", "action": "rename", "name": "127.0.0.1", "newName": "lab",
        })
        self.assertEqual(denied["error"], "Registered machines cannot be renamed.")
        self.assertNotIn("info", denied)
        self.assertEqual([row["name"] for row in denied["machines"]], names)
        self.assertEqual(mach.load_machines(), registered)
        removed = await self._act(
            {"type": "machineAction", "action": "remove", "name": "127.0.0.1"},
        )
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
