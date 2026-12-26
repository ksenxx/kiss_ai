# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A machine's load (CPU, memory, disk I/O), sampled by its daemon and asked by the Machines pane.

Two real daemons (:class:`RemoteTabsHarness`): this process's and
"box", a second one in its own process.  Each samples its own machine
from its start on (:mod:`kiss.server.machine_load`); the pane asks
with ``getMachineLoad``, stamped ``machine`` for a registered machine,
whose daemon then answers.

Three things this machine cannot be made to do without a test double,
so no test runs them: the sampler giving up where the platform does
not tell its processors' or its memory's figure (psutil raising an
``OSError`` or a ``RuntimeError``, which ends the sampling, drops the
samples and becomes the reply's ``error``), a machine that does not
count the work of its disks or counts it in a way psutil does not read
(psutil raising the same, or a ``ValueError``, from
``disk_io_counters``: no disk is listed and the I/O figure is
``None``, which the checks here allow for), and the macOS and Windows
reading of a disk's busy time (the time its requests took; Linux
counts the busy time itself).
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
from typing import Any

import psutil
import pytest

from kiss.agents.sorcar import machines
from kiss.server import machine_load
from kiss.tests.server.test_remote_tabs import RemoteTabsHarness


class TestMachineLoad(RemoteTabsHarness):
    """``getMachineLoad`` is answered by the machine it names, with what that machine sampled."""

    async def _load(
        self, machine: str = "", before: list[list[Any]] | None = None,
    ) -> dict[str, Any]:
        """Ask *machine* ("": this daemon's) for its load until it has two samples.

        Args:
            machine: The registered machine to ask.
            before: Samples of an earlier reply: the samples must have
                changed since (a sample was taken after it).  The times
                are not compared: the wall clock may be set back.
        """
        cmd = {"type": "getMachineLoad", **({"machine": machine} if machine else {})}
        async with asyncio.timeout(60):  # one deadline for every ask
            while True:
                reply = await self._ask(cmd, "machineLoad")
                samples = reply["samples"]
                if len(samples) >= 2 and samples != before:
                    return reply
                await asyncio.sleep(0.5)

    def _check_samples(self, samples: list[list[Any]]) -> None:
        """Every sample is a time and three percentages; there are no more than a window holds.

        The I/O figure is ``None`` when no disk was listed at the sample
        (a machine without one, or a read that failed then).  How far
        apart the samples are is not checked: a host that was busy or
        asleep, or whose clock was set, spaces them as it does.
        """
        self.assertLessEqual(len(samples), round(machine_load.WINDOW / machine_load.PERIOD))
        for at, cpu, memory, io in samples:
            self.assertIsInstance(at, float)
            for percent in (cpu, memory, io or 0):
                self.assertTrue(0 <= percent <= 100, samples)

    async def test_a_daemon_samples_its_machine_from_its_start_on(self) -> None:
        before = psutil.virtual_memory().percent
        earlier = await self._ask({"type": "getMachineLoad"}, "machineLoad")
        reply = await self._load(before=earlier["samples"])
        after = psutil.virtual_memory().percent
        self.assertEqual(
            {key: value for key, value in reply.items() if key != "samples"},
            {"type": "machineLoad", "window": machine_load.WINDOW, "error": ""},
        )
        self._check_samples(reply["samples"])
        # The memory in use is what psutil told this test before and after
        # the sample was taken, give or take what the tests running beside
        # this one took or freed in between.
        memory = reply["samples"][-1][2]
        self.assertTrue(min(before, after) - 5 <= memory <= max(before, after) + 5, memory)
        # One sampler, whoever asks and however often it is started: a
        # later reply goes on from this one's samples.
        machine_load.start()
        later = await self._load(before=reply["samples"])
        self.assertIn(reply["samples"][-1], later["samples"])
        self._check_samples(later["samples"])
        self.assertEqual([t.name for t in threading.enumerate()].count("machine-load"), 1)

    async def test_a_registered_machine_tells_its_own_load(self) -> None:
        reply = await self._load("box")
        # Stamped with which machine "box" was, for a page to tell a
        # reply of a machine replaced since under the name.
        box = machines.find_machine("box")
        assert box is not None and box.fingerprint()
        self.assertEqual(
            {key: value for key, value in reply.items() if key != "samples"},
            {
                "type": "machineLoad", "machine": "box", "window": machine_load.WINDOW,
                "error": "", "fingerprint": box.fingerprint(), "address": box.address(),
            },
        )
        self._check_samples(reply["samples"])

        # A machine that is down tells none, still stamped; one this
        # daemon does not know tells none and is stamped nothing.
        await asyncio.to_thread(self.remote.stop)
        for name in ("box", "nowhere"):
            refused = await self._ask({"type": "getMachineLoad", "machine": name}, "machineLoad")
            self.assertEqual((refused["machine"], refused["samples"]), (name, []))
            self.assertTrue(refused["error"])
            self.assertEqual("fingerprint" in refused, name == "box")


_STARVED_OF_THREADS = """
import json, resource, threading
from kiss.server import machine_load

soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
resource.setrlimit(resource.RLIMIT_NPROC, (1, hard))
try:
    threading.Thread(target=int).start()
except RuntimeError:
    machine_load.start()
    starved = machine_load.load_reply()
    resource.setrlimit(resource.RLIMIT_NPROC, (soft, hard))
    later = machine_load.load_reply()
    print(json.dumps([starved, later, [thread.name for thread in threading.enumerate()]]))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no limit of threads to lower")
def test_a_machine_without_a_thread_for_the_sampler_says_so_and_asks_again() -> None:
    """The daemon starts all the same, its reply says why no sample comes, and the next starts one.

    The child lowers its own limit of threads (``RLIMIT_NPROC``), so
    that the start of the sampler's thread fails for real; a user whose
    threads the limit does not count (root, macOS) prints nothing.
    """
    done = subprocess.run(
        [sys.executable, "-c", _STARVED_OF_THREADS],
        capture_output=True, text=True, timeout=120, check=True,
    )
    if not done.stdout:
        pytest.skip("this user's threads are not limited")
    starved, later, names = json.loads(done.stdout)
    assert starved["samples"] == [] and "can't start new thread" in starved["error"]
    assert later["error"] == "" and names.count("machine-load") == 1


def test_the_io_figure_is_the_busiest_disk() -> None:
    share = machine_load.busiest_share
    # The share of the time between two readings in which the busiest disk was busy.
    assert share({"a": 100.0, "b": 0.0}, {"a": 400.0, "b": 1500.0}, 3000.0) == 50.0
    # Requests served side by side take more time than went by: no more than all of it.
    assert share({"a": 0.0}, {"a": 9000.0}, 3000.0) == 100.0
    # A disk plugged in between the two readings has been idle.
    assert share({}, {"new": 500.0}, 3000.0) == 0.0
    # A machine that lists no disk has no figure.
    assert share({}, {}, 3000.0) is None
