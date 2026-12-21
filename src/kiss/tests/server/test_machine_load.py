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
import threading
import time
from typing import Any

import psutil

from kiss.server import machine_load
from kiss.tests.server.test_remote_tabs import RemoteTabsHarness


class TestMachineLoad(RemoteTabsHarness):
    """``getMachineLoad`` is answered by the machine it names, with what that machine sampled."""

    async def _load(self, machine: str = "", newer_than: float = 0.0) -> dict[str, Any]:
        """Ask *machine* ("": this daemon's) for its load until it has two samples.

        Args:
            machine: The registered machine to ask.
            newer_than: The time the newest sample must be later than.
        """
        cmd = {"type": "getMachineLoad", **({"machine": machine} if machine else {})}
        reply: dict[str, Any] = {}
        for _ in range(120):
            reply = await self._ask(cmd, "machineLoad")
            samples = reply["samples"]
            if len(samples) >= 2 and samples[-1][0] > newer_than:
                return reply
            await asyncio.sleep(0.5)
        raise AssertionError(f"no new sample: {reply}")

    def _check_samples(self, samples: list[list[Any]]) -> None:
        """Every sample is a time and three percentages, a period after the one before it.

        The I/O figure is ``None`` on a machine that lists no disk (both daemons
        run on this one).
        """
        self.assertLessEqual(len(samples), round(machine_load.WINDOW / machine_load.PERIOD))
        disks = machine_load.disk_busy_ms()
        for at, cpu, memory, io in samples:
            self.assertLess(abs(at - time.time()), 2 * machine_load.WINDOW)
            self.assertEqual(io is None, not disks, samples)
            for percent in (cpu, memory, io or 0):
                self.assertTrue(0 <= percent <= 100, samples)
        times = [sample[0] for sample in samples]
        for earlier, later in zip(times, times[1:]):
            # A sleep never ends early; the times are rounded to a tenth.
            self.assertGreaterEqual(later - earlier, machine_load.PERIOD - 0.2)
        self.assertLess(times[-1] - times[-2], 4 * machine_load.PERIOD)

    async def test_a_daemon_samples_its_machine_from_its_start_on(self) -> None:
        reply = await self._load()
        self.assertEqual(
            {key: value for key, value in reply.items() if key != "samples"},
            {"type": "machineLoad", "window": machine_load.WINDOW, "error": ""},
        )
        self._check_samples(reply["samples"])
        # The memory in use is what psutil tells this test, give or take
        # what the tests running beside this one take meanwhile.
        self.assertAlmostEqual(reply["samples"][-1][2], psutil.virtual_memory().percent, delta=10)
        # One sampler, whoever asks and however often it is started: a
        # later reply goes on from this one's samples.
        machine_load.start()
        later = await self._load(newer_than=reply["samples"][-1][0])
        self.assertIn(reply["samples"][-1], later["samples"])
        self._check_samples(later["samples"])
        self.assertEqual([t.name for t in threading.enumerate()].count("machine-load"), 1)

    async def test_a_registered_machine_tells_its_own_load(self) -> None:
        reply = await self._load("box")
        self.assertEqual(
            {key: value for key, value in reply.items() if key != "samples"},
            {"type": "machineLoad", "machine": "box", "window": machine_load.WINDOW, "error": ""},
        )
        self._check_samples(reply["samples"])

        # A machine that is down, and one this daemon does not know, tell none.
        await asyncio.to_thread(self.remote.stop)
        for name in ("box", "nowhere"):
            refused = await self._ask({"type": "getMachineLoad", "machine": name}, "machineLoad")
            self.assertEqual((refused["machine"], refused["samples"]), (name, []))
            self.assertTrue(refused["error"])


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
