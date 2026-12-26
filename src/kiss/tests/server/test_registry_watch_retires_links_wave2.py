# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: a registry change made by another process retires the daemon's links.

``machines.save_machines`` retires the cached links of every machine
whose entry changed or vanished, but only in the process that writes
the registry.  A ``/machine remove`` run by the ``sorcar`` CLI, in its
own process, left the daemon's authenticated link to the removed
machine up until the daemon exited.  The daemon's registry watcher now
runs the same sweep when it sees ``machines.json`` change.

A real local daemon, a real remote daemon registered as ``box``, and a
real second Python process that rewrites the registry.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import ssl
import subprocess
import sys
import threading
import time
import unittest
from functools import partial
from pathlib import Path

from websockets.asyncio.client import connect

from kiss.agents.sorcar import machine_channel
from kiss.agents.sorcar import machines as mach
from kiss.core import pqc
from kiss.core.utils import unlink_waiting_for_holders
from kiss.server.web_server import MACHINES_REGISTRY_POLL_SECONDS
from kiss.tests.server.pause import LineStep, Pause
from kiss.tests.server.test_remote_machine_settings import RemoteMachineCase

_REWRITE = (
    "from kiss.agents.sorcar import machines as m; "
    "m.save_machines([x for x in m.load_machines() if x.name != {drop!r}])"
)


def _write(path: Path, document: bytes, _local: dict[str, object]) -> bool:
    """Write *document* at *path* and hold no thread: a *matching* of :class:`Pause`."""
    path.write_bytes(document)
    return False


def _end_reads_of(pipe: Path) -> None:
    """End every read that waits on the named pipe *pipe*, whose last writer has closed.

    Linux ends them all as that writer closes.  macOS may end only one: the first
    read to return clears the pipe's end-of-file mark (``fifo_read`` of XNU), and a
    read that had not seen the mark by then waits on, for good.  A writer is opened
    and closed again until its open fails, which it does once no read has the pipe
    open.
    """
    deadline = time.monotonic() + 30
    with contextlib.suppress(OSError):
        while time.monotonic() < deadline:
            os.close(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))
            time.sleep(0.01)


def _box_links() -> list[tuple[str, str, str, str, str]]:
    """The keys of this process's cached links to ``box``."""
    with mach._links_lock:
        return [key for key in mach._links if key[0] == "box"]


class TestRegistryWatchRetiresLinks(RemoteMachineCase):
    """The watcher sweeps the link cache like the registry's writer does."""

    async def _rewrite_in_another_process(self, drop: str) -> None:
        """Save the registry minus machine *drop* from a separate Python process."""
        await asyncio.to_thread(
            subprocess.run,
            [sys.executable, "-c", _REWRITE.format(drop=drop)],
            check=True, env=dict(os.environ), timeout=120,
        )

    async def _box_link_cached(self) -> None:
        reply = await self._ask_box({"type": "getConfig"}, "configData")
        self.assertEqual(reply.get("error", ""), "")
        self.assertTrue(_box_links(), "a forwarded request caches the link to box")

    async def test_a_machine_removed_elsewhere_loses_its_link(self) -> None:
        await self._box_link_cached()
        await self._rewrite_in_another_process(drop="box")
        deadline = time.monotonic() + MACHINES_REGISTRY_POLL_SECONDS + 20
        while _box_links() and time.monotonic() < deadline:
            await asyncio.sleep(0.1)
        self.assertEqual(_box_links(), [])

    async def test_an_unchanged_machine_keeps_its_link(self) -> None:
        await self._box_link_cached()
        kept = _box_links()
        await self._rewrite_in_another_process(drop="nothing-to-drop")
        # The watcher's push follows its sweep.
        pushed = await asyncio.wait_for(
            self._next("machines"), MACHINES_REGISTRY_POLL_SECONDS + 20,
        )
        self.assertIn("box", [row["name"] for row in pushed["machines"]])
        self.assertEqual(_box_links(), kept)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "the registry whose read waits is a FIFO")
    async def test_a_registry_read_that_waits_leaves_the_event_loop_free(self) -> None:
        """The push reads the registry on worker threads, the keys of the machines included.

        On Windows a read of ``machines.json`` waits up to ten seconds
        for its writer.  Here the registry is a named pipe held open
        for writing: a read of it waits until the file is put back,
        which a timer does after five seconds where the read holds the
        event loop this test runs on.
        """
        registry = mach.machines_file()
        document = registry.read_bytes()
        pipe = registry.with_name("machines.pipe")
        os.mkfifo(pipe)
        held = os.open(pipe, os.O_RDWR)
        put = threading.Event()

        def put_back() -> None:
            if put.is_set():
                return
            put.set()
            staged = registry.with_name("machines.staged")
            staged.write_bytes(document)
            os.replace(staged, registry)
            os.close(held)  # the reads that waited end, with nothing read
            _end_reads_of(pipe)
            os.unlink(pipe)

        self.addCleanup(put_back)
        fallback = threading.Timer(5.0, put_back)
        linked = registry.with_name("machines.linked")
        os.link(pipe, linked)  # the pipe keeps its first name: put_back opens it by that
        os.replace(linked, registry)
        fallback.start()
        began = time.monotonic()
        reads = [
            asyncio.ensure_future(self.server._push_changed_registry()),
            asyncio.ensure_future(self.server._drop_unregistered_links()),
        ]
        await asyncio.sleep(0.2)
        beat = time.monotonic() - began
        waiting = [read.done() for read in reads]
        fallback.cancel()
        fallback.join()
        put_back()
        await asyncio.wait_for(asyncio.gather(*reads), 60)
        self.assertLess(beat, 2.0, "a read of the registry held the event loop")
        self.assertEqual(waiting, [False, False], "both wait for their read of the pipe")

    async def test_a_machine_added_while_the_registry_is_read_keeps_its_link(self) -> None:
        """A link admitted after the push read the registry is not judged by that read.

        The push's worker thread has read the registry (held by a
        :class:`Pause` hook as it decodes the first key) when another
        machine is added and opens its link.  The push took the links
        as they were once its read came back, and shut that one out.
        """
        key = pqc.new_sign_key()
        late = mach.Machine(name="late", key=machine_channel.encoded(key.public))
        hello, kem = machine_channel.new_hello("home", key.public)
        pinned = ssl.create_default_context(cafile=str(Path(self.tmpdir) / "cert.pem"))
        pinned.check_hostname = False
        mach.save_machines(mach.load_machines())  # another revision: the push reads it anew
        loop_thread = threading.current_thread()
        decoding = machine_channel.decoded.__code__
        with Pause(decoding, lambda local: threading.current_thread() is not loop_thread) as read:
            push = asyncio.ensure_future(self.server._drop_unregistered_links())
            self.assertTrue(await asyncio.to_thread(read.paused.wait, 30))
            mach.save_machines([*mach.load_machines(), late])
            # One deadline for the whole exchange, inside the hold's own 60 s.
            async with (
                asyncio.timeout(45),
                connect(f"wss://127.0.0.1:{self.server.port}/ws", ssl=pinned) as link,
            ):
                await link.send(json.dumps({"type": "auth", "machine": hello.fields()}))
                session, _ = machine_channel.accept(hello, kem, json.loads(await link.recv()), None)
                channel = session.channel(client=True)
                finish = machine_channel.finish(session, key, role={"link": True})
                await link.send(channel.seal(json.dumps(finish)))
                admitted = json.loads(channel.open(await link.recv()))
                read.release()
                await push
                await link.send(channel.seal(json.dumps({"type": "ping"})))
                answer = json.loads(channel.open(await link.recv()))
                while answer["type"] not in ("pong", "error"):  # a registry push, say
                    answer = json.loads(channel.open(await link.recv()))
        self.assertFalse(read.expired, "the push's read was let go by the hold's own expiry")
        self.assertEqual((admitted["type"], answer["type"]), ("auth_ok", "pong"), answer)

    async def test_a_registry_that_came_and_went_during_a_scan_admits_no_machine(self) -> None:
        """The keys of a registry written and removed again as it is scanned are not kept.

        The scan stamped the missing file, read the registry another
        process had written by then and kept its keys under the stamp
        of no file: with that registry removed again, every later scan
        gave them.  The registry is written before every line of the
        scan in turn (:class:`LineStep`); then it is written as the
        scan begins to read it (a :class:`Pause` hook) and removed
        again before every line in turn.

        Every removal waits for the registry's readers
        (:func:`unlink_waiting_for_holders`): the daemon's registry
        watch reads each registry this test writes, on worker threads,
        and Windows refuses to delete a file while one of them has it
        open.
        """
        registry = mach.machines_file()
        document = registry.read_bytes()
        scan = type(self.server)._machine_keys.__code__
        arrives = Pause(mach.load_machines.__code__, partial(_write, registry, document))
        for gone_again in (False, True):
            step = 0
            while True:
                self.assertTrue(self.server._machine_keys(), "the registry on disk is kept")
                unlink_waiting_for_holders(registry)
                held = LineStep(step, scan)
                with arrives if gone_again else contextlib.nullcontext():
                    scanned = asyncio.ensure_future(
                        asyncio.to_thread(held.run, self.server._machine_keys)
                    )
                    self.assertTrue(await asyncio.to_thread(held.held.wait, 30))
                    if gone_again:
                        unlink_waiting_for_holders(registry)
                    else:
                        registry.write_bytes(document)
                    held.release()
                    await scanned
                unlink_waiting_for_holders(registry)
                self.assertEqual(self.server._machine_keys(), {}, (gone_again, step))
                registry.write_bytes(document)
                if not held.reached:
                    break
                step += 1
