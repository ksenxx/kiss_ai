# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Playwright's sync API under a deadline, for the tests that drive a browser.

``sync_playwright()`` starts its driver, a ``node`` process, and waits
for the driver's first message without a deadline; every call made in
the session waits for the driver's answer, and leaving waits for the
driver to end, again without one.  :class:`BoundedPlaywright` gives the
start, the use made of the session and the end a deadline each: a
driver that is late is killed with all under it, and its output is
read no further, which ends the wait the way Playwright ends it when
its driver dies.  What the driver started may outlive it and keep its
output open: that is killed too, and holds no wait either way.

A signal whose handler raises in the thread while it waits (the
timeout of a test, an interrupt) would end neither: Playwright's
event loop stays open with its tasks pending, and the driver runs on,
on its pipes; raised in the instant asyncio starts the driver's
process, it leaves what is half made, with no name yet that anybody
could end it by.  So the owner holds the signals while Playwright
starts or ends: when one comes the driver is killed at once, which
ends the wait, and the handlers run when the wait is over and the
session is wound up.  Whichever way a session goes, nothing of it is
left, and :func:`leftovers` says so.

Playwright has no public name for its event loop or for its driver:
both are read from the attributes its context manager keeps them in.
"""

from __future__ import annotations

import asyncio
import os
import signal
import threading
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from types import FrameType
from typing import Any

import psutil
from playwright.sync_api import Playwright, sync_playwright
from playwright.sync_api._context_manager import PlaywrightContextManager

SECONDS = 60.0
"""How long a driver has to start, and again to end, unless an owner is given another time."""

USE_SECONDS = 600.0
"""How long a session may be used, from its start to its end, unless an owner says otherwise."""


def driver_of(manager: PlaywrightContextManager) -> asyncio.subprocess.Process | None:
    """The driver process of *manager*, or ``None`` as long as it has started none."""
    with suppress(AttributeError):  # the connection is made on entry, its process as it connects
        transport: Any = manager._connection._transport
        driver: asyncio.subprocess.Process = transport._proc
        return driver
    return None


def _writes_to(pid: int, pipe: str) -> bool:
    """Whether the process *pid* has the pipe that ``/proc`` names *pipe* open for writing."""
    with suppress(OSError):  # the process of somebody else, or one that ended meanwhile
        for fd in os.listdir(f"/proc/{pid}/fd"):
            with suppress(OSError, IndexError, ValueError):  # closed meanwhile
                if os.readlink(f"/proc/{pid}/fd/{fd}") == pipe:
                    flags = Path(f"/proc/{pid}/fdinfo/{fd}").read_text().split("flags:")[1]
                    if int(flags.split()[0], 8) & os.O_ACCMODE != os.O_RDONLY:
                        return True
    return False


def _heirs(driver: Any) -> list[psutil.Process]:
    """The processes that can write to the output of *driver*: it, and who inherited that from it.

    One of them that outlives the driver is under nothing it could be
    found by, and whoever reads the output to its end waits for it.
    ``/proc`` tells who they are; without one, nobody is named.  This
    process holds the reading end alone, as does a fork of it.
    """
    with suppress(AttributeError, OSError, ValueError):  # no output (any more), or no /proc
        end = driver._transport.get_pipe_transport(1).get_extra_info("pipe")
        pipe = os.readlink(f"/proc/self/fd/{end.fileno()}")
        return [proc for proc in psutil.process_iter() if _writes_to(proc.pid, pipe)]
    return []


def _kill(driver: asyncio.subprocess.Process) -> None:
    """Kill *driver*, all under it, and whoever else can still write to its output.

    The first two unless its event loop has waited for it already:
    until then its pid is its own, running or not.  None is waited for
    here: the driver is a child that the event loop of its manager
    waits for, and the others are no children of this process.
    """
    doomed = _heirs(driver)
    if driver.returncode is None:
        with suppress(psutil.NoSuchProcess):  # one that ends meanwhile
            root = psutil.Process(driver.pid)
            doomed += [*root.children(recursive=True), root]
    for proc in doomed:
        with suppress(psutil.NoSuchProcess):
            proc.kill()


def _close_output(driver: Any) -> None:
    """Read no more of the output of *driver*, whoever holds its other end; in its event loop."""
    output = driver._transport.get_pipe_transport(1)
    if output is not None:
        output.close()


def _cut_off(manager: PlaywrightContextManager, driver: asyncio.subprocess.Process) -> None:
    """Kill *driver* with all of it and close its output, which ends a wait of *manager* for it."""
    _kill(driver)
    with suppress(RuntimeError):  # the event loop is closed: nobody waits any more
        manager._loop.call_soon_threadsafe(_close_output, driver)


class _Held:
    """The signals that come while Playwright starts or ends, held: handled once that is over.

    A handler may raise at any instruction of the main thread, also
    in the midst of what asyncio does for Playwright, and nobody could
    end from outside what is half made then.  ``came`` is set by a
    signal that is held, and by whoever wants its waiter woken.
    """

    def __init__(self) -> None:
        """Hold nothing yet."""
        self.came = threading.Event()
        self.signals: list[tuple[int, FrameType | None]] = []
        self.handlers: dict[int, Any] = {}

    def _hold(self, number: int, frame: FrameType | None) -> None:
        """Keep the signal *number* for later, and say that one came."""
        self.signals.append((number, frame))
        self.came.set()

    def __enter__(self) -> _Held:
        """Hold each signal that Python handles; ``ValueError`` off the main thread."""
        for number in signal.valid_signals():
            if callable(signal.getsignal(number)):
                self.handlers[number] = signal.signal(number, self._hold)
        return self

    def __exit__(self, *_exc_info: object) -> None:
        """Give the signals their handlers back, and run them for the signals held."""
        for number, handler in self.handlers.items():
            signal.signal(number, handler)
        for number, frame in self.signals:
            self.handlers[number](number, frame)


class _Watch:
    """A thread that cuts the driver of a session off once its time is up or a signal has come.

    One watches each stretch of a session: its start, its use, its end.
    """

    def __init__(
        self, manager: PlaywrightContextManager, seconds: float, came: threading.Event
    ) -> None:
        """Watch from now: the driver of *manager* has *seconds*, or until *came* is set."""
        self.late = False
        self._over = threading.Event()
        self._came = came
        self._thread = threading.Thread(target=self._run, args=(manager, seconds), daemon=True)
        self._thread.start()

    def _run(self, manager: PlaywrightContextManager, seconds: float) -> None:
        """Cut the driver off unless the watch ended by then; one not started yet, once it is."""
        in_time = self._came.wait(seconds)
        while not self._over.is_set():
            driver = driver_of(manager)
            if driver is not None:
                self.late = not in_time
                _cut_off(manager, driver)
                return
            self._over.wait(0.01)

    def end(self) -> bool:
        """End the watch; whether it cut the driver off because its time was up.

        Its thread has a cut-off left to do at most, which waits for
        nobody: ``TimeoutError`` should it not end all the same (no
        test makes ``/proc`` hang, the one way there).
        """
        self._over.set()
        self._came.set()
        self._thread.join(SECONDS)
        if self._thread.is_alive():
            raise TimeoutError(f"the watch of Playwright's driver took over {SECONDS:g} s to end")
        return self.late


def _within[T](
    seconds: float, what: str, manager: PlaywrightContextManager, step: Callable[[], T]
) -> T:
    """Run *step*, in which *manager* waits for its driver to *what*, for at most *seconds*.

    A driver that takes longer is cut off, which ends *step*:
    ``TimeoutError`` then, whatever *step* returned or raised.  A
    signal that comes meanwhile has the driver cut off too, and is
    handled when *step* has ended.
    """
    held = _Held()
    with held:
        watch = _Watch(manager, seconds, held.came)
        try:
            return step()
        finally:
            if watch.end():
                raise TimeoutError(f"Playwright's driver took over {seconds:g} s to {what}")


def _other_tasks() -> set[asyncio.Task[Any]]:
    """The tasks of the running event loop that have not ended, but for the one that asks."""
    return asyncio.all_tasks() - {asyncio.current_task()}


async def _wind_up(manager: PlaywrightContextManager, seconds: float) -> None:
    """End the tasks of the running event loop, then the driver of *manager* and its pipes.

    A task is cancelled until it ends: Playwright answers the first
    cancellation of a call by asking its driver to abort the call, and
    waits for the driver's word on that.  The driver's transport closes
    by itself once the driver is waited for and its pipes are closed:
    both are closed from here, the output unread, and ``communicate``
    waits for the driver.
    """
    async with asyncio.timeout(seconds):
        while tasks := _other_tasks():
            for task in tasks:
                task.cancel()
            await asyncio.wait(tasks, timeout=0.05)
        driver = driver_of(manager)
        if driver is None:
            # It could not be started, and nobody has asked Playwright's future why.  A start
            # cut before it got to its driver has no reason, and at first not the future.
            with suppress(AttributeError, asyncio.InvalidStateError):
                manager._connection._transport.on_error_future.exception()
        else:
            assert driver.stdin is not None
            _kill(driver)
            _close_output(driver)
            driver.stdin.close()
            await driver.communicate()
            with suppress(ConnectionError):  # how a pipe whose reader is gone is closed
                await driver.stdin.wait_closed()


def _close(manager: PlaywrightContextManager, seconds: float) -> None:
    """End the session of *manager*, however far it has got.

    One that was entered is left as Playwright leaves it, its driver
    given *seconds* to end.  One whose start or end was cut short,
    with Playwright's event loop no longer run by anybody, is wound up
    from here, signals held.  One whose start failed has been closed
    by Playwright, and one that found an event loop running in its
    thread has refused to start: nothing to do for either.
    """
    if not manager._own_loop:
        return
    loop = manager._loop
    try:
        if loop.is_running():
            _within(seconds, "end", manager, manager.__exit__)
    finally:
        if not (loop.is_closed() or loop.is_running()):
            with _Held():
                try:
                    loop.run_until_complete(_wind_up(manager, seconds))
                finally:
                    loop.close()


class BoundedPlaywright:
    """``sync_playwright()`` with a deadline on its start, its use and its end, leaving nothing.

    Used as ``sync_playwright()`` is, ``with BoundedPlaywright() as
    playwright``, in the main thread: the signals are held there.
    ``manager`` is Playwright's own context manager, for
    :func:`leftovers` and :func:`driver_of`.
    """

    def __init__(self, seconds: float = SECONDS, use: float = USE_SECONDS) -> None:
        """Make an owner whose driver has *seconds* to start, *use* to be used, *seconds* to end."""
        self.manager = sync_playwright()
        self.seconds = seconds
        self.use = use

    def __enter__(self) -> Playwright:
        """Start Playwright; ``TimeoutError`` when its driver does not start in time.

        From then on the driver is cut off once the session has been
        used for too long: the call that waits for it fails then, as
        does every later one.
        """
        try:
            playwright = _within(self.seconds, "start", self.manager, self.manager.__enter__)
        except BaseException:
            _close(self.manager, self.seconds)
            raise
        self._used = _Watch(self.manager, self.use, threading.Event())
        return playwright

    def __exit__(self, *_exc_info: object) -> None:
        """Stop Playwright; ``TimeoutError`` when it was used for too long or ends too late."""
        late = self._used.end()
        _close(self.manager, self.seconds)
        if late:
            raise TimeoutError(f"Playwright's driver was used for over {self.use:g} s")


def leftovers(manager: PlaywrightContextManager) -> list[str]:
    """What the session of *manager* has left open or running, in words; nothing once it is over.

    Each entry is something Python warns about when it is collected
    as garbage: an open event loop, a pending task, a driver nobody
    has waited for (it may still run), its open transport or pipes.
    """
    found = []
    if manager._own_loop:
        if not manager._loop.is_closed():
            found.append("its event loop is open")
        pending = asyncio.all_tasks(manager._loop)
        found += [f"its task {task.get_name()} is pending" for task in pending]
    driver: Any = driver_of(manager)
    if driver is not None:
        if driver.returncode is None:
            found.append(f"its driver {driver.pid} was not waited for")
        transport = driver._transport
        if not transport.is_closing():
            found.append("the transport of its driver is open")
        for fd, name in ((0, "input"), (1, "output")):
            if not transport.get_pipe_transport(fd).get_extra_info("pipe").closed:
                found.append(f"the pipe of its driver's {name} is open")
    return found
