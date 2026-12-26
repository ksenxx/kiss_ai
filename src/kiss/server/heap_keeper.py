# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Keep the collections of the daemon's garbage collector short.

A collection of Python's cyclic collector walks the containers of the
generations it collects while the whole interpreter stands still, 0.2
to 0.4 microseconds apiece; a full one walks every container that is
not frozen.  ``web_server.settle_heap`` freezes what the process holds
before it serves, but a daemon goes on loading for seconds (the model
SDKs, imported by start-up threads; the SEA files of the first page;
the modules of the first task): 340,000 containers a few seconds after
the start, 100 to 180 ms per full collection, each one a hitch in
whatever stream a user watches.

A :class:`HeapKeeper` bounds those walks without ever switching the
collector off:

* **Freeze on growth.**  When a full collection took
  :data:`SLOW_COLLECTION_S` or more, what survived it is frozen on the
  spot (``gc.freeze()`` moves it to the permanent generation in
  constant time).  The collection has just proved every one of those
  objects reachable, so no garbage is frozen, and the next full
  collection walks only what was made since.  The automatic
  collections of all three generations go on as ever.

* **Freeze a transcript.**  The events of a stored transcript, decoded
  with the collector paused (``server._collector_paused``), are all
  alive when the collector comes back, and it walked them three times,
  once per generation, on their way to the oldest.  They are frozen
  instead (:meth:`HeapKeeper.freeze`); their reference counts free
  them when the replay is sent.

* **Sweep.**  A frozen object that dies is freed by its reference
  count like any other, unless it is part of a reference cycle: that
  garbage stays until the frozen heap is collected again
  (:meth:`HeapKeeper.sweep`: ``gc.unfreeze()``, a full collection,
  ``gc.freeze()``).  Neither the number of frozen objects nor the
  memory of the process tells how much it is: the namespace of a SEA
  file that ran a task is one dictionary, which held a quarter of a
  megabyte when it was measured, and a daemon that ran tasks and
  replayed long chats for an hour had gathered 300 MB of garbage in a
  number of objects far below any worth a sweep; memory a sweep frees
  stays with the process and is filled again unseen.  So the keeper
  goes by the clock: from its first freeze on (a daemon's is its
  settlement) it sweeps for good, :data:`SWEEP_EVERY_S` after the
  last sweep at the earliest, in a moment in which the process idles
  or, when there is none, :data:`OVERDUE_S` later; also when nothing
  was frozen since the last sweep, because what that sweep left
  frozen dies later.  A process that freezes nothing is not swept.
  A sweep is the one long stop left (0.3 microseconds per container
  of the process: 0.2 to 0.35 s in a daemon that has run tasks), and
  it does not begin while a transcript is read
  (:data:`collector_switch`).  The watcher looks every
  :data:`POLL_S`, so what cannot be freed at a given time is what
  died frozen in the last :data:`SWEEP_EVERY_S`, :data:`OVERDUE_S`
  and :data:`POLL_S`, and while a transcript was being read at the
  end of them.
"""

from __future__ import annotations

import gc
import threading
import time
from typing import Any

SLOW_COLLECTION_S = 0.004
"""A full collection that took this long has its survivors frozen."""

SWEEP_EVERY_S = 600.0
"""Seconds between two sweeps at least."""

POLL_S = 5.0
"""Seconds between two looks of the watcher."""

IDLE_CPU = 0.05
"""Share of one processor the process may use between two looks and count as idle."""

OVERDUE_S = 300.0
"""Seconds a sweep waits for an idle moment at most."""

collector_switch = threading.Lock()
"""Held to switch the collector off or on again (``server._collector_paused``), and by a
keeper's watcher from its look at the switch to the end of its sweep."""


class HeapKeeper:
    """Freezes what survives a slow full collection; sweeps the frozen heap now and then.

    One per process (the collector is the process's): :func:`installed`
    returns it.  The figures are constructor arguments so that a test
    can make every path happen within a second.
    """

    def __init__(
        self,
        slow_s: float = SLOW_COLLECTION_S,
        sweep_every_s: float = SWEEP_EVERY_S,
        poll_s: float = POLL_S,
        overdue_s: float = OVERDUE_S,
    ) -> None:
        """Set the figures of the policy; nothing changes before :meth:`install`.

        Args:
            slow_s: The duration from which a full collection is slow.
            sweep_every_s: Seconds between two sweeps at least.
            poll_s: Seconds between two looks of the watcher.
            overdue_s: Seconds a sweep waits for an idle moment at most.
        """
        self.slow_s = slow_s
        self.sweep_every_s = sweep_every_s
        self.poll_s = poll_s
        self.overdue_s = overdue_s
        self.freezes = 0
        """Freezes made so far (:meth:`freeze`)."""
        self.sweeps = 0
        """Sweeps run so far."""
        self._sweeping = False

    def install(self) -> HeapKeeper:
        """Start keeping, unless the process has a keeper: watch its collections, and for a sweep.

        The watcher is a daemon thread that sleeps :attr:`poll_s`
        between its looks.  A collector callback may run in any thread
        at any allocation, also inside the ``threading`` module with
        its locks held, so the callback itself starts no thread and
        sets no event: it freezes and counts.

        Returns:
            The keeper of the process: this one, or the one installed before it.
        """
        global _installed
        with _installing:
            if _installed is None:
                gc.callbacks.append(self._after_collection)
                threading.Thread(target=self._watch, name="heap-keeper", daemon=True).start()
                _installed = self
            return _installed

    def freeze(self) -> None:
        """Take every container the process holds now out of the collector's walks.

        Constant time.  Whatever of it is, or becomes, cyclic garbage
        waits for the next sweep.  Nothing is frozen during a sweep,
        which freezes what it leaves: a freeze between its un-freezing
        and its collection would hide the garbage from it.
        """
        if self._sweeping:
            return
        gc.freeze()
        self.freezes += 1

    def _after_collection(self, phase: str, info: dict[str, Any]) -> None:
        """Freeze the survivors of a slow full collection (a ``gc.callbacks`` entry)."""
        if phase == "stop" and info["generation"] == 2 and info["duration"] >= self.slow_s:
            self.freeze()

    def _watch(self) -> None:
        """Sweep the frozen heap now and then, from the first freeze on.

        A sweep is wanted :attr:`sweep_every_s` after the last one,
        the first one not before something was frozen; it runs when
        the process idles, or :attr:`overdue_s` after it was wanted.
        A paused collector (``server._collector_paused``: a stored
        transcript is being read) is not interrupted: the look at the
        switch and the sweep are one step under
        :data:`collector_switch`, which a pause takes to begin.
        """
        spent = time.process_time()
        next_sweep = unwanted = time.monotonic() + self.sweep_every_s
        while True:
            time.sleep(self.poll_s)
            idle = time.process_time() - spent <= IDLE_CPU * self.poll_s
            spent = time.process_time()
            if not self.freezes:
                unwanted = time.monotonic()
                continue
            wanted_for = time.monotonic() - max(next_sweep, unwanted)
            if wanted_for < 0 or not (idle or wanted_for >= self.overdue_s):
                continue
            with collector_switch:
                if gc.isenabled():
                    self.sweep()
                    next_sweep = time.monotonic() + self.sweep_every_s

    def sweep(self) -> int:
        """Collect the garbage among the frozen objects and freeze the survivors again.

        The whole interpreter stands still for the walk over every
        container of the process.  The second collection has nothing
        to walk: it resets the collector's count of long-lived objects,
        by which it decides when a full collection is worth it; left at
        the size of the frozen heap, the next one would wait for a
        quarter of that to pile up.

        Returns:
            The number of unreachable objects the sweep found.
        """
        self._sweeping = True
        try:
            gc.unfreeze()
            freed = gc.collect()
            gc.freeze()
            gc.collect()
        finally:
            self._sweeping = False
        self.sweeps += 1
        return freed


_installed: HeapKeeper | None = None
_installing = threading.Lock()


def installed() -> HeapKeeper | None:
    """Return the keeper of this process, or None when it has none (:meth:`HeapKeeper.install`)."""
    return _installed
