# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The tests' reset of the history database's connections, and their view of its event queue.

No product code closes the database for the whole process, so this
reset lives with the tests that need it: they redirect
``persistence._DB_PATH`` to a private database and must not keep a
connection, the event writer or a cache of the previous one.  None
counts one task's queued events either (:func:`queued_events`).  A test
that gives itself a KISS home takes the database with it
(:func:`use_home`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import persistence
from kiss.core.locked import locked_call


def use_home(monkeypatch: pytest.MonkeyPatch, home: Path) -> None:
    """Make *home* the KISS home of the running test, its history database included.

    ``KISS_HOME`` alone moves what is looked up under the home on every
    call (the cron directory, the config).  The history database is
    opened at ``persistence._DB_PATH``, which was fixed when the module
    was imported, so a test of something that keeps rows in it (the cron
    jobs, in the ``cron`` table) points that at the home's ``history.db``
    as well: each thread's next ``_get_db()`` reconnects.  A daemon or a
    ``kiss-cron`` the test starts with that ``KISS_HOME`` opens the same
    file.  Both are undone with the test.

    Args:
        monkeypatch: The test's ``monkeypatch`` fixture.
        home: The directory to use as ``$KISS_HOME``; created when missing
            (the database is opened in it).
    """
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("KISS_HOME", str(home))
    monkeypatch.setattr(persistence, "_DB_PATH", home / "history.db")


def close_db(db: Any = persistence) -> None:
    """Close the calling thread's connection and invalidate cached handles.

    The event writer is drained and stopped first.  The current thread's
    connection, and those of threads that have already exited, are
    closed eagerly.  Bumping the generation counter invalidates every
    live thread's cached connection *lazily*: each is detected as stale
    on that thread's next ``_get_db()`` call and replaced (and closed)
    there.  A dead thread never makes that call, and its handle would
    otherwise keep the database file open (and, on Windows, undeletable)
    until some thread opens a new connection.

    Args:
        db: The persistence module to reset; a test that re-imports the
            module passes its own copy.
    """
    db._stop_event_writer()
    db._close_thread_db()
    locked_call(db._init_tables_lock, _retire_other_threads_conns, db)


def queued_events(task_id: str) -> int:
    """Return how many events of *task_id* the event writer has not taken off its queue yet.

    Args:
        task_id: The ``task_history`` row id the events were queued for.
    """
    # A snapshot in one C call: the writer pops while this counts.
    return sum(1 for item in list(persistence._event_deque) if item[0] == task_id)


def _retire_other_threads_conns(db: Any) -> None:
    """Bump the generation and close dead threads' connections (``_init_tables_lock`` held)."""
    db._bump_db_generation()
    db._prune_dead_thread_conns()
