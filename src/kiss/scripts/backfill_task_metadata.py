"""Backfill ``tags``, ``sea`` and ``chat_summaries`` in an existing ``history.db``.

Usage::

    uv run python -m kiss.scripts.backfill_task_metadata [--db PATH] [--refresh]

Adds the ``tags`` / ``sea`` columns and the ``chat_summaries`` table when
the database predates them (the same ``ALTER TABLE`` / ``CREATE TABLE IF
NOT EXISTS`` migration the daemon runs at start-up), then fills them for
every row that lacks a value with
:func:`kiss.agents.sorcar.task_metadata.backfill_task_metadata`.
``--refresh`` recomputes every task's tags and every chat summary first
(for a classifier change), except the tags the user edited in the Task
Info panel.  Safe to run while the daemon is up: writes are committed in
short batches and wait up to 30 s for a busy database.

The trajectories the tags and SEAs are read from are the events, in the
``events.db`` beside ``history.db``.  The chats nobody used for 30 days
are in the archive beside the two (``history.old.db`` with
``events.old.db``): where it exists the same is done to it, in place and
from its own events, so that a search that goes on into the archive
finds its rows tagged alike.  Nothing is moved between the two.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sqlite3
import sys
import time
from pathlib import Path

from kiss.agents.sorcar.db_files import archive_db_path, connect
from kiss.core.config import machine_home


def _open(database: str) -> sqlite3.Connection:
    """Open a database that is already there, to update it.

    Args:
        database: Path of its history file.

    Returns:
        The connection, with the events file attached and the header
        read: a connection alone opens nothing, and a file that is no
        database would only fail at the first query.

    Raises:
        sqlite3.Error: If there is no such file or it cannot be read as a
            database.
    """
    return connect(f"{Path(database).absolute().as_uri()}?mode=rw", uri=True, timeout=30.0)


def _backfill(database: str, refresh: bool) -> int:
    """Run the backfill on one database and print the counts.

    Args:
        database: Its history file: ``history.db``, or the archive's
            ``history.old.db``.
        refresh: Recompute the derived tags and chat summaries that are
            there instead of filling only the empty ones.

    Returns:
        0 on success, 1 when the database is missing or is not one.
    """
    from kiss.agents.sorcar.persistence import _init_tables
    from kiss.agents.sorcar.task_metadata import backfill_task_metadata

    try:
        conn = _open(database)
    except sqlite3.Error as exc:
        print(f"cannot open {database}: {exc}", file=sys.stderr)
        return 1
    started = time.monotonic()
    with contextlib.closing(conn):
        with conn:
            _init_tables(conn)
            if refresh:
                # Blank the derived tags only: the ones the user edited
                # (``tags_edited``) are the user's, as a typed title is.
                conn.execute(
                    "UPDATE task_history SET tags = '' WHERE COALESCE(tags_edited, 0) = 0"
                )
                # Blank the derived summary only: ``user_summary`` is the
                # title the user typed and nothing can recompute it.
                conn.execute("UPDATE chat_summaries SET summary = ''")
        counts = backfill_task_metadata(conn)
    print(
        f"{database}: tagged {counts['tags']} tasks, inferred the SEA of "
        f"{counts['sea']} sub-agent tasks, summarised {counts['chats']} chats "
        f"in {time.monotonic() - started:.1f}s"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the backfill on the given database, then on its archive, and print the counts.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code: 0 on success, 1 when a database is missing
        or is not one.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument(
        "--db", default=str(machine_home() / "history.db"),
        help="history.db to fill, with the events.db and the archive beside it",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="recompute every task's tags and every chat summary (after a classifier change) "
        "instead of filling only the empty ones; inferred SEAs and the tags the user edited "
        "are kept",
    )
    args = parser.parse_args(argv)
    code = _backfill(args.db, args.refresh)
    archive = archive_db_path(args.db)
    if code == 0 and os.path.exists(archive):
        code = _backfill(archive, args.refresh)
    return code


if __name__ == "__main__":
    sys.exit(main())
