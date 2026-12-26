# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A sync that started before a clear/rebuild writes nothing into the rebuilt index.

Audit 2026-11-01, C6 F1.  ``evaluate.py --rebuild`` runs ``clear()`` +
``sync()`` while the daemon's own syncs are in flight.  A sync that
snapshotted the old index and only then wrote applied its CAS tokens,
which describe rows of the old build, to the rebuilt one.  ``clear()``
gives the index a fresh ``generation`` and ``_write`` skips a batch read
from another one.  The slow sync's embedder clears the index and rebuilds
just ``a.md`` during its embedding window, which is deterministic: the
snapshot is taken before the first embedding and every write after it.
The slow sync's insert of ``b.md`` would then succeed in the rebuilt index
but for the generation check.
"""

import sqlite3
import sys
import threading
from contextlib import closing
from functools import partial
from pathlib import Path
from types import FrameType

from kiss.core.memoryfield.index import VectorIndex, hashed_embedding
from kiss.core.memoryfield.pages import MemoryDir


def test_sync_started_before_a_rebuild_skips_its_stale_writes(tmp_path: Path) -> None:
    memory = MemoryDir(tmp_path / "memory")
    memory.write("a", "Original version")
    fast = VectorIndex(memory, embed=hashed_embedding)
    fast.sync()
    memory.write("b", "Trigger a slow embedding batch")  # the slow sync embeds b
    rebuilt: list[bool] = []

    def embed_after_rebuilding_once(text: str) -> list[float]:
        if not rebuilt:
            rebuilt.append(True)
            fast.clear()
            fast.sync(names={"a"})  # the rebuilt index holds a.md alone
        return hashed_embedding(text)

    slow = VectorIndex(memory, embed=embed_after_rebuilding_once)
    report = slow.sync()
    assert rebuilt
    assert (report.added, report.updated, report.removed) == (0, 0, 0)
    assert sorted(fast.frontmatters()) == ["a"], "the stale sync wrote into the rebuilt index"
    # The next sync, started after the rebuild, adds b.md.
    assert fast.sync().added == 1
    assert sorted(fast.frontmatters()) == ["a", "b"]
    assert fast.sync().unchanged == 2
    assert [hit.name for hit in fast.search("Trigger a slow embedding batch", k=1)] == ["b"]


def test_clear_during_an_open_write_transaction_breaks_neither_side(tmp_path: Path) -> None:
    """A clear racing another sync's open transaction fails neither it nor the rebuild.

    SQLite names a connection's rollback journal after the database path.
    ``clear()`` unlinked the file, so a transaction still open on the
    old file and the rebuild's transactions on the new one shared one
    journal: the first commit removed the other's journal and that
    commit failed with ``disk I/O error``.
    """
    memory = MemoryDir(tmp_path / "memory")
    memory.write("a", "Original version")
    index = VectorIndex(memory, embed=hashed_embedding)
    index.sync()
    opened, release, clearing = threading.Event(), threading.Event(), threading.Event()
    errors: list[BaseException] = []
    writer = threading.Thread(
        target=_hold_a_transaction, args=(index.path, opened, release, errors), daemon=True
    )
    clearer = threading.Thread(target=_clear, args=(index, clearing, errors), daemon=True)
    writer.start()
    try:
        assert opened.wait(10)
        clearer.start()
        assert clearing.wait(10), "the clear never started its write"
        clearer.join(0.2)
        assert clearer.is_alive(), "the clear ran inside another sync's open transaction"
    finally:
        release.set()
        writer.join(30)
        if clearer.ident is not None:  # started
            clearer.join(30)
    assert not writer.is_alive() and not clearer.is_alive()
    assert errors == []
    # The index, cleared after the transaction ended, is rebuilt.
    memory.write("b", "Second page")
    fresh = VectorIndex(memory, embed=hashed_embedding)
    report = fresh.sync()
    assert (report.added, report.updated, report.removed) == (2, 0, 0)
    assert fresh.sync().unchanged == 2
    assert [hit.name for hit in index.search("Second page", k=1)] == ["b"]
    assert not Path(f"{index.path}-journal").exists()


def _hold_a_transaction(
    path: Path, opened: threading.Event, release: threading.Event, errors: list[BaseException]
) -> None:
    """Another process's sync, mid-transaction on the index until *release*."""
    try:
        with closing(sqlite3.connect(path, timeout=30.0)) as writer:
            writer.execute("BEGIN IMMEDIATE")
            writer.execute("UPDATE pages SET stat_key = 'racing'")
            opened.set()
            if not release.wait(60):
                errors.append(TimeoutError("the transaction was never released"))
            writer.commit()
    except sqlite3.Error as exc:
        errors.append(exc)


def _clear(index: VectorIndex, clearing: threading.Event, errors: list[BaseException]) -> None:
    """``index.clear()``, setting *clearing* as it calls ``execute("BEGIN IMMEDIATE")``."""
    sys.setprofile(partial(_note_clear_sql, clearing))
    try:
        index.clear()
    except BaseException as exc:  # noqa: BLE001 - re-raised by the test's assertion
        errors.append(exc)
    finally:
        sys.setprofile(None)


def _note_clear_sql(clearing: threading.Event, frame: FrameType, event: str, arg: object) -> None:
    """Set *clearing* at clear's first ``Connection.execute`` (its ``BEGIN IMMEDIATE``)."""
    if (
        event == "c_call"
        and frame.f_code is VectorIndex.clear.__code__
        and getattr(arg, "__name__", None) == "execute"
        and isinstance(getattr(arg, "__self__", None), sqlite3.Connection)
    ):
        clearing.set()
