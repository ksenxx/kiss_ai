# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the archive of a task database (``history.old.db`` + ``events.old.db``).

Every test runs the product on a private KISS home: chats are written
through ``persistence``, made old by moving their timestamps back, and
moved by ``history_archive.run``.  The four files are then read as
they are on disk.

Two branches are reachable only with a test double and are not
tested: a pass ended by a full disk (``SQLITE_FULL`` in
``_move_due_units``) and a restore that loses rows to another
process's purge three times in a row (the last line of
``_restore_unit``).
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar import archive_moves as moves
from kiss.agents.sorcar import db_files, history_archive, task_digest
from kiss.agents.sorcar.chat_summary import upsert_chat_summary
from kiss.core.file_lock import lock_exclusive
from kiss.tests.agents.sorcar import rwlock_probe
from kiss.tests.persistence_helpers import close_db

DAY = 86400.0


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Give the test a KISS home of its own with an empty task database."""
    close_db()
    kiss_dir = tmp_path / ".kiss"
    kiss_dir.mkdir()
    monkeypatch.setattr(th, "_KISS_DIR", kiss_dir)
    monkeypatch.setattr(th, "_DB_PATH", kiss_dir / "history.db")
    monkeypatch.setattr(th, "_owner_state", None)
    yield kiss_dir
    close_db()


def _paths(home: Path) -> tuple[str, str, str, str]:
    """The live history and events files and the archive's two, in that order."""
    hist = str(home / "history.db")
    old = db_files.archive_db_path(hist)
    return hist, db_files.events_db_path(hist), old, db_files.events_db_path(old)


def _count(path: str, table: str, where: str = "1", params: tuple[object, ...] = ()) -> int:
    """How many rows of *table* in the database file *path* satisfy *where*."""
    with closing(sqlite3.connect(path)) as conn:
        row = conn.execute(f"SELECT count(*) FROM {table} WHERE {where}", params).fetchone()
        return int(row[0])


def _holding(home: Path, text: bytes) -> list[str]:
    """The names of the files under *home* that hold *text* in their bytes.

    This process's liveness marker (``task-owners/*.lock``) is left out on Windows, which
    locks it for as long as the process lives and lets nobody read it.
    """
    files = [path for path in sorted(home.rglob("*")) if path.is_file()]
    if sys.platform == "win32":
        files = [path for path in files if path.parent.name != th._OWNER_DIR_NAME]
    return [path.name for path in files if text in path.read_bytes()]


def _make_chat(prompt: str, tasks: int, events: int, chat_id: str = "") -> tuple[str, list[str]]:
    """Run *tasks* finished tasks with *events* events each in one chat; its id and theirs."""
    ids = []
    for number in range(tasks):
        task_id, chat_id = th._add_task(f"{prompt} #{number}", chat_id=chat_id)
        for event in range(events):
            th._append_chat_event({"type": "text", "text": f"{prompt} e{event}"}, task_id=task_id)
        th._save_task_result(f"done {prompt} #{number}", task_id, success=True)
        th._save_task_extra({"endTs": int(time.time() * 1000)}, task_id=task_id)
        ids.append(task_id)
    th._flush_chat_events()
    return chat_id, ids


def _age(task_ids: list[str], days: float) -> None:
    """Make the tasks start and end *days* days ago, each a second after the one before."""
    db = th._get_db()
    for offset, task_id in enumerate(task_ids):
        then = time.time() - days * DAY + offset
        db.execute(
            "UPDATE task_history SET timestamp = ?, start_ts = ?, end_ts = ? WHERE id = ?",
            (then, int(then * 1000), int(then * 1000) + 500, task_id),
        )


def _old_chat(prompt: str, tasks: int, events: int, days: float = 45) -> tuple[str, list[str]]:
    """A chat like :func:`_make_chat`'s that nobody used for *days* days."""
    chat_id, ids = _make_chat(prompt, tasks, events)
    _age(ids, days)
    return chat_id, ids


def test_a_pass_moves_the_unused_chats_and_keeps_what_is_held(home: Path) -> None:
    """Old chats leave with sub-tasks, events and summaries; recent, marked and running stay."""
    hist, ev, old, oldev = _paths(home)
    chat_a, a_ids = _make_chat("ancient apple", 2, 5)
    sub_id, sub_chat = th._add_task("ancient sub", extra={"parent_task_id": a_ids[1]})
    th._append_chat_event({"type": "text", "text": "sub e"}, task_id=sub_id)
    th._save_task_result("sub done", sub_id, success=True)
    _chat_b, b_ids = _make_chat("recent banana", 1, 3)
    _chat_c, c_ids = _make_chat("ancient cherry pinned", 1, 2)
    chat_d, d_ids = _make_chat("ancient date favourite", 1, 2)
    running_id, _ = th._add_task("ancient elder still running")
    orphan_id, _ = th._add_task("ancient fennel whose process died")
    th._flush_chat_events()
    _age(a_ids + [sub_id] + c_ids + d_ids + [running_id, orphan_id], 45)
    db = th._get_db()
    db.execute("UPDATE task_history SET end_ts = 0 WHERE id IN (?, ?)", (running_id, orphan_id))
    db.execute("UPDATE task_history SET owner = 'a-gone-process' WHERE id = ?", (orphan_id,))
    th._set_task_pinned(c_ids[0], True)
    th._set_chat_favorite(chat_d, True)
    assert sub_chat != chat_a
    assert _count(hist, "sqlite_master", "type = 'table' AND name = 'events'") == 0
    assert _count(ev, "events") == 10 + 1 + 3 + 2 + 2
    assert not history_archive.has_archive()

    report = history_archive.run()

    assert (report.tasks, report.events, report.complete, report.skipped) == (4, 11, True, [])
    assert history_archive.has_archive()
    archived = a_ids + [sub_id, orphan_id]
    marks = ",".join("?" * len(archived))
    assert _count(old, "task_history", f"id IN ({marks})", tuple(archived)) == 4
    assert _count(hist, "task_history", f"id IN ({marks})", tuple(archived)) == 0
    assert _count(hist, "task_history") == 4
    assert _count(oldev, "events") == 11
    assert _count(ev, "events") == 3 + 2 + 2
    assert _count(old, "chat_summaries", "chat_id = ?", (chat_a,)) == 1
    assert _count(hist, "chat_summaries", "chat_id = ?", (chat_a,)) == 0
    assert {e["id"] for e in th._load_history()} == set(b_ids + c_ids + d_ids + [running_id])

    again = history_archive.run()
    assert (again.tasks, again.events, again.complete) == (0, 0, True)


def test_rows_without_an_id_do_not_keep_archived_events_in_the_live_file(home: Path) -> None:
    """Rows whose id is NULL stay, and what is archived or belongs to nobody still goes."""
    hist, ev, old, oldev = _paths(home)
    chat, ids = _old_chat("ancient apple", 2, 5)
    no_id = "INSERT INTO task_history (id, timestamp, task) VALUES (NULL, 1234567890.0, 'no id')"
    for _ in range(2):
        th._get_db().execute(no_id)
    # Rows that name the old chat, or a task of it, do not tie it to the live file.
    of_chat = "UPDATE task_history SET chat_id = ?, parent_task_id = ? WHERE id IS NULL"
    th._get_db().execute(of_chat, (chat, ids[0]))

    report = history_archive.run()

    assert (report.tasks, report.events, report.complete, report.skipped) == (2, 10, True, [])
    assert (_count(ev, "events"), _count(oldev, "events")) == (0, 10)
    assert _count(hist, "task_history", "id IS NULL") == 2

    # What the passes before the fix left: archived events that are in the live file too.
    # And archived events of a task that no history file knows, with such a row in both.
    with closing(sqlite3.connect(ev)) as conn, conn:
        conn.execute("ATTACH DATABASE ? AS oldev", (oldev,))
        conn.execute("INSERT INTO main.events SELECT * FROM oldev.events")
        conn.execute("UPDATE oldev.events SET task_id = 'nobody' WHERE task_id = ?", (ids[1],))
        conn.execute("DELETE FROM main.events WHERE task_id = ?", (ids[1],))
        for task in ("nobody", ids[0]):
            conn.execute("INSERT INTO oldev.stub_transcripts VALUES (?, 0, 1)", (task,))
    with closing(sqlite3.connect(old)) as conn, conn:
        conn.execute(no_id)

    # The hourly look, which only tidies: a whole pass would archive again what it brought back.
    history_archive.run(None, None, history_archive.RUN_EVERY_S)

    assert _count(ev, "events") == 0
    assert _count(old, "task_history", "id IS NOT NULL") == 2
    for table, rows in (("events", 5), ("stub_transcripts", 1)):
        assert _count(oldev, table, "task_id = ?", (ids[0],)) == rows
        assert _count(oldev, table) == rows


def test_a_search_goes_on_into_the_archive_and_pages_across_both(home: Path) -> None:
    """A prompt search lists the live matches, then the archived ones, each marked as such."""
    chat_a, a_ids = _old_chat("ancient apple", 2, 5)
    _chat_l, live_ids = _make_chat("ancient but in use", 3, 1)
    assert th._load_history(query="ancient", limit=10) != []
    history_archive.run()

    found = th._load_history(query="ancient")
    assert [e["id"] for e in found] == [*reversed(live_ids), a_ids[1], a_ids[0]]
    assert [bool(e.get("archived")) for e in found] == [False, False, False, True, True]
    assert [e["id"] for e in th._load_history()] == [*reversed(live_ids)]
    assert th._load_history(query="zebra") == []
    assert [e["id"] for e in th._load_history(limit=2, offset=3, query="ancient")] == [
        a_ids[1], a_ids[0],
    ]
    straddling = th._load_history(limit=2, offset=2, query="ancient")
    assert [(e["id"], bool(e.get("archived"))) for e in straddling] == [
        (live_ids[0], False), (a_ids[1], True),
    ]
    assert [e["id"] for e in th._load_history(limit=2, offset=4, query="ancient")] == [a_ids[0]]
    assert th._load_history(limit=2, offset=5, query="ancient") == []

    with history_archive.archive_view() as view:
        assert view is not None and th._get_db() is view
        assert th._chat_first_tasks([chat_a]) == {chat_a: "ancient apple #0"}
        assert chat_a in th._chat_summaries([chat_a])
    assert th._get_db() is not view
    assert th._chat_first_tasks([chat_a]) == {}


def test_naming_an_archived_chat_brings_it_back_for_thirty_days(home: Path) -> None:
    """``ensure_live`` restores the whole chat with its events; it is not archived again at once."""
    hist, ev, old, oldev = _paths(home)
    chat_a, a_ids = _old_chat("ancient apple", 2, 5)
    kept, gone = (th._save_project("", name, "", {}) for name in ("Kept", "Gone"))
    assert th._set_chat_project(chat_a, kept)
    assert not history_archive.ensure_live(chat_id=chat_a)  # no archive yet
    assert history_archive.run().tasks == 2
    assert _count(hist, "task_history") == 0

    assert not history_archive.ensure_live()
    assert not history_archive.ensure_live(chat_id="no-such-chat", task_id="no-such-task")
    assert history_archive.ensure_live(chat_id=chat_a)
    assert (_count(hist, "task_history"), _count(old, "task_history")) == (2, 0)
    assert (_count(ev, "events"), _count(oldev, "events")) == (10, 0)
    session = th._load_chat_events_by_task_id(a_ids[0])
    assert session is not None
    events = session["events"]
    assert isinstance(events, list)
    assert [e["text"] for e in events if e.get("type") == "text"] == [
        f"ancient apple e{number}" for number in range(5)
    ]
    assert not history_archive.ensure_live(chat_id=chat_a)  # live already
    assert th._chat_project(chat_a) == kept

    assert history_archive.run().tasks == 0
    assert history_archive.run(now=time.time() + 29 * DAY).tasks == 0
    assert th._set_chat_project(chat_a, gone)
    assert history_archive.run(now=time.time() + 31 * DAY).tasks == 2
    # Deleting a project reaches the live chats: an archived one leaves it when it is back.
    assert th._delete_project(gone)
    assert history_archive.ensure_live(task_id=a_ids[1])
    assert (_count(hist, "task_history"), _count(old, "task_history")) == (2, 0)
    assert th._chat_project(chat_a) == ""


def test_continuing_or_deleting_an_archived_chat_reaches_the_archive(home: Path) -> None:
    """A new task in an archived chat joins its old tasks; a delete removes the archived rows."""
    hist, ev, old, oldev = _paths(home)
    assert th.tasks_matching(id_prefix="no-such-task") == []  # no archive to look in
    chat_a, a_ids = _old_chat("ancient apple", 2, 5)
    chat_b, b_ids = _old_chat("ancient banana", 2, 2)
    chat_c, c_ids = _old_chat("ancient cherry", 2, 2)
    chat_d, d_ids = _old_chat("ancient date", 2, 1)
    assert history_archive.run().tasks == 8

    new_id, new_chat = th._add_task("apple follow-up", chat_id=chat_a)
    assert new_chat == chat_a and new_id not in a_ids
    assert _count(hist, "task_history", "chat_id = ?", (chat_a,)) == 3
    assert _count(old, "task_history", "chat_id = ?", (chat_a,)) == 0
    assert _count(ev, "events", "task_id IN (?, ?)", tuple(a_ids)) == 10

    assert th._delete_chat(chat_b) == 2
    assert th._delete_task(c_ids[0]) == 1
    gone = (*b_ids, c_ids[0])
    for path in (hist, old):
        assert _count(path, "task_history", "id IN (?, ?, ?)", gone) == 0
    for path in (ev, oldev):
        assert _count(path, "events", "task_id IN (?, ?, ?)", gone) == 0
    assert _count(hist, "task_history", "id = ?", (c_ids[1],)) == 1
    assert _count(ev, "events", "task_id = ?", (c_ids[1],)) == 2

    # A task that a tool is given the id of comes back with its chat.
    assert th.tasks_matching(id_prefix="no-such-task") == []
    assert [row["id"] for row in th.tasks_matching(id_prefix=d_ids[0][:12])] == [d_ids[0]]
    assert _count(hist, "task_history", "chat_id = ?", (chat_d,)) == 2
    assert _count(old, "task_history", "chat_id = ?", (chat_d,)) == 0


def test_a_unit_left_in_both_places_is_listed_once_and_merged_back(home: Path) -> None:
    """What a pass that died between its copy and its delete leaves is healed by the next one."""
    hist, ev, old, oldev = _paths(home)
    chat_b, b_ids = _make_chat("recent banana", 1, 3)
    conn = moves.open_pairs(hist)
    assert conn is not None
    with closing(conn):
        moves.set_unit(conn, b_ids, [chat_b])
        with moves.txn(conn, "IMMEDIATE"):
            moves.copy_events_out(conn, moves.event_differences(conn))
            for table in moves.TABLES:
                moves.copy_out(conn, table)
    assert (_count(hist, "task_history"), _count(old, "task_history")) == (1, 1)
    found = th._load_history(query="banana")
    assert [(e["id"], bool(e.get("archived"))) for e in found] == [(b_ids[0], False)]

    report = history_archive.run()

    assert (report.tasks, report.complete) == (0, True)
    assert (_count(hist, "task_history"), _count(old, "task_history")) == (1, 0)
    assert (_count(ev, "events"), _count(oldev, "events")) == (3, 0)


def test_a_move_that_cannot_be_proved_is_undone(home: Path) -> None:
    """A chat whose copy in the archive is not what the live pair holds stays, and the copy goes."""
    hist, ev, old, oldev = _paths(home)
    then = time.time() - 45 * DAY
    th._get_db().execute(
        "INSERT INTO task_history (id, timestamp, task, chat_id, end_ts) "
        "VALUES ('no-chat', ?, 'what a sync brought of a task without a chat', NULL, ?)",
        (then, int(then * 1000)),
    )
    assert history_archive.run().tasks == 1
    chat_g, g_ids = _old_chat("ancient grape", 1, 2)
    with closing(sqlite3.connect(old)) as raw:  # an archive that does not keep what it is given
        raw.execute(
            "CREATE TRIGGER lossy AFTER INSERT ON task_history WHEN NEW.task LIKE 'ancient grape%' "
            "BEGIN UPDATE task_history SET result = '' WHERE id = NEW.id; END"
        )
        raw.commit()

    report = history_archive.run()

    assert (report.tasks, report.complete, report.skipped) == (0, True, g_ids)
    assert (_count(hist, "task_history", "chat_id = ?", (chat_g,)), _count(ev, "events")) == (1, 2)
    of_the_chat = [
        _count(old, table, "chat_id = ?", (chat_g,)) for table in ("task_history", "chat_summaries")
    ]
    assert (of_the_chat, _count(oldev, "events")) == ([0, 0], 0)


def test_a_way_back_that_cannot_be_proved_leaves_the_archive_whole(home: Path) -> None:
    """A chat leaves the archive only once the live pair holds every row of it, however many."""
    hist, ev, old, oldev = _paths(home)
    chat_b, b_ids = _old_chat("ancient banana", 1, 0)
    then = time.time() - 45 * DAY
    many = history_archive._EVENT_BATCH + 1  # more than one transaction moves
    late = "INSERT INTO events (task_id, seq, event_json, timestamp) VALUES (?, ?, ?, 0)"
    with closing(db_files.connect(hist)) as raw:
        raw.executemany(late, ((b_ids[0], seq, "{}") for seq in range(many)))
        raw.execute(
            "INSERT INTO task_history (id, timestamp, task, end_ts, machine) "
            "VALUES ('copy', ?, 'what a sync brought', ?, 'elsewhere')",
            (then, int(then * 1000)),
        )
        raw.commit()
    assert history_archive.run().events == many
    with closing(db_files.connect(hist)) as raw:
        # A live events file that loses a row it is given; and a copy to give up, of which a
        # sync wrote an event after it was archived.
        raw.execute(
            "CREATE TRIGGER evdb.lossy AFTER INSERT ON events WHEN NEW.seq = 7 "
            "BEGIN DELETE FROM events WHERE id = NEW.id; END"
        )
        raw.execute(late, ("copy", 0, '{"text": "medlar-late"}'))
        raw.execute("CREATE TABLE taken_back (id TEXT PRIMARY KEY)")
        raw.execute("INSERT INTO taken_back VALUES ('copy')")
        raw.commit()

    assert not history_archive.ensure_live(chat_id=chat_b)

    assert (_count(old, "task_history"), _count(oldev, "events")) == (1, many)
    assert _holding(home, b"medlar") == []  # the copy went, also from the logs, all the same
    with closing(sqlite3.connect(ev)) as raw:
        raw.execute("DROP TRIGGER lossy")
        raw.commit()
    assert history_archive.ensure_live(chat_id=chat_b)
    assert [_count(path, "events") for path in (ev, oldev)] == [many, 0]
    assert [_count(path, "task_history") for path in (hist, old)] == [1, 0]


def test_a_pass_heals_what_a_writer_of_the_live_pair_alone_left(home: Path) -> None:
    """A sync adds a task, events and a deletion for archived chats; the next pass heals them."""
    hist, ev, old, oldev = _paths(home)
    chat_f, f_ids = _old_chat("fossil fig", 2, 3, days=50)
    chat_g, g_ids = _old_chat("fossil grape", 1, 4, days=50)
    _chat_h, h_ids = _old_chat("fossil hazel", 2, 2, days=50)
    chat_k, k_ids = _old_chat("fossil kiwi", 2, 1, days=50)
    figs = th._save_project("", "Figs", "", {})
    th._get_db().execute(
        "INSERT OR REPLACE INTO chat_summaries (chat_id, summary, user_summary, project_id) "
        "VALUES (?, 'old figs', 'My fig chat', ?)",
        (chat_f, figs),
    )
    assert history_archive.run().tasks == 7
    now = time.time()
    with closing(db_files.connect(hist)) as raw:
        raw.execute(
            "INSERT INTO task_history (id, timestamp, task, chat_id, result, end_ts) "
            "VALUES ('synced-task-f', ?, 'fig from elsewhere', ?, 'ok', ?)",
            (now, chat_f, int(now * 1000)),
        )
        raw.execute(
            "INSERT INTO chat_summaries (chat_id, summary, last_launched) VALUES (?, 'stale', 1)",
            (chat_f,),
        )
        raw.execute(
            "INSERT INTO events (task_id, seq, event_json, timestamp) VALUES (?, 100, '{}', ?)",
            (g_ids[0], now),
        )
        raw.execute("INSERT INTO deleted_tasks (id, deleted_ts) VALUES (?, ?)", (h_ids[0], now))
        # Both kiwi tasks were deleted elsewhere; the sync that says so brought a new task of
        # their chat, and a process here still runs a sub-task of the second.
        raw.execute("INSERT INTO deleted_chats (chat_id, deleted_ts) VALUES (?, ?)", (chat_k, now))
        raw.executemany(
            "INSERT INTO task_history (id, timestamp, task, chat_id, parent_task_id, owner) "
            "VALUES (?, ?, 'kiwi from elsewhere', ?, ?, ?)",
            [("synced-k", now + 1, chat_k, "", ""), ("running-sub", now, "", k_ids[1], "busy")],
        )
        raw.commit()
    marker = th._owner_dir() / "busy.lock"
    marker.parent.mkdir(exist_ok=True)

    with open(marker, "w", encoding="utf-8") as busy:
        assert lock_exclusive(busy, blocking=False)
        healed = history_archive.run()

    # Grape and what is left of hazel are old: the pass that brought them back archives them again.
    assert (healed.tasks, healed.complete) == (2, True)
    assert _count(hist, "task_history", "chat_id = ?", (chat_f,)) == 3
    assert _count(old, "task_history", "chat_id = ?", (chat_f,)) == 0
    with closing(sqlite3.connect(hist)) as conn:
        summary, user_summary, project = conn.execute(
            "SELECT summary, user_summary, project_id FROM chat_summaries WHERE chat_id = ?",
            (chat_f,),
        ).fetchone()
    assert (user_summary, project) == ("My fig chat", figs)
    assert summary not in ("", "stale")
    assert _count(old, "task_history", "id = ?", (g_ids[0],)) == 1
    assert _count(ev, "events", "task_id = ?", (g_ids[0],)) == 0
    assert _count(oldev, "events", "task_id = ?", (g_ids[0],)) == 5
    for path in (hist, old):
        assert _count(path, "task_history", "id = ?", (h_ids[0],)) == 0
    for path in (ev, oldev):
        assert _count(path, "events", "task_id = ?", (h_ids[0],)) == 0
    assert _count(old, "task_history", "id = ?", (h_ids[1],)) == 1
    assert _count(oldev, "events", "task_id = ?", (h_ids[1],)) == 2
    # The deleted kiwi task is not left alive beside the new one; the one still run stays for now.
    assert _count(hist, "task_history", "id IN (?, 'synced-k')", (k_ids[1],)) == 2
    assert [_count(path, "task_history", "id = ?", (k_ids[0],)) for path in (hist, old)] == [0, 0]
    assert [_count(path, "events", "task_id = ?", (k_ids[0],)) for path in (ev, oldev)] == [0, 0]

    # An event written after its task left and before the pass deleted the task's events:
    # the pass deletes what the archive holds, and the next one takes the new event along.
    with closing(db_files.connect(hist)) as raw:
        raw.executemany(
            "INSERT INTO events (task_id, seq, event_json, timestamp) VALUES (?, ?, '{}', ?)",
            [(g_ids[0], 100, now), (g_ids[0], 101, now)],
        )
        raw.commit()
    pairs = moves.open_pairs(hist)
    assert pairs is not None
    with closing(pairs):
        moves.set_unit(pairs, g_ids, [chat_g])
        with moves.txn(pairs, "IMMEDIATE"):
            assert moves.purge_live_events(pairs, 10) == 1
    with closing(sqlite3.connect(ev)) as conn:
        left = conn.execute("SELECT seq FROM events WHERE task_id = ?", g_ids).fetchall()
    assert left == [(101,)]
    assert history_archive.run().complete
    assert _count(ev, "events", "task_id = ?", (g_ids[0],)) == 0
    assert _count(oldev, "events", "task_id = ?", (g_ids[0],)) == 6

    # A task deleted elsewhere that is named before the daemon looked is not opened alive.
    with closing(db_files.connect(hist)) as raw:
        raw.execute("INSERT INTO deleted_tasks (id, deleted_ts) VALUES (?, ?)", (h_ids[1], now))
        raw.commit()
    assert history_archive.ensure_live(task_id=h_ids[1])
    assert [_count(path, "task_history", "id = ?", (h_ids[1],)) for path in (hist, old)] == [0, 0]
    assert [_count(path, "events", "task_id = ?", (h_ids[1],)) for path in (ev, oldev)] == [0, 0]


def test_a_copy_this_machine_is_told_to_give_up_leaves_every_file(home: Path) -> None:
    """A task a sync records in ``taken_back`` goes from the archive at the next look, zeroed."""
    hist, ev, old, oldev = _paths(home)
    chat_here, here_ids = _old_chat("ancient apple", 1, 1)
    then = time.time() - 45 * DAY
    with closing(db_files.connect(hist)) as raw:
        # What a sync brought of two tasks that ran on another machine, one in a chat of here.
        for task, chat in (("copy", chat_here), ("opened", "copy-chat")):
            raw.execute(
                "INSERT INTO task_history (id, timestamp, task, chat_id, result, end_ts, machine) "
                "VALUES (?, ?, 'quince-prompt', ?, 'quince-result', ?, 'elsewhere')",
                (task, then, chat, int(then * 1000)),
            )
            raw.execute(
                "INSERT INTO events (task_id, seq, event_json, timestamp) "
                "VALUES (?, 0, '{\"type\": \"text\", \"text\": \"quince-event\"}', ?)",
                (task, then),
            )
        upsert_chat_summary(raw, chat_here)
        # Who else may read the two tasks and their chats, and what waits for the owner of one.
        # Bob may write to one copy, and so to the task he added to its chat after it.
        raw.execute("UPDATE task_history SET user = 'bob' WHERE id = ?", here_ids)
        raw.executemany(
            "INSERT INTO shares VALUES (?, ?, 'bob', ?, 'ann', 0)",
            [("task", "copy", "full"), ("task", here_ids[0], "full"), ("task", "opened", "read"),
             ("chat", chat_here, "read"), ("chat", "copy-chat", "read")],
        )
        raw.execute(
            "INSERT INTO write_requests VALUES ('copy-chat', 'bob', 0, 0, 'r1', 'quince-wait', 0)"
        )
        raw.commit()
    assert history_archive.run().tasks == 3
    assert _count(old, "task_history", "id = 'copy'") == 1
    assert _count(old, "chat_summaries", "summary LIKE '%quince%'") == 1
    assert _count(hist, "chat_owners", "chat_id = 'copy-chat'") == 1
    late = "INSERT INTO events (task_id, seq, event_json, timestamp) VALUES (?, 1, ?, ?)"
    last_id = "SELECT seq FROM evdb.sqlite_sequence WHERE name = 'events'"
    with closing(db_files.connect(hist)) as raw:
        # An event of each copy that a sync wrote after it was archived waits in the live file.
        raw.execute(late, ("opened", '{"text": "medlar-late"}', then))
        raw.execute(late, ("copy", '{"text": "quince-late"}', then))
        raw.execute("CREATE TABLE taken_back (id TEXT PRIMARY KEY)")
        raw.commit()
        numbered = raw.execute(last_id).fetchall()
        # One copy is named before the daemon looked, and a sync tells this machine to give it
        # up while its way back waits for a reader of this process.
        with ThreadPoolExecutor(1) as pool, th._rw_lock.read_lock():
            opened = pool.submit(history_archive.ensure_live, task_id="opened")
            while not (rwlock_probe.pending_writers(th._rw_lock) or opened.done()):
                time.sleep(0.01)
            raw.execute("INSERT INTO taken_back VALUES ('opened')")
            raw.commit()
        # It is not brought back: it goes, and no event of it was written to the live file.
        assert opened.result()
        assert [_count(path, "task_history", "id = 'opened'") for path in (hist, old)] == [0, 0]
        assert [_count(path, "events", "task_id = 'opened'") for path in (ev, oldev)] == [0, 0]
        assert raw.execute(last_id).fetchall() == numbered
        # The next sync names the other copy, and a task that ran here.
        raw.executemany("INSERT INTO taken_back VALUES (?)", [("copy",), (here_ids[0],)])
        raw.commit()
    # No file holds the event that waited for it: nor do the logs, which this process has open.
    assert _holding(home, b"medlar") == []
    # With the last task of its chat goes what the live file says of the chat, as a sync takes it.
    gone = (
        ("shares", "object_id IN ('opened', 'copy-chat')"),
        ("chat_owners", "chat_id = 'copy-chat'"),
        ("write_requests", "chat_id = 'copy-chat'"),
    )
    assert [_count(hist, table, where) for table, where in gone] == [0, 0, 0]

    # The daemon's hourly look, which archives nothing more that day.
    looked = history_archive.run(every=history_archive.RUN_EVERY_S)

    assert (looked.tasks, looked.complete) == (0, False)
    # The task that ran here stays, whoever names it.
    assert _count(old, "task_history") == _count(old, "task_history", "id = ?", (here_ids[0],))
    assert (_count(old, "task_history"), _count(oldev, "events", "task_id = 'copy'")) == (1, 0)
    assert _count(ev, "events", "task_id = 'copy'") == 0
    # The copy's share goes, and with it the one it allowed Bob of his own task; the chat of
    # here keeps a task, and with it its share and its owner.
    assert (_count(hist, "shares"), _count(hist, "shares", "object_id = ?", (chat_here,))) == (1, 1)
    assert _count(hist, "chat_owners", "chat_id = ?", (chat_here,)) == 1
    # No file holds the other copy's text either, with the process's connection still open.
    assert _holding(home, b"quince") == []
    # The summary of the chat of here had words of the copy: worked out again when it is back.
    assert _count(old, "chat_summaries", "chat_id = ? AND summary = ''", (chat_here,)) == 1
    assert history_archive.ensure_live(chat_id=chat_here)
    assert _count(hist, "chat_summaries", "chat_id = ? AND summary != ''", (chat_here,)) == 1


def test_events_travel_without_their_row_ids(home: Path) -> None:
    """An events file made anew numbers from 1 again: its chats are archived and restored anyway."""
    _hist, ev, old, oldev = _paths(home)
    _chat_h, h_ids = _old_chat("fossil hazel", 1, 4)
    assert history_archive.run().tasks == 1
    close_db()
    with closing(sqlite3.connect(ev)) as raw:
        raw.execute("DELETE FROM events")
        raw.execute("DELETE FROM sqlite_sequence WHERE name = 'events'")
        raw.commit()
    _chat_j, j_ids = _old_chat("jurassic jackfruit", 1, 6, days=60)
    with closing(sqlite3.connect(ev)) as raw:
        live_ids = {row[0] for row in raw.execute("SELECT id FROM events")}
    with closing(sqlite3.connect(oldev)) as raw:
        archived_ids = {row[0] for row in raw.execute("SELECT id FROM events")}
    assert live_ids & archived_ids  # the ids of the new events are taken in the archive

    report = history_archive.run()

    assert (report.tasks, report.complete, report.skipped) == (1, True, [])
    assert _count(old, "task_history", "id = ?", (j_ids[0],)) == 1
    assert _count(oldev, "events", "task_id = ?", (j_ids[0],)) == 6
    assert history_archive.ensure_live(task_id=h_ids[0])
    with closing(sqlite3.connect(ev)) as raw:
        seqs = [row[0] for row in raw.execute(
            "SELECT seq FROM events WHERE task_id = ? ORDER BY id", (h_ids[0],)
        )]
    assert len(seqs) == 4 and seqs == sorted(seqs)


def test_one_pass_at_a_time_and_one_a_day_for_the_daemon(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pass gives way to a running one, ends when told to stop, and is throttled by *every*."""
    hist, _ev, old, oldev = _paths(home)
    _old_chat("ancient apple", 1, 2)
    with history_archive._pass_lock(hist) as held:
        assert held is not None
        busy = history_archive.run()
    assert (busy.tasks, busy.complete) == (0, False)
    assert not os.path.exists(old)

    stop = threading.Event()
    stop.set()
    stopped = history_archive.run(stop=stop)
    assert (stopped.tasks, stopped.complete) == (0, False)
    assert _count(hist, "task_history") == 1

    # A disk with less room than the pass asks for (here: more than any disk has).
    with monkeypatch.context() as patch:
        patch.setattr(history_archive, "_MIN_FREE_BYTES", 2**62)
        no_room = history_archive.run()
    assert (no_room.tasks, no_room.complete) == (0, False)
    assert _count(hist, "task_history") == 1

    first = history_archive.run(every=history_archive.RUN_EVERY_S)
    assert (first.tasks, first.complete) == (1, True)
    for path in (old, oldev):  # the archive's logs are emptied when the pass ends
        assert not os.path.exists(path + "-wal") or os.path.getsize(path + "-wal") == 0
    _chat_b, b_ids = _old_chat("ancient banana", 1, 2)
    same_day = history_archive.run(every=history_archive.RUN_EVERY_S)
    assert (same_day.tasks, same_day.complete) == (0, False)
    assert _count(hist, "task_history", "id = ?", (b_ids[0],)) == 1
    next_day = history_archive.run(now=time.time() + 1.5 * DAY, every=history_archive.RUN_EVERY_S)
    assert (next_day.tasks, next_day.complete) == (1, True)

    # The wait for a running pass is shortened, not replaced: the lock is really held.
    monkeypatch.setattr(history_archive, "_OPEN_WAIT_S", 0.2)
    with history_archive._pass_lock(hist) as held:
        assert held is not None
        with pytest.raises(TimeoutError):
            history_archive.restore_everything(hist)
    assert _count(old, "task_history") == 2
    assert history_archive.restore_everything() == 2
    assert not os.path.exists(old)
    assert _count(hist, "task_history") == 2
    assert history_archive.restore_everything() == 0


def test_a_history_that_stays_one_file_takes_its_archive_back(home: Path) -> None:
    """With the vault's marker table the archive and the events file are folded back, for good."""
    hist, ev, old, oldev = _paths(home)
    _old_chat("ancient apple", 2, 3)
    _chat_b, b_ids = _make_chat("recent banana", 1, 2)
    assert history_archive.run().tasks == 2
    th._get_db().execute("CREATE TABLE vault_meta (name TEXT PRIMARY KEY, value TEXT NOT NULL)")

    th._make_single_file()

    assert not any(os.path.exists(path) for path in (ev, old, oldev))
    assert (_count(hist, "task_history"), _count(hist, "events")) == (3, 8)
    task_id, _ = th._add_task("after the join")
    th._append_chat_event({"type": "text", "text": "x"}, task_id=task_id)
    th._flush_chat_events()
    assert _count(hist, "events", "task_id = ?", (task_id,)) == 1
    _age(b_ids, 45)
    report = history_archive.run()
    assert (report.tasks, report.complete) == (0, False)
    assert not history_archive.has_archive()
    with history_archive.archive_view() as view:
        assert view is None
    assert [e["id"] for e in th._load_history(query="banana")] == b_ids


def test_a_fold_into_one_file_lets_go_of_what_another_thread_has_open(home: Path) -> None:
    """The events file goes although another thread of this process has the database open.

    Windows deletes no file that is open: the fold closes that thread's connection too, and
    the thread opens a new one the next time it needs the database.  The connection of the
    thread that folds stays open, with what its caller set on it (the history vault goes on
    with it).
    """
    hist, ev, old, oldev = _paths(home)
    _make_chat("apple", 1, 2)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(th._get_db).result(timeout=30)
        db = th._get_db()
        db.execute("CREATE TABLE vault_meta (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("PRAGMA secure_delete=ON")

        th._make_single_file()

        assert th._get_db() is db
        assert db.execute("PRAGMA secure_delete").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM events").fetchone()[0] == 2

        assert not any(os.path.exists(path) for path in (ev, old, oldev))
        assert (_count(hist, "task_history"), _count(hist, "events")) == (1, 2)
        task_id, _ = pool.submit(th._add_task, "after the fold").result(timeout=30)
    assert _count(hist, "task_history") == 2
    assert _count(hist, "events", "task_id = ?", (task_id,)) == 0


def test_an_open_that_finishes_the_fold_brings_no_given_up_copy_back(home: Path) -> None:
    """A history made one file while it had an archive takes it back when it is next opened."""
    hist, ev, old, oldev = _paths(home)
    _old_chat("ancient apple", 1, 2)
    now = time.time()
    then = now - 45 * DAY
    db = th._get_db()
    db.executemany(
        # A copy whose chat is '', the first unit on the way back by its id (it has no event to
        # copy); and a task of the same chat that Bob, who may write to the copy, added here.
        "INSERT INTO task_history (id, timestamp, task, chat_id, end_ts, machine, user) "
        "VALUES (?, ?, ?, '', ?, ?, ?)",
        [("0-copy", then, "quince-prompt", int(then * 1000), "elsewhere", ""),
         ("bobs", now, "what Bob added", int(now * 1000), "", "bob")],
    )
    db.executemany(
        "INSERT INTO shares VALUES ('task', ?, 'bob', ?, 'ann', 0)",
        [("0-copy", "full"), ("bobs", "ask")],
    )
    assert history_archive.run().tasks == 2
    db.execute("CREATE TABLE taken_back (id TEXT PRIMARY KEY)")
    db.execute("INSERT INTO taken_back VALUES ('0-copy')")
    db.execute("CREATE TABLE vault_meta (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
    close_db()  # the process ends before ``_make_single_file`` folded anything back
    os.replace(shutil.copyfile(hist, hist + ".copy"), hist)  # the next one has not seen the file

    th._get_db()

    assert not any(os.path.exists(path) for path in (ev, old, oldev))
    assert (_count(hist, "task_history"), _count(hist, "events")) == (2, 2)
    # The copy's share went, and with it the one it allowed Bob of his own task: a sync that
    # takes a live copy ends that one whatever the chat of the two is named, '' as well.
    assert _count(hist, "shares") == 0
    close_db()
    assert b"quince" not in Path(hist).read_bytes()


def test_the_spend_report_counts_the_archived_tasks(home: Path) -> None:
    """The all-time spend is the same before a pass, after it and after a chat came back."""
    from kiss.server import sidebar_panels

    chat_old, old_ids = _old_chat("ancient apple", 2, 1)
    _chat_new, new_ids = _make_chat("recent banana", 1, 1)
    db = th._get_db()
    for cost, task_id in enumerate(old_ids + new_ids, start=1):
        db.execute(
            "UPDATE task_history SET cost = ?, tokens = ?, model = 'm' WHERE id = ?",
            (float(cost), cost * 10, task_id),
        )
    assert history_archive.stamp() is None
    assert th._from_archive(th._spend_sums, th._EVERY_ROW) is None
    before = sidebar_panels.spend_report()
    assert before["total"] == {"cost": 6.0, "tokens": 60, "tasks": 3}
    assert len(before["days"]) == 2

    assert history_archive.run().tasks == 2

    live = th._spend_sums(th._EVERY_ROW)
    assert list(live.values()) == [[3.0, 30, 1]]
    archived = th._from_archive(th._spend_sums, th._EVERY_ROW)
    assert archived is not None
    assert list(archived.values()) == [[3.0, 30, 2]]
    # The archive is read once for each state it is in.
    assert th._from_archive(th._spend_sums, th._EVERY_ROW) is archived
    assert sidebar_panels.spend_report() == before
    assert list(archived.values()) == [[3.0, 30, 2]]
    oldest = min(th._history_date_range(archived=True)[0] or 0.0, time.time())
    live_first = th._history_date_range()[0]
    assert live_first is not None and live_first > oldest + 40 * DAY

    # What a restore that was killed after its first step leaves: the chat is live again and
    # still in the archive, which was not written.  Its tasks count once.
    conn = moves.open_pairs(_paths(home)[0])
    assert conn is not None
    with closing(conn):
        moves.set_archived_unit(conn, chat_id=chat_old)
        with moves.txn(conn, "IMMEDIATE"):
            for table in moves.TABLES:
                moves.copy_back(conn, table)
    assert sidebar_panels.spend_report() == before

    history_archive.ensure_live(chat_id=chat_old)

    assert th._from_archive(th._spend_sums, th._EVERY_ROW) == {}
    assert sidebar_panels.spend_report() == before
    assert th._history_date_range() == th._history_date_range(archived=True)


class _AfterLiveRead:
    """A trace callback: the next of *threads* runs each time a spend report read the live rows."""

    def __init__(self, threads: list[threading.Thread]) -> None:
        self.threads = threads

    def __call__(self, statement: str) -> None:
        if statement == "COMMIT" and self.threads:
            thread = self.threads.pop(0)
            thread.start()
            thread.join()


def test_a_spend_report_taken_across_a_move_counts_each_task_once(home: Path) -> None:
    """A chat archived or brought back between a report's two reads is in it once."""
    chat_old, old_ids = _old_chat("ancient apple", 1, 1)
    th._get_db().execute("UPDATE task_history SET cost = 2.5, model = 'm' WHERE id = ?", old_ids)
    expected = th._spend_by_day_and_model()
    assert [(row["cost"], row["tasks"]) for row in expected] == [(2.5, 1)]
    # Writers that leave the report no quiet moment: it reads no more than _SPEND_READS times.
    # Each changes the row (its steps are 0): a write of the values a row holds changes no
    # page, and the report's next read would rightly see no commit.
    writers = [
        threading.Thread(target=th._save_task_extra, args=({"steps": steps}, old_ids[0]))
        for steps in range(1, th._SPEND_READS + 2)
    ]
    for threads, archived, left in (
        ([threading.Thread(target=history_archive.run)], 1, 0),
        ([threading.Thread(target=history_archive.ensure_live, args=(chat_old,))], 0, 0),
        (writers, 0, 1),
    ):
        db = th._get_db()
        db.set_trace_callback(_AfterLiveRead(threads))
        try:
            assert th._spend_by_day_and_model() == expected
        finally:
            db.set_trace_callback(None)
        assert (_count(_paths(home)[2], "task_history"), len(threads)) == (archived, left)


def test_a_charge_made_after_its_task_was_archived_is_not_lost(home: Path) -> None:
    """Spend charged to an archived task brings its chat back and is in its row and its split."""
    from kiss.server.task_update import charge_side_channel_usage

    late, side, keyed, helper = (
        _old_chat(f"ancient {fruit}", 1, 1)[1][0] for fruit in ("apple", "pear", "plum", "fig")
    )
    assert history_archive.run().tasks == 4

    assert th._add_late_task_usage(late, 7, 0.25, 1) == ([(late, 7, 0.25, 1)], "")
    charge_side_channel_usage(None, None, side, 0.25, 7, 1)
    charge_side_channel_usage(None, None, keyed, 0.25, 7, 1, key="side-call-1")
    th._record_model_charge(helper, "helper-model", 0.5, 100, "commit-message-1")

    assert _count(_paths(home)[2], "task_history") == 0
    rows = th._get_db().execute("SELECT id, cost, tokens, steps, model_costs FROM task_history")
    assert {row["id"]: tuple(row)[1:] for row in rows} == {
        late: (0.25, 7, 1, ""),
        side: (0.25, 7, 1, ""),
        keyed: (0.25, 7, 1, ""),
        helper: (0.0, 0, 0, '{"helper-model": [0.5, 100]}'),
    }
    assert [row["cost"] for row in th._spend_by_day_and_model() if row["cost"]] == [0.75]


def test_an_archive_that_cannot_be_read_takes_nothing_else_down(home: Path) -> None:
    """With a damaged archive the live chats are still searched, counted and continued."""
    from kiss.server import sidebar_panels

    _hist, _ev, old, oldev = _paths(home)
    _chat_old, old_ids = _old_chat("ancient needle", 1, 1)
    chat_new, new_ids = _make_chat("recent needle", 1, 1)
    assert history_archive.run().tasks == 1
    assert len(th._load_history(query="needle")) == 2
    with task_digest.where_task_is(old_ids[0]):
        assert task_digest.load_task(old_ids[0]) is not None
    # An events file that opens and holds no table: the archive is none to a reader.
    Path(oldev).write_bytes(b"")
    with task_digest.where_task_is(old_ids[0]):
        assert task_digest.load_task(old_ids[0]) is None
    Path(old).write_bytes(b"not a database")

    assert [e["id"] for e in th._load_history(query="needle")] == new_ids
    assert sidebar_panels.spend_report()["total"]["tasks"] == 1
    assert th._history_date_range(archived=True) == th._history_date_range()
    assert not history_archive.ensure_live(chat_id=chat_new)
    assert th.tasks_matching(id_prefix="no-such-task") == []
    task_id, _ = th._add_task("recent needle again", chat_id=chat_new)
    assert [e["id"] for e in th._load_history(query="needle")] == [task_id, *new_ids]
