#!/bin/bash
# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
#
# Sync the task database (~/.kiss/history.db and, where the release keeps the
# events in a file of their own, ~/.kiss/events.db beside it) between this
# machine and a remote host in *both* directions, so the History panel on
# either machine lists every task either machine ever ran.  A whole copy this
# script makes of a database holds those two files' rows and not what the
# machine moved to its archive (history.old.db and events.old.db), and a
# database it replaces leaves that archive where it is.  What the archive of
# the machine a whole copy was made on holds follows it in the same run, by
# the merge that brings any row the other machine lacks.
#
# Usage:  scripts/sync-task-db.sh user@ip-address [local-project-dir remote-project-dir]
#
# Called by ./sorcar-cloud on every deploy; also useful on its own to refresh a
# running deployment's history — and this machine's — without redeploying.
# Pass the two project directories to keep the History panel's "Workspace" chip
# working (see below); without them the tasks arrive but that chip hides them.
#
# Two passes, in this order:
#
#   1. remote -> here.  src/kiss/scripts/sync_db.py asks the remote what this
#      machine lacks, builds a small delta of just those rows on the remote,
#      brings it here, holds back the tasks still in flight on the remote,
#      re-points the work directories recorded in it at
#      *this* checkout, and merges it into ~/.kiss/history.db in place.  Only
#      the delta crosses the network, neither database is copied or scanned
#      (the history is append-only, and sync_db.py seeks straight to the rows
#      above what the other side holds), and nothing here is deleted or
#      overwritten wholesale: the web apps on both machines keep running
#      throughout.  When this machine has no database at all, the remote
#      takes a consistent snapshot (``VACUUM INTO``; one file that holds the
#      events too, wherever the remote keeps them), which is downloaded in
#      full instead, verified, and put in place.  A remote that several
#      people sign in to cuts the snapshot down to its owner's tasks first.
#   2. here -> remote.  The mirror image: a delta of this machine's rows,
#      minus the tasks still in flight here, its work directories re-pointed
#      at the deployment, merged into the remote's database in place.
#
# Nothing is lost, by construction:
#
#   * sync_db.py only ever inserts rows of the history.  Task ids are unique
#     and a task row is final once its task has ended, so a finished task
#     travels exactly when the other machine does not have its id; a row
#     both machines have is left alone, no row is ever deleted or updated,
#     and no table other than ``task_history``, ``events`` and
#     ``chat_summaries`` is touched.  A task still in flight is the one row
#     that will change -- the web app rewrites it when the task ends -- so
#     neither pass sends one (see src/kiss/scripts/running_tasks.py); it
#     travels on the next sync, finished.  A pass whose in-flight tasks
#     could not be told moves nothing.
#     The writes to existing rows are the web app's own.  One is its schema
#     migration: the two machines may be on different releases, so a column
#     one database lacks is added to it with the other's declaration (as the
#     web app adds it when it opens an older database), and ``is_cron`` is
#     worked out, from the traces a cron run leaves, for the rows written
#     before the column existed.  The other is ``has_events``, the mark a
#     task gets with its first event: a row whose events arrive after it is
#     given it.  Either flag is only ever set, never cleared.
#     ``chat_summaries`` is a cache (one row per chat: a few-word summary and
#     the launch time of the chat's newest task) that is neither append-only
#     nor kept up to date incrementally -- the web app rewrites a chat's row
#     from scratch as its tasks finish and a backfill may rebuild the whole
#     table -- so its rows never travel: once the task rows are merged,
#     sync_db.py recomputes the receiving machine's row of every chat that
#     got a task from that machine's own, now complete, history.
#   * Neither live database is ever rewritten by the relocation step: work
#     directories are translated in the throw-away delta (or snapshot) that
#     travels, and a relocation that fails stops its direction rather than
#     let one machine's paths overwrite the other's.
#   * Pass 1 runs first so that the tasks which ran only on the remote are
#     already safe here before pass 2 touches anything there.
#   * The one destructive operation is pass 2's fallback: replacing the
#     remote's database wholesale.  It only ever runs when nothing can be lost
#     by it — the remote has no database, or none that any reader could get a
#     row out of, or pass 1 has already brought its rows here *and the remote
#     still holds exactly what it held then* -- the same tasks, the same
#     progress on them, the same events -- compared once before the decision and
#     again once the web app there is stopped and nothing can write any more.
#     Anything that happened there in between, down to a single event, is
#     something this machine has never seen, and stops the replacement.
#     A probe that did not run authorises nothing.  Whatever file
#     it replaces is kept as ~/.kiss/history.db.replaced-<time>, complete: the
#     pages that were still only in its -wal are folded into it first, and if
#     they cannot be, that -wal is kept alongside instead.  The events file of
#     a database that has one is kept with it, under the same stamp, as
#     ~/.kiss/events.db.replaced-<time>.  An older backup is
#     never written over, and the tables no sync moves — that machine's own
#     usage counters — are carried from that file into the database which
#     replaced it.
#   * The fallback stops the remote web app, and stopping it kills the task it
#     is running, so it refuses to run while one is: SORCAR_FORCE_RESTART=1
#     says go ahead anyway, and SORCAR_LIVE_TASK_WINDOW sets how recent a
#     task's newest event has to be for the task to count as running (300
#     seconds by default; 0 turns the check off).
#   * What somebody else ran on a machine that several people sign in to
#     stays on that machine.  Its web app keeps, beside the history, a file
#     that says which tasks are its owner's (``own-rows.json``).  A delta
#     carries the owner's tasks alone, and so does every whole copy this
#     script moves: the snapshot of a first download and the upload of the
#     fallback are cut down by sync_db.py on the machine that made them,
#     before any of them travels, and the database they were taken from is
#     left as it is.  The database of such a machine is never replaced
#     either: a file made here could not hold what its other users ran, so
#     the fallback is refused there and rows reach it by the merge alone.
#     Where the file cannot be read, nothing travels on that path.
#   * A pass that could not finish leaves both databases as they were, says so,
#     and makes the script exit non-zero.
#
# The full upload of that fallback has four traps in it, and all four are
# handled here:
#
#   * The live database is a trio — history.db plus its -wal (pages committed
#     but not yet folded into the main file) and -shm (an ephemeral,
#     machine-local index that must never be copied at all).  While an agent
#     runs, all three keep changing, so copying them one after another over a
#     slow link produces a set that never existed at any single instant.
#     ``VACUUM INTO`` instead yields one self-contained file holding one
#     consistent point in time.  It rewrites the whole database, so it is
#     taken only when a whole database has to travel -- never for the delta
#     merge, which reads the live database at one instant on its own.  A
#     database that keeps its events in events.db is two such trios; its
#     events are added to that one file (see "A consistent, self-contained
#     copy of a live database" below).
#   * A kiss-web left running on the remote from an earlier deploy holds the
#     old database open.  Deleting the file underneath it makes it create a
#     fresh empty one; the upload then lands on that same inode, and the first
#     checkpoint afterwards writes that connection's stale, empty view back
#     over it — which is what left the remote History panel nearly blank.  So
#     the remote web app is stopped for the swap and started again afterwards,
#     whether the swap succeeded or not.
#   * A multi-gigabyte upload can be cut short.  The file therefore arrives
#     under a temporary name and is promoted only once it proves to hold
#     exactly the tasks that were sent, so a failed transfer keeps the previous
#     database instead of replacing it with a truncated one -- and the
#     partial file is removed, not left taking the room the next attempt
#     needs.  The room for the upload (it lands beside the database it
#     replaces) is checked before the web app is stopped for it.
#   * Every task remembers the directory it ran in, and the History panel hides
#     tasks from other workspaces by default.  The deployment is this project
#     at a different path, so the recorded directories are re-pointed at it —
#     otherwise the imported history arrives complete and invisible.  The same
#     translation, in reverse, is what pass 1 applies to what it brings back.
#
# Needs python3 here and on the remote, and a SQLite new enough for
# ``VACUUM INTO`` (3.27, released 2019) on both.
set -euo pipefail

info() { printf '\033[0;32m[INFO]\033[0m  %s\n' "$*"; }
step() { printf '\033[0;34m[STEP]\033[0m  %s\n' "$*"; }
warn() { printf '\033[1;33m[WARN]\033[0m  %s\n' "$*"; }
die()  { printf '\033[0;31m[ERR]\033[0m  %s\n' "$*" >&2; exit 1; }

# Quote a value for the remote shell: a project path may hold a space or an
# apostrophe, which would otherwise break — or extend — the command line.
# Everything is wrapped in single quotes, and a single quote inside ends the
# quoting, escapes itself and starts it again.
shquote() {
    printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"
}

TARGET="${1:-}"
LOCAL_DIR="${2:-}"
REMOTE_DIR="${3:-}"
[[ -n "$TARGET" ]] \
    || die "Usage: $0 user@ip-address [local-project-dir remote-project-dir]"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
SYNC_DB="$PROJECT_ROOT/src/kiss/scripts/sync_db.py"
RELOCATE="$PROJECT_ROOT/src/kiss/scripts/relocate_work_dir.py"
CARRY_OVER="$PROJECT_ROOT/src/kiss/scripts/carry_over_tables.py"
RUNNING_TASKS="$PROJECT_ROOT/src/kiss/scripts/running_tasks.py"
FINGERPRINT="$PROJECT_ROOT/src/kiss/scripts/db_fingerprint.py"
LEGACY_TASK_DB="$PROJECT_ROOT/src/kiss/scripts/legacy_task_db.py"
# How recent a task's newest event has to be for the task to count as running,
# which is what stops the fallback from stopping the web app under one.
LIVE_TASK_WINDOW="${SORCAR_LIVE_TASK_WINDOW:-300}"

KISS_DIR="${KISS_HOME:-$HOME/.kiss}"
DB="$KISS_DIR/history.db"
# The database was sorcar.db before version 2026.10.2.  The web app renames
# it the first time it opens the database; a machine that has not started the
# new version yet still holds it under the old name, here and on the remote.
# The old name stays as a symlink to the new one, so a web app still running
# the old version keeps writing to the same file (SQLite resolves the link).
# A machine from the spring of 2026 also holds a history.db from before the
# database was first renamed TO sorcar.db; the helper tells that leftover
# apart by its schema and sets it aside (see src/kiss/scripts/legacy_task_db.py).
RENAMED="$(python3 "$LEGACY_TASK_DB" "$KISS_DIR" adopt)" || die "Could not rename $KISS_DIR/sorcar.db."
[[ -z "$RENAMED" ]] || info "$RENAMED"
# A link that leads to no file this user can see -- to a disk that is not
# there, into a directory that cannot be entered -- is not "no history here
# yet": the download of pass 1 would take the name from the history it leads to.
[[ -f "$DB" || ! -L "$DB" ]] \
    || die "$DB is a link that leads to no file this machine can read. Nothing was synced."
# Where the remote leaves the snapshot pass 1 reads.  Expanded by the remote
# shell, so it is written with a literal $HOME everywhere below.
REMOTE_SNAPSHOT='$HOME/.kiss/history.db.outgoing'

TMP_DIR="$(mktemp -d)"
SNAPSHOT="$TMP_DIR/history.db"
# The helper sync_db.py runs on each delta before merging it, and the files it
# needs (see "What is done to the rows before they travel" below).
PREPARE_DELTA="$TMP_DIR/prepare-delta.sh"
OMIT_LIVE_TASKS="$TMP_DIR/omit-live-tasks.py"
# Run on a whole-database snapshot before it travels (see "What never
# travels" below).
OMIT_PROJECTS="$TMP_DIR/omit-projects.py"
# The Python that knows the files of a task database: put in front of the
# lines that use it, here and on the remote (see "A consistent,
# self-contained copy of a live database" below).
TASK_DB_PY="$TMP_DIR/task-db.py"
export RELOCATE OMIT_LIVE_TASKS RUNNING_TASKS LIVE_TASK_WINDOW

# One exit path for everything that has to be undone, armed before any of it
# happens: an ssh connection can drop after the remote has already acted.
REMOTE_SNAPSHOT_MADE=0
REMOTE_WEB_APP_STOPPED=0
# Set while an upload may have left ~/.kiss/history.db.incoming on the remote
# without the swap having taken it: a transfer cut short -- by the connection,
# or by the disk filling up -- must not leave a file the size of the database
# behind, taking the room the next attempt needs.
REMOTE_INCOMING_MADE=0

# Set when the remote's tasks are known to be here now.  Replacing the
# remote's database is only safe once that has happened, so a pass 1 that
# could not finish has to be able to stop pass 2 from doing it.
PULL_COMPLETE=0
# Set when pass 2's fallback put a whole copy of this machine's database in
# place on the remote (see "What a whole copy leaves behind").
WHOLE_COPY_SENT=0
# What the remote held when pass 1 read it (see
# src/kiss/scripts/db_fingerprint.py).  A wholesale replacement is only as safe
# as that is current: anything that happened there since -- a task started, a
# task carried further, an event written -- is something this machine has never
# seen and the replacement would throw away.
REMOTE_FINGERPRINT_AT_PULL=""
# Set by anything that did not do what it set out to do.  Such a run has not
# synced the two machines, and must not report that it has.
INCOMPLETE=0

# Report a step that failed without giving up on the rest of the sync: the
# other direction, or the other machine, may still have work that can travel.
incomplete() {
    warn "$@"
    INCOMPLETE=1
}

# One sync of a machine's task database at a time.  The remote half keeps two
# scratch files at fixed names (history.db.outgoing and history.db.incoming):
# a second deploy to the same machine would overwrite them, and
# scripts/check-remote-disk-space.sh removes them as leftovers.  A python3 on
# the remote holds flock(2) on ~/.kiss/history.db.sync.lock until its stdin,
# fd 8 of this run, closes (cleanup, or this run dying) or its connection
# drops; the kernel lets go of the lock with the process.
#
# That connection can drop while this run's other commands still get
# through, so the lock alone does not keep a run that lost it off the files.
# The holder writes a token of its own into the lock file, and whoever takes
# the lock next writes over it (a sync its own token, the disk check
# nothing): each remote command of this run on the scratch files starts with
# SYNC_FENCE, which ends it unless the token is still this run's.
SYNC_LOCK_WAIT_TENTHS="${KISS_SYNC_LOCK_WAIT_TENTHS:-6000}"
SYNC_LOCK_PID=""
SYNC_FENCE='exit 1;'
REMOTE_SYNC_LOCK='python3 -c "import fcntl, os, secrets, sys; f = open(os.path.expanduser(\"~/.kiss/history.db.sync.lock\"), \"a\"); fcntl.flock(f, fcntl.LOCK_EX); token = secrets.token_hex(8); f.truncate(0); f.write(token); f.flush(); print(\"held\", token, flush=True); sys.stdin.read()"'
# The web app this run stopped is started again under the lock, after this
# run let go of it: a sync that took the lock over may be between stopping
# the app and swapping the database in, and the start waits for it to end
# (at most WAIT seconds) instead of opening the database under its swap.
REMOTE_START_WEB_APP='python3 -c "import fcntl, os, signal, subprocess; signal.alarm(int(os.environ[\"WAIT\"])); f = open(os.path.expanduser(\"~/.kiss/history.db.sync.lock\"), \"a\"); fcntl.flock(f, fcntl.LOCK_EX); signal.alarm(0); subprocess.run([\"systemctl\", \"--user\", \"start\", \"kiss-web.service\"], capture_output=True)"'

# Take the remote's sync lock, waiting for another deploy's sync to end for
# at most SYNC_LOCK_WAIT_TENTHS tenths of a second.  False when the lock is
# not held: the remote is busy, out of reach, or has no python3.
hold_sync_lock() {
    local tenths answer
    mkfifo "$TMP_DIR/sync-lock.in"
    ssh "$TARGET" 'mkdir -p "$HOME/.kiss" && '"$REMOTE_SYNC_LOCK" \
        < "$TMP_DIR/sync-lock.in" > "$TMP_DIR/sync-lock.out" 2>/dev/null &
    SYNC_LOCK_PID=$!
    exec 8> "$TMP_DIR/sync-lock.in"
    for (( tenths = 0; tenths < SYNC_LOCK_WAIT_TENTHS; tenths++ )); do
        answer="$(cat "$TMP_DIR/sync-lock.out" 2>/dev/null)"
        if [[ "$answer" =~ ^held\ ([0-9a-f]+)$ ]]; then
            SYNC_FENCE='[ "$(cat "$HOME/.kiss/history.db.sync.lock")" = '"${BASH_REMATCH[1]}"' ] || exit 1;'
            return 0
        fi
        kill -0 "$SYNC_LOCK_PID" 2>/dev/null || return 1
        sleep 0.1
    done
    warn "Another deploy has been syncing the task database on $TARGET for" \
         "$(( SYNC_LOCK_WAIT_TENTHS / 10 )) s."
    return 1
}

cleanup() {
    if (( REMOTE_SNAPSHOT_MADE )); then
        ssh "$TARGET" "$SYNC_FENCE rm -f \"$REMOTE_SNAPSHOT\"" >/dev/null 2>&1 \
            || warn "Could not remove $TARGET:$REMOTE_SNAPSHOT — delete it by hand."
    fi
    if (( REMOTE_INCOMING_MADE )); then
        ssh "$TARGET" "$SYNC_FENCE"' rm -f "$HOME/.kiss/history.db.incoming"' >/dev/null 2>&1 \
            || warn "Could not remove $TARGET:~/.kiss/history.db.incoming — delete it by hand."
    fi
    if [[ -n "$SYNC_LOCK_PID" ]]; then
        exec 8>&-
        kill "$SYNC_LOCK_PID" 2>/dev/null || true
    fi
    if (( REMOTE_WEB_APP_STOPPED )); then
        ssh "$TARGET" "WAIT=$(( SYNC_LOCK_WAIT_TENTHS / 10 + 1 )) $REMOTE_START_WEB_APP" \
            || warn "Could not start the web app on $TARGET — start it by hand."
    fi
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

# ---------------------------------------------------------------------------
# A consistent, self-contained copy of a live database
#
# A whole database travels as one file, whichever release wrote it.  One that
# is one file, history.db, is copied by ``VACUUM INTO``.  A release that keeps
# the events in a file of their own (events.db beside history.db, see
# src/kiss/agents/sorcar/db_files.py) has a database of two files, each
# written on its own, so its copy is made in two steps: the history file by
# ``VACUUM INTO``, and then the tables of the events file, added to that copy
# with the ids and the indexes they have and with the declaration ``events``
# has in a database that is one file.  The result is such a database: every
# script and every release reads it as one, and a release that keeps two
# files makes two of it when it opens it.  It holds the live pair only: what
# the daily pass moved to the archive (history.old.db and events.old.db)
# stays on its machine.
#
# The two steps read one moment.  This process takes the write lock of both
# files before the first and holds them until the second has its view of the
# events file, so no transaction is committed to either file in between: the
# tasks of the copy and the events added to it are as they were together.  A
# journal replayed between the steps rewrites the events of a finished task,
# and would otherwise leave the row of before it beside the events of after
# it.  Writers wait for as long as the history file takes to copy -- the small
# one of the two, the events are not in it -- and no longer: the events are
# copied from that view once the locks are released.
#
# No event is copied whose task is not in the copy.  Events without a task row
# are a state the database is in every day: those a task wrote after the daily
# pass archived it, and those of a deleted task that are not purged yet.
#
# timeout: an agent may be writing to the same database, and the snapshot only
# needs to wait out its current commit.
# ---------------------------------------------------------------------------
cat > "$TASK_DB_PY" <<'PY'
"""The files of a task database, for the Python this script runs here and on the remote."""
import os
import pathlib
import sqlite3
import sys
import time

# What ``events`` is declared as in a database that is one file.
EVENTS_DDL = """CREATE TABLE events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL REFERENCES task_history(id),
    seq INTEGER NOT NULL,
    event_json TEXT NOT NULL,
    timestamp REAL NOT NULL
)"""


def events_file(history):
    """The events file of the history file *history* (events_db_path of db_files.py)."""
    if os.path.islink(history):
        history = os.path.realpath(history)
    folder, name = os.path.split(history)
    if name.startswith("history"):
        return os.path.join(folder, "events" + name[len("history"):])
    return os.path.join(folder, name + ".events")


def read_only(path):
    """The file: URI that opens *path* read-only.

    as_uri() escapes the path, so that a '#', '?' or '%' in it stays part of
    the file's name instead of starting the URI's fragment, its query or an
    escape.
    """
    return pathlib.Path(path).absolute().as_uri() + "?mode=ro"


def tables(con, schema="main", kind="table"):
    """The names of the tables (of the indexes, for *kind* ``index``) of the database *con* knows as *schema*."""
    return {row[0] for row in con.execute(
        f"SELECT name FROM {schema}.sqlite_master WHERE type = ?", (kind,))}


def opened(uri):
    """A connection by the file: URI *uri* that has read its database, and so has its files open."""
    con = sqlite3.connect(uri, uri=True)
    try:
        con.execute("PRAGMA schema_version").fetchone()
    except sqlite3.Error:
        con.close()
        raise
    return con


def lacks_its_wal(path):
    """Whether *path* is a WAL database with no -wal file, and with no journal to roll back."""
    path = os.path.realpath(path)  # SQLite keeps both beside the file a link leads to
    try:
        with open(path, "rb") as file:
            header = file.read(20)
    except OSError:
        return False
    return header[18:] == b"\x02\x02" and not (
        os.path.lexists(path + "-wal") or os.path.lexists(path + "-journal"))


def connect_read_only(path):
    """A connection that can only read the database file *path*, and has read it.

    SQLite reads a WAL database through its -wal file, and a read-only
    connection creates an empty one where there is none: the last program to
    close the database deleted it.  The SQLite of the python3 a Mac comes with
    does not, and cannot open such a database ("unable to open database
    file"), which says nothing about the database.  There a connection that
    may write reads once, which has SQLite create the file, and is closed once
    the read-only one is open beside it.  It runs nothing else and is not the
    last to close, so it folds no -wal in and deletes none; and it is opened
    only where there is no -wal whose rows it could move and no journal it
    could roll back.
    """
    uri = pathlib.Path(path).absolute().as_uri()
    try:
        return opened(uri + "?mode=ro")
    except sqlite3.OperationalError:
        if not lacks_its_wal(path):
            raise
    creator = opened(uri + "?mode=rw")
    try:
        return opened(uri + "?mode=ro")
    finally:
        creator.close()


def tables_of(path, kind="table"):
    """The names of the tables (of the indexes, for *kind* ``index``) of the database file *path*."""
    con = connect_read_only(path)
    try:
        return tables(con, kind=kind)
    finally:
        con.close()


def take_write_locks(live):
    """Take the write lock of every file of *live*, never waiting for one while holding another.

    A writer that locks the same files in another order is then kept waiting
    by this process only while it holds them all, never while it waits for one.
    """
    live.execute("PRAGMA busy_timeout = 0")
    deadline = time.monotonic() + 60
    while True:
        try:
            live.execute("BEGIN IMMEDIATE")
            return
        except sqlite3.OperationalError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)


def add_events(copy):
    """Give *copy* the tables of ``ev``, for the tasks it holds.

    Run in one transaction of *copy*, the connection of a copy of the history
    file that has the events file attached as ``ev`` (see snapshot).
    """
    # The index that keeps a release which knows one file only from creating
    # the table in a history file: this file is to hold the table.
    copy.execute("DROP INDEX IF EXISTS main.events")
    declared = copy.execute(
        "SELECT name, sql FROM ev.sqlite_master"
        " WHERE type = 'table' AND name NOT LIKE 'sqlite_%'").fetchall()
    if "events" not in {name for name, _ in declared}:
        raise SystemExit("the events file holds no events table")
    for name, sql in declared:
        table = '"%s"' % name.replace('"', '""')
        copy.execute(EVENTS_DDL if name == "events" else sql)
        columns = {row[1] for row in copy.execute(f"PRAGMA ev.table_info({table})")}
        # The plus keeps the scan in the order of the rows, which is the order
        # they are best written in; all but a few of them are copied.
        of_a_task_copied = (" WHERE +task_id IN (SELECT id FROM main.task_history)"
                            if "task_id" in columns else "")
        copy.execute(f"INSERT INTO main.{table} SELECT * FROM ev.{table}" + of_a_task_copied)
    for (sql,) in copy.execute(
            "SELECT sql FROM ev.sqlite_master"
            " WHERE type = 'index' AND sql IS NOT NULL").fetchall():
        copy.execute(sql)
    # The ids the events file has given out, so that the next one is new here too.
    if "sqlite_sequence" in tables(copy, "ev"):
        copy.execute(
            "DELETE FROM main.sqlite_sequence WHERE name IN (SELECT name FROM ev.sqlite_sequence)")
        copy.execute("INSERT INTO main.sqlite_sequence SELECT name, seq FROM ev.sqlite_sequence")


def snapshot(database, target):
    """Copy the live task database *database* to the one file *target*, complete in itself."""
    for suffix in ("", "-journal", "-wal", "-shm"):  # what a run that died left
        if os.path.lexists(target + suffix):
            os.unlink(target + suffix)
    live = sqlite3.connect(database, timeout=60, isolation_level=None)
    events = events_file(database)
    one_file = "events" in tables(live)
    two_files = not one_file and os.path.isfile(events)
    if two_files:
        # Held from before the history file is copied until the events file
        # is seen: what is read of the two is then of one moment.
        locks = sqlite3.connect(database, isolation_level=None)
        locks.execute("ATTACH DATABASE ? AS ev", (events,))
        take_write_locks(locks)
    live.execute("VACUUM INTO ?", (target,))
    if one_file and "events" not in tables_of(target):
        # The web app gave the events their file between the two looks at the
        # database: the copy is its history file alone, taken without a lock.
        raise SystemExit("the database became two files while it was copied; sync again")
    if two_files:
        copy = sqlite3.connect(pathlib.Path(target).absolute().as_uri(),
                               uri=True, isolation_level=None)
        copy.execute("ATTACH DATABASE ? AS ev", (read_only(events),))
        copy.execute("BEGIN")
        copy.execute("SELECT count(*) FROM ev.sqlite_master").fetchone()
        locks.close()
        add_events(copy)
        copy.execute("COMMIT")
        copy.close()
    live.close()
PY

snapshot_local_db() {
    { cat "$TASK_DB_PY"; echo 'snapshot(sys.argv[1], sys.argv[2])'; } \
        | python3 - "$DB" "$SNAPSHOT"
}

# ---------------------------------------------------------------------------
# What the two sides have
#
# A delta merge needs a database with the two history tables (task_history
# and events, the latter in the events file where the database has one;
# chat_summaries is optional and skipped where absent) on the
# receiving end.  A missing or unreadable one (first deploy, torn earlier upload) or a
# database without those tables is reported here and decides both passes:
# pass 1 has nothing to bring back, and pass 2 falls back to a full upload.
#
# ``unreadable`` is what SQLite itself calls no database or a damaged one, and
# nothing else.  A file it could not get into -- one that cannot be opened, is
# locked, or waits for a writer to roll a journal back -- may hold every task
# of that machine: the probe says ``cannot read``, the file and SQLite's
# reason, and the sync ends there with both databases as they were.  A name
# that cannot be followed (a link to a disk that is not there, or into a
# directory that cannot be entered) gets the same answer: ``missing`` is a
# name that nothing has.  So does a history whose events file is gone: the
# history file says that its events are in the file beside it (the index the
# web app leaves under the name ``events``) and holds every task of that
# machine with what it cost.  The web app makes the file again when it
# starts, and the next sync merges both ways; replacing such a database would
# leave its tasks in a backup nobody looks at.
#
# ``unknown`` -- the probe itself did not run, so this says nothing about what
# is on the remote -- is deliberately a state of its own: a dropped connection
# must never be read as "there is nothing there to lose".
# ---------------------------------------------------------------------------
step "Looking at the task database on $TARGET ..."
# A remote that has not started version 2026.10.2 yet still holds the
# database as sorcar.db: it is renamed first (as this machine's was above), so
# that the probe and both passes look at the file that holds the history.
if ! hold_sync_lock; then
    REMOTE_DB_STATE=unknown
elif REMOTE_RENAMED="$(ssh "$TARGET" 'python3 - "$HOME/.kiss" adopt' < "$LEGACY_TASK_DB" 2>/dev/null)"; then
    [[ -z "$REMOTE_RENAMED" ]] || info "$TARGET: $REMOTE_RENAMED"
    REMOTE_DB_STATE="$(cat "$TASK_DB_PY" - <<'PY' | ssh "$TARGET" 'python3 -' 2>/dev/null || echo unknown
import stat

path = os.path.expanduser("~/.kiss/history.db")
# Said after the state: whether a file that says whose the tasks are lies
# beside the history (see "Whose rows a whole copy holds" below).
rule = " rule" if os.path.lexists(os.path.join(os.path.dirname(path), "own-rows.json")) else ""


def is_file(file):
    """Whether *file* is a regular file; a name that cannot be followed ends the probe."""
    try:
        return stat.S_ISREG(os.stat(file).st_mode)
    except OSError as error:
        if not os.path.lexists(file):
            return False
        print(f"cannot read {file}: {error.strerror}")
        raise SystemExit


if not is_file(path):
    print("missing" + rule)
    raise SystemExit


def tables_or_answer(file, kind="table"):
    """The tables of *file*; where SQLite cannot read it, the answer that says so ends the probe."""
    try:
        return tables_of(file, kind)
    except sqlite3.Error as error:
        # "file is not a database" and "database disk image is malformed" are
        # raised as DatabaseError itself; what could not be opened or was
        # locked is raised as a subclass of it.
        if type(error) is sqlite3.DatabaseError:
            print("unreadable" + rule)
        else:
            print(f"cannot read {file}: {error}")
        raise SystemExit


found = tables_or_answer(path)
if "events" not in found:
    if is_file(events_file(path)):
        # A release that keeps the events in a file of their own: the table is
        # there, or the database has none for a merge to write to.  An events
        # file that cannot be read is said as a history file that cannot be.
        found |= tables_or_answer(events_file(path)) & {"events"}
    elif "events" in tables_or_answer(path, "index"):
        # The history says its events are in the file beside it, and no such
        # file is there: its tasks are, all of them.
        print(f"cannot read {events_file(path)}: the history beside it keeps its events in"
              " this file, which is missing; the web app there makes a new one when it starts")
        raise SystemExit
print(("ok" if {"task_history", "events"} <= found else "incompatible") + rule)
PY
)"
else
    REMOTE_DB_STATE=unknown
fi
if [[ "$REMOTE_DB_STATE" == "cannot read "* ]]; then
    # The first line is the answer; a connection that died after it left more.
    REMOTE_DB_STATE="${REMOTE_DB_STATE%%$'\n'*}"
    die "Could not read the task database on $TARGET (${REMOTE_DB_STATE#cannot read })." \
        "It may hold tasks, so it was left as it is and nothing was synced."
fi
# Set when the remote keeps a file beside its history that says whose the
# tasks are: several people may use that machine.
REMOTE_HAS_RULE=0
if [[ "$REMOTE_DB_STATE" == *" rule" ]]; then
    REMOTE_HAS_RULE=1
    REMOTE_DB_STATE="${REMOTE_DB_STATE% rule}"
fi
# A connection that dies mid-command can leave a line of output behind before
# the "unknown" appended above, so only a whole, recognised answer counts as
# one: anything else is an answer that never arrived.
REMOTE_DB_STATE="$(printf '%s' "$REMOTE_DB_STATE" | tr -d '[:space:]')"
case "$REMOTE_DB_STATE" in
    ok|missing|unreadable|incompatible) ;;
    *) REMOTE_DB_STATE=unknown ;;
esac

# ---------------------------------------------------------------------------
# What never travels
#
# The projects of the Projects page are a machine's own: the ``projects``
# table, whose settings can hold API keys, and the project each chat is in
# (``chat_summaries.project_id``).  A delta holds neither.  A snapshot is a
# copy of the whole database, so this helper takes both out of it, on the
# machine that made it, before it is sent anywhere -- here for the fallback's
# upload, on the remote for a first sync's download.  ``secure_delete`` has
# the deleted rows overwritten with zeros; without it their bytes, keys
# included, would stay in the file's free pages.
#
# So is what the people who sign in to a machine share with each other
# (``shares``): the other machine has guests of its own, and a grant that
# travelled would let in, there, somebody its owner never shared the chat
# with.  Whose each chat is (``chat_owners``) goes with it, the table and
# not just its rows: the web app takes a table it finds to be complete, and
# gives a database without one a row per chat from the user of the chat's
# first task, which is what a delta's chats get as well (sync_db.py).
#
# So are the messages that wait in a shared chat for its owner's answer
# (``write_requests``): each is kept under who wrote it on its machine, and
# "the owner of this machine" is another person on the next one, where the
# message would wait as that owner's -- in the place of one of their own,
# since a chat holds one per sender.
#
# So are a machine's scheduled jobs (``cron``, the rows of ``kiss-cron``):
# a job that travelled would fire on both machines.  The machine a database
# is replaced on gets its own jobs and waiting messages back from the copy
# the replacement kept (carry_over_tables.py).
# ---------------------------------------------------------------------------
cat > "$OMIT_PROJECTS" <<'PY'
"""Take what is the sending machine's own out of the snapshot named by argv[1].

Its projects, its shares, its waiting messages and its jobs.
"""
import sqlite3
import sys

con = sqlite3.connect(sys.argv[1], timeout=60)
con.execute("PRAGMA secure_delete = ON")
with con:
    if con.execute("PRAGMA table_info(projects)").fetchall():
        con.execute("DELETE FROM projects")
    if any(c[1] == "project_id" for c in con.execute("PRAGMA table_info(chat_summaries)")):
        con.execute("UPDATE chat_summaries SET project_id = ''")
    for table in ("shares", "write_requests", "cron"):
        if con.execute(f"PRAGMA table_info({table})").fetchall():
            con.execute(f"DELETE FROM {table}")
    con.execute("DROP TABLE IF EXISTS chat_owners")
con.close()
PY

# ---------------------------------------------------------------------------
# Whose rows a whole copy holds
#
# A machine that several people sign in to keeps what each of them ran apart,
# and its web app leaves beside the history, in ``own-rows.json``, which of
# the tasks are its owner's (see src/kiss/scripts/sync_db.py).  A delta holds
# the owner's tasks alone.  A snapshot is a copy of the whole database, so
# sync_db.py cuts it down to what a delta would carry, on the machine that
# made it, before it is sent anywhere -- on the remote for a first sync's
# download, here for the fallback's upload -- and never touches the database
# the snapshot was taken from.  It answers ``one`` where every task is the
# owner's, and ``several`` with the number of tasks kept and the number taken
# out where it cut the copy down.  That is the first thing done to a snapshot:
# the helper above, which changes rows, then runs on the owner's alone, and a
# trigger that somebody left in the history has gone with the cut before it
# could note another user's row in a table that travels.
#
# This script does not read that file.  It looks whether one is there -- the
# commands it sends to the remote anyway say so (the probe above, the
# snapshot of a first sync, the stop of the web app before a replacement) --
# and only then asks sync_db.py, so a machine without the file is synced by
# the very commands that synced it before.
# Where the file is there and nothing can go by it (it is damaged, or
# sync_db.py is missing from this checkout), the copy does not travel.
# ---------------------------------------------------------------------------
own_rows_only() {
    [[ -f "$SYNC_DB" ]] && python3 "$SYNC_DB" --own-rows-only "$@"
}

# ---------------------------------------------------------------------------
# What is done to the rows before they travel
#
# sync_db.py builds a delta holding just the rows the other machine lacks and,
# told so with --edit-delta, runs this helper on it before merging it -- on
# this machine, whichever way the rows are going.  The fallback runs the same
# helper on the whole snapshot it uploads.  Two things happen to the file,
# never to a live database:
#
#   * The tasks in flight on the sending machine are held back: their rows
#     (and events) are deleted from the file.  A task's row is written when
#     the task starts and rewritten when it ends, and the merge only ever
#     adds rows, so a copy taken in between would stay unfinished on the
#     other machine for good (a deployment can itself be a task here, and
#     the remote runs its cron jobs while a deploy syncs it).  Which rows
#     those are is read off the file itself -- src/kiss/scripts/running_tasks.py
#     sees a task that still carries the web app's placeholder result or
#     whose events in the file are younger than SORCAR_LIVE_TASK_WINDOW --
#     so a task that started after this run began is held back too, not
#     only those a probe saw earlier.  Completed tasks travel, and so do
#     interrupted ones once the web app has written their end; a task held
#     back travels on the next sync after it finishes.  A file the probe
#     cannot read stops the direction: the only other reading, "nothing is
#     in flight", is the one that sends an unfinished row.  A whole
#     snapshot also holds the sending daemon's account of sub-agents on
#     other machines; of that account, what belongs to a row held back
#     stays behind with it (see the helper).
#   * Work directories recorded under the sending checkout are re-pointed at
#     the receiving one, so the History panel there shows the tasks instead
#     of filtering them out.  A failure here stops the direction it belongs
#     to -- rows carrying the sending machine's paths would hide tasks that
#     were visible before -- and nothing has been sent at that point, so
#     refusing costs only this run: the helper exits non-zero and sync_db.py
#     merges nothing.
#
# Both are files rather than functions because sync_db.py runs the helper as a
# command of its own.
# ---------------------------------------------------------------------------
cat > "$OMIT_LIVE_TASKS" <<'PY'
"""Delete the tasks running_tasks.py lists on stdin, with their events; print how many.

The first line of stdin is running_tasks.py's count (``unknown`` when it
could not read the file: that is an error here), the rest ``<id> <age>``.

A whole snapshot holds the sending daemon's records of sub-agents on other
machines too (``remote_subtasks``): each is the baseline that daemon charges
growth over, to the record's parent and to the rows above it.  A row held
back arrives by a later sync with that growth in it, so the record of a task
under one stays behind as well: with it, the receiving daemon would charge
the row the same growth again.  So do the late charges a held-back row holds
(``remote_charges``).  A delta has neither table.
"""
import sqlite3
import sys

lines = [line.rstrip("\n") for line in sys.stdin if line.rstrip("\n")]
if not lines or not lines[0].isdigit():
    raise SystemExit(f"omit-live-tasks: running_tasks.py gave no answer: {lines[:1]}")
task_ids = [line.rsplit(" ", 1)[0] for line in lines[1:]]
if not task_ids:
    print(0)
    raise SystemExit(0)
con = sqlite3.connect(sys.argv[1], timeout=60)
try:
    con.execute("CREATE TEMP TABLE unfinished_tasks(id TEXT PRIMARY KEY)")
    con.executemany("INSERT INTO unfinished_tasks(id) VALUES (?)",
                    ((task_id,) for task_id in task_ids))
    con.execute("DELETE FROM events WHERE task_id IN (SELECT id FROM unfinished_tasks)")
    parents = {
        table: "parent_task_id" in {row[1] for row in con.execute(f"PRAGMA table_info({table})")}
        for table in ("task_history", "remote_subtasks", "remote_charges")
    }
    if parents["task_history"] and parents["remote_subtasks"]:
        con.execute(
            "DELETE FROM remote_subtasks WHERE parent_task_id IN ("
            "WITH RECURSIVE under(id) AS (SELECT id FROM unfinished_tasks"
            " UNION SELECT t.id FROM task_history t JOIN under u ON t.parent_task_id = u.id)"
            " SELECT id FROM under)")
    if parents["remote_charges"]:
        con.execute(
            "DELETE FROM remote_charges WHERE parent_task_id IN (SELECT id FROM unfinished_tasks)")
    removed = con.execute(
        "DELETE FROM task_history WHERE id IN (SELECT id FROM unfinished_tasks)").rowcount
    con.commit()
    print(removed)
finally:
    con.close()
PY

cat > "$PREPARE_DELTA" <<'SH'
#!/bin/bash
# Usage: prepare-delta.sh FILE FROM_DIR TO_DIR
# Shape the rows about to travel, in the file that carries them (see
# "What is done to the rows before they travel" in sync-task-db.sh).
set -euo pipefail
file="$1" from_dir="$2" to_dir="$3"
info() { printf '\033[0;32m[INFO]\033[0m  %s\n' "$*"; }
warn() { printf '\033[1;33m[WARN]\033[0m  %s\n' "$*"; }
if ! removed="$(python3 "$RUNNING_TASKS" "$file" "$LIVE_TASK_WINDOW" --unfinished \
                    | python3 "$OMIT_LIVE_TASKS" "$file")"; then
    warn "Could not tell which of the rows about to travel belong to tasks still" \
         "in flight — nothing was sent."
    exit 1
fi
(( removed == 0 )) \
    || info "Held back $removed task(s) still in flight; they sync once they finish."
[[ -n "$from_dir" && -n "$to_dir" ]] || exit 0
if ! moved="$(python3 "$RELOCATE" "$file" "$from_dir" "$to_dir")"; then
    warn "Could not re-point the recorded work directories from $from_dir to $to_dir" \
         "— nothing was sent."
    exit 1
fi
(( moved == 0 )) || info "Re-pointed $moved task(s) from $from_dir to $to_dir."
SH

# The --edit-delta command for one direction: the helper above, its arguments
# quoted for the shell sync_db.py hands the command to, with sync_db.py's
# ``{}`` standing for the delta.
prepare_delta_command() {
    local from_dir="$1" to_dir="$2"
    printf 'bash %s {} %s %s' "$(shquote "$PREPARE_DELTA")" \
        "$(shquote "$from_dir")" "$(shquote "$to_dir")"
}

# Nothing travels between two checkouts' paths without the script that
# translates them: with it missing, rows would arrive carrying paths the
# receiving machine does not recognise, hidden from its History panel.
relocation_ready() {
    [[ -n "$LOCAL_DIR" && -n "$REMOTE_DIR" && ! -f "$RELOCATE" ]] || return 0
    incomplete "$RELOCATE is missing — refusing to sync work directories" \
               "this machine does not recognise."
    return 1
}

# What the remote's database holds, in one line, for comparing two moments in
# time (see src/kiss/scripts/db_fingerprint.py).  Empty means the question was
# not answered -- which no caller may read as "nothing has changed".
remote_fingerprint() {
    local path="$1" answer
    [[ -f "$FINGERPRINT" ]] || return 0
    answer="$(ssh "$TARGET" "python3 - \"$path\"" < "$FINGERPRINT" 2>/dev/null \
        | head -1 || true)"
    # Six counts and the digest of the task rows.  Anything else -- a python
    # traceback, a login banner, a shell's "command not found" -- is not an
    # answer, and must not be compared with one.
    [[ "$answer" =~ ^[0-9]+([[:space:]]+[0-9.eE+-]+){5}[[:space:]]+[0-9a-f]+$ ]] \
        || return 0
    printf '%s' "$answer"
}

# A read-only open names its database in a file: URI.  as_uri() escapes the
# path, so that a '#', '?' or '%' in it stays part of the file's name instead
# of starting the URI's fragment, its query or an escape.
count_tasks() {
    python3 -c 'import pathlib, sqlite3, sys
con = sqlite3.connect(pathlib.Path(sys.argv[1]).absolute().as_uri() + "?mode=ro", uri=True)
print(con.execute("SELECT count(*) FROM task_history").fetchone()[0])' "$1"
}

# ---------------------------------------------------------------------------
# Pass 1: bring back what ran on the remote
#
# sync_db.py reads the remote's live database at one instant and brings back
# only the rows this machine lacks; the tasks still in flight there are held
# back and the work directories in that delta are re-pointed here before it
# is merged.  sync_db.py matches tasks by their unique id, so a repeated sync
# moves nothing -- except a deletion made on either machine since, which it
# carries out on the other (see src/kiss/scripts/sync_db.py).
# ---------------------------------------------------------------------------
pull_from_remote() {
    if [[ ! -f "$DB" ]]; then
        download_remote_db
        if (( PULL_COMPLETE )); then merge_remote_archive; fi
        return 0
    fi
    relocation_ready || return 0
    if [[ ! -f "$SYNC_DB" ]]; then
        incomplete "$SYNC_DB is missing — $TARGET's tasks were left there."
        return 0
    fi
    # What the remote holds, for pass 2's fallback to compare against.  Taken
    # before the rows travel: whatever is written there from this instant on
    # may or may not have come here, so it counts as a change -- the safe
    # side to err on.
    REMOTE_FINGERPRINT_AT_PULL="$(remote_fingerprint '$HOME/.kiss/history.db')"
    step "Merging $TARGET's tasks into $DB ..."
    if python3 "$SYNC_DB" "$TARGET:~/.kiss/history.db" "$DB" \
            --edit-delta "$(prepare_delta_command "$REMOTE_DIR" "$LOCAL_DIR")"; then
        info "This machine's task database now holds $TARGET's tasks too."
        PULL_COMPLETE=1
    else
        incomplete "Could not merge $TARGET's tasks into $DB — they were left there." \
                   "This machine's own history is untouched."
    fi
}

# ---------------------------------------------------------------------------
# What a whole copy leaves behind
#
# A whole copy holds the rows of a machine's live files (see "A consistent,
# self-contained copy of a live database" above): the tasks of the chats that
# machine moved to its archive, and what they cost, are not in it.  sync_db.py
# reads a source's archive like its live files, so where the machine the copy
# was made on has one, the merge follows the copy and brings what it left
# there.  What the copy brought is in place either way (a first download that
# found a database made here meanwhile was merged into it), and what it
# decided stays decided (PULL_COMPLETE and the fingerprint pass 2's fallback
# compares against are the copy's): a merge that cannot run or fails leaves
# the archive's tasks for the next sync, and the run says that the two
# machines are not in sync yet.
# ---------------------------------------------------------------------------
merge_remote_archive() {
    local there
    # Only "no" is an answer: a connection that dropped says nothing, and the
    # merge then says what it could not do.
    there="$(ssh "$TARGET" '[ -f "$HOME/.kiss/history.old.db" ] && echo yes || echo no' \
                 2>/dev/null | tr -d '[:space:]' || true)"
    [[ "$there" != "no" ]] || return 0
    step "Merging what $TARGET keeps in its archive into $DB ..."
    if [[ ! -f "$SYNC_DB" ]] || ! python3 "$SYNC_DB" "$TARGET:~/.kiss/history.db" "$DB" \
            --edit-delta "$(prepare_delta_command "$REMOTE_DIR" "$LOCAL_DIR")"; then
        incomplete "Could not bring here what $TARGET keeps in its archive" \
                   "— those tasks were left there."
    fi
}

merge_local_archive() {
    [[ -f "$KISS_DIR/history.old.db" ]] || return 0
    step "Merging what this machine keeps in its archive into $TARGET:~/.kiss/history.db ..."
    if [[ ! -f "$SYNC_DB" ]] || ! python3 "$SYNC_DB" "$DB" "$TARGET:~/.kiss/history.db" \
            --edit-delta "$(prepare_delta_command "$LOCAL_DIR" "$REMOTE_DIR")"; then
        incomplete "Could not send $TARGET what this machine keeps in its archive" \
                   "— those tasks were left here."
    fi
}

# ---------------------------------------------------------------------------
# Pass 1, first time on this machine: no database to merge into, so take the
# remote's database whole.  The remote snapshots it (``VACUUM INTO``, so a
# running web app there is not disturbed), re-points the work directories in
# the snapshot at this checkout, and the snapshot is downloaded, verified,
# relieved of the tasks still in flight on the remote, and put in place.  A
# database that appeared meanwhile (a web app starting up as this ran) is
# merged into rather than replaced.
# ---------------------------------------------------------------------------
# The snapshot holds its events itself.  What is found here without a history
# file is not this database's: an events file, which the web app would take
# for the events of the tasks arriving, and the -wal and -shm of a history
# file that is gone, which SQLite would read into the file arriving.  Each is
# renamed with replaced-<time> after the name of its database
# (events.db.replaced-<time>, history.db.replaced-<time>-wal), never deleted
# -- a -wal and -shm before their file, so that no file is ever left beside a
# -wal that is not its own.  A rename that fails puts back the ones made, and
# so does a snapshot that cannot be put in place (put_orphans_back): no file
# is left without the ones it had beside it.
ORPHANS_STAMP=""
set_orphans_aside() {
    local name suffix
    ORPHANS_STAMP="replaced-$(date -u +%Y%m%dT%H%M%SZ)"
    # Never over what was kept before under one of the names of this second.
    while [[ -n "$(ls -d -- "$DB.$ORPHANS_STAMP"{,-wal,-shm} \
                         "$KISS_DIR/events.db.$ORPHANS_STAMP"{,-wal,-shm} 2>/dev/null)" ]]; do
        ORPHANS_STAMP="$ORPHANS_STAMP+"
    done
    for name in "$DB" "$KISS_DIR/events.db"; do
        for suffix in -wal -shm ""; do
            # Not what has the history file's own name: the snapshot goes there.
            [[ "$name$suffix" != "$DB" && -e "$name$suffix" ]] || continue
            mv "$name$suffix" "$name.$ORPHANS_STAMP$suffix" || { put_orphans_back; return 1; }
        done
    done
}

put_orphans_back() {
    local name suffix
    for name in "$KISS_DIR/events.db" "$DB"; do
        for suffix in "" -wal -shm; do
            [[ "$name$suffix" != "$DB" && -e "$name.$ORPHANS_STAMP$suffix" ]] || continue
            mv "$name.$ORPHANS_STAMP$suffix" "$name$suffix" || true
        done
    done
}

download_remote_db() {
    local expected got held applied own left kept incoming="$TMP_DIR/incoming.db"
    # The snapshot's number of tasks, and whether the remote says whose they are.
    local counted='^[0-9]+( rule)?$'
    step "Snapshotting the task database on $TARGET ..."
    REMOTE_SNAPSHOT_MADE=1
    if ! expected="$(ssh "$TARGET" "$SYNC_FENCE python3 -" < "$TMP_DIR/remote-snapshot.py")" \
            || [[ ! "$expected" =~ $counted ]]; then
        incomplete "Could not snapshot the task database on $TARGET" \
                   "(no space in ~/.kiss, or a stuck writer?) — nothing brought back."
        return 0
    fi
    # Several people may use the remote: its snapshot is cut down to its
    # owner's tasks there, before any of it comes here and before anything
    # else is done to it (see "Whose rows a whole copy holds").
    if [[ "$expected" == *" rule" ]]; then
        expected="${expected% rule}"
        if ! own="$(own_rows_only "$TARGET:~/.kiss/history.db" \
                        "$TARGET:~${REMOTE_SNAPSHOT#\$HOME}")"; then
            incomplete "Could not tell which of the tasks on $TARGET are its owner's" \
                       "— nothing brought back, so what other people ran there stays there."
            return 0
        fi
        if [[ "$own" == several* ]]; then
            read -r _ expected left <<< "$own"
            info "$left task(s) that other people ran on $TARGET stay there:" \
                 "only its owner's tasks travel."
        fi
    fi
    if ! ssh "$TARGET" "$SYNC_FENCE python3 - \"$REMOTE_SNAPSHOT\"" < "$OMIT_PROJECTS"; then
        incomplete "Could not take $TARGET's projects out of its snapshot" \
                   "— nothing brought back, so their API keys stay there."
        return 0
    fi
    # What the snapshot holds is exactly what travels, so pass 2's fallback
    # compares against the snapshot's fingerprint.
    REMOTE_FINGERPRINT_AT_PULL="$(remote_fingerprint "$REMOTE_SNAPSHOT")"
    relocation_ready || return 0
    if [[ -n "$LOCAL_DIR" && -n "$REMOTE_DIR" ]] \
            && ! ssh "$TARGET" "$SYNC_FENCE python3 - \"$REMOTE_SNAPSHOT\" $(shquote "$REMOTE_DIR") \
                $(shquote "$LOCAL_DIR")" < "$RELOCATE" >/dev/null; then
        incomplete "Could not re-point $TARGET's work directories at $LOCAL_DIR" \
                   "— nothing brought back, so its paths cannot overwrite yours."
        return 0
    fi
    step "Downloading $expected task(s) from $TARGET ..."
    ssh "$TARGET" "$SYNC_FENCE gzip -1 -c \"$REMOTE_SNAPSHOT\"" | gzip -dc > "$incoming" \
        || { incomplete "Downloading the task database from $TARGET failed."; return 0; }
    got="$(python3 -c 'import pathlib, sqlite3, sys
uri = pathlib.Path(sys.argv[1]).absolute().as_uri() + "?mode=ro&immutable=1"
con = sqlite3.connect(uri, uri=True)
if con.execute("PRAGMA quick_check").fetchone()[0] != "ok":
    raise SystemExit("the downloaded database is corrupt")
print(con.execute("SELECT count(*) FROM task_history").fetchone()[0])' "$incoming")" \
        || { incomplete "The database downloaded from $TARGET is not readable."; return 0; }
    if [[ "$got" != "$expected" ]]; then
        incomplete "Only $got of $expected task(s) arrived — the download was discarded."
        return 0
    fi
    # The snapshot was taken an instant ago: a task's events in it younger
    # than the window are a task running there now.
    if ! held="$(python3 "$RUNNING_TASKS" "$incoming" "$LIVE_TASK_WINDOW" --unfinished \
                    | python3 "$OMIT_LIVE_TASKS" "$incoming")"; then
        incomplete "Could not tell which tasks are in flight on $TARGET" \
                   "— the download was discarded."
        return 0
    fi
    got=$((got - held))
    (( held == 0 )) \
        || info "Held back $held task(s) still in flight on $TARGET; they sync once they finish."
    # A deletion the remote recorded but had not carried out yet (the task
    # was running there when it arrived) is carried out here now, not on
    # some later sync.
    if [[ ! -f "$CARRY_OVER" ]] \
            || ! applied="$(python3 "$CARRY_OVER" --apply-deletions "$incoming")"; then
        incomplete "Could not carry out the deletions recorded on $TARGET" \
                   "— the download was discarded."
        return 0
    fi
    got=$((got - applied))
    mkdir -p "$KISS_DIR" && chmod 700 "$KISS_DIR"
    if [[ ! -f "$DB" ]]; then
        if ! set_orphans_aside; then
            incomplete "Could not move what $KISS_DIR holds without a history file" \
                       "out of the way — $TARGET's tasks were left there."
            return 0
        fi
        if ! mv "$incoming" "$DB"; then
            put_orphans_back
            incomplete "Could not put the task database of $TARGET in place at $DB" \
                       "— its tasks were left there."
            return 0
        fi
        for kept in "$KISS_DIR/events.db.$ORPHANS_STAMP"{,-wal,-shm} "$DB.$ORPHANS_STAMP"-{wal,shm}; do
            [[ ! -e "$kept" ]] || info "Found here without a history file, and kept: $kept."
        done
        info "Task database created at $DB from $TARGET ($got task(s))."
        PULL_COMPLETE=1
        return 0
    fi
    # A web app started up while the download ran and created a database:
    # merge into it rather than throw its rows away.
    if [[ -f "$SYNC_DB" ]] && python3 "$SYNC_DB" "$incoming" "$DB"; then
        PULL_COMPLETE=1
    else
        incomplete "A task database appeared at $DB while downloading" \
                   "— $TARGET's tasks were left there."
    fi
}

# ---------------------------------------------------------------------------
# Pass 2: send what ran here
#
# The delta merge is the rule: sync_db.py asks the remote what it already has,
# ships only the missing task and event rows -- read from the live database
# here at one instant, minus the tasks still running -- and merges them in one
# transaction — so a repeated deploy moves kilobytes instead of gigabytes,
# neither web app has to stop, and the tasks that ran only there survive.
# ---------------------------------------------------------------------------
push_to_remote() {
    relocation_ready || return 0
    if [[ ! -f "$SYNC_DB" ]]; then
        warn "$SYNC_DB is missing — uploading the database in full instead."
    elif [[ "$REMOTE_DB_STATE" == "ok" ]]; then
        step "Merging this machine's tasks into $TARGET:~/.kiss/history.db ..."
        if python3 "$SYNC_DB" "$DB" "$TARGET:~/.kiss/history.db" \
                --edit-delta "$(prepare_delta_command "$LOCAL_DIR" "$REMOTE_DIR")"; then
            info "Task database synced on $TARGET."
            return 0
        fi
        # Not "incomplete" yet: the fallback below can still put the two
        # machines in sync, and it says so itself when it cannot.
        warn "The merge into $TARGET failed — falling back to replacing its database."
    else
        info "No usable task database on $TARGET yet ($REMOTE_DB_STATE)."
    fi
    may_replace_remote_db || return 0
    snapshot_outgoing_db || return 0
    upload_whole_db "$SNAPSHOT_TASKS"
    if (( WHOLE_COPY_SENT )); then merge_local_archive; fi
}

# The whole database as the fallback uploads it: a consistent copy of the live
# one, shaped by the same helper as a delta (the tasks in flight here held
# back, work directories re-pointed at the deployment).  Leaves the number of tasks it
# holds, which the upload verifies on arrival, in SNAPSHOT_TASKS.
SNAPSHOT_TASKS=""
snapshot_outgoing_db() {
    local own left no_snapshot="Could not snapshot $DB (no space in $TMP_DIR, or a stuck writer?)."
    step "Snapshotting $DB ..."
    snapshot_local_db || die "$no_snapshot"
    # Several people may use this machine: the upload is cut down to its
    # owner's tasks before anything else is done to it (see "Whose rows a
    # whole copy holds").
    if [[ -e "$KISS_DIR/own-rows.json" || -L "$KISS_DIR/own-rows.json" ]]; then
        if ! own="$(own_rows_only "$DB" "$SNAPSHOT")"; then
            incomplete "Could not tell which of the tasks in $DB are its owner's" \
                       "— nothing was sent, so what other people ran here stays here."
            return 1
        fi
        if [[ "$own" == several* ]]; then
            read -r _ _ left <<< "$own"
            info "$left task(s) that other people ran on this machine stay here:" \
                 "only its owner's tasks travel."
        fi
    fi
    python3 "$OMIT_PROJECTS" "$SNAPSHOT" || die "$no_snapshot"
    if ! bash "$PREPARE_DELTA" "$SNAPSHOT" "$LOCAL_DIR" "$REMOTE_DIR"; then
        incomplete "The snapshot of $DB could not be prepared for $TARGET — nothing was sent."
        return 1
    fi
    SNAPSHOT_TASKS="$(count_tasks "$SNAPSHOT" 2>/dev/null || true)"
    [[ "$SNAPSHOT_TASKS" =~ ^[0-9]+$ ]] \
        || die "The snapshot of $DB is not a readable database."
    info "Snapshot taken: $SNAPSHOT_TASKS tasks, $(du -h "$SNAPSHOT" | cut -f1)."
}

# ---------------------------------------------------------------------------
# May the remote's database be thrown away and replaced by this machine's?
#
# Only when nothing it holds can be lost by doing so:
#
#   * ``missing``    -- there is no database there at all.
#   * ``unreadable`` -- not a database: no row can be read out of it by this
#                       script or by anything else, and the file itself is
#                       kept as a backup.
#   * ``incompatible`` -- a database without the two tables a merge needs.  It
#                       is kept as a backup, whole, and named in the warning.
#   * anything else  -- the remote has rows that a merge could not take, so
#                       replacing it would strand them.  The only case where
#                       that is acceptable is when pass 1 already brought them
#                       here, which is what PULL_COMPLETE records.
#
# A probe that did not run (``unknown``) says nothing about the remote, so it
# never authorises a replacement.
#
# Nor is the database of a machine that several people use ever replaced, in
# whatever state it is.  What its other users ran never comes here -- pass 1
# brings its owner's tasks alone -- and with the database would go what the
# web app there keeps in it of the users whose history is locked away under a
# key of their own.  Rows reach such a machine by the merge and by nothing
# else; one that has no database yet gets one when its web app starts.
# ---------------------------------------------------------------------------
# Is the remote's history its owner's alone?  sync_db.py says, where the file
# that tells whose the tasks are was seen there (see "Whose rows a whole copy
# holds").  Asked twice, as the fingerprint below is: before the replacement is
# decided on, of a machine where the probe saw the file, and again once the
# web app is stopped and nobody can be let in there any more, of a machine
# where the command that stopped it saw the file too.
remote_history_is_one_users() {
    local own
    (( REMOTE_HAS_RULE )) || return 0
    if ! own="$(own_rows_only "$TARGET:~/.kiss/history.db")"; then
        incomplete "Cannot tell whether the tasks on $TARGET are all its owner's," \
                   "so its database was left as it is."
        return 1
    fi
    [[ "$own" != "one" ]] || return 0
    incomplete "Refusing to replace the task database on $TARGET: several people" \
               "use that machine, and a database made here would hold its owner's" \
               "tasks alone — what the others ran there would be gone. Nothing" \
               "there was changed. Fix what the warnings above report and sync" \
               "again; a machine without a database gets one when its web app starts."
    return 1
}

# Has the remote's database stood still since pass 1 read it?  Asked twice: once
# before the replacement is decided on, and again once the web app is stopped
# and nothing there can write any more -- the second answer is the one that
# makes the replacement safe rather than merely likely to be safe.
remote_unchanged_since_pull() {
    local now
    if [[ -z "$REMOTE_FINGERPRINT_AT_PULL" ]]; then
        incomplete "It is not recorded what $TARGET held when its tasks were" \
                   "brought here, so its database was left as it is."
        return 1
    fi
    now="$(remote_fingerprint '$HOME/.kiss/history.db')"
    if [[ -z "$now" ]]; then
        incomplete "Cannot re-read what $TARGET holds, so it is not certain that" \
                   "the tasks brought back are still all of it: its database was" \
                   "left as it is."
        return 1
    fi
    if [[ "$now" != "$REMOTE_FINGERPRINT_AT_PULL" ]]; then
        incomplete "$TARGET has moved on since its tasks were brought here" \
                   "($REMOTE_FINGERPRINT_AT_PULL then, $now now — tasks, steps," \
                   "tokens, events, last event, what the tasks say), so replacing" \
                   "its database would" \
                   "throw that away: it was left as it is. Sync again to pick it up."
        return 1
    fi
}

may_replace_remote_db() {
    remote_history_is_one_users || return 1
    case "$REMOTE_DB_STATE" in
        missing) return 0 ;;
        unreadable|incompatible)
            warn "The database on $TARGET is $REMOTE_DB_STATE — replacing it," \
                 "and keeping it as ~/.kiss/history.db.replaced-<time> (its events" \
                 "file, where it has one, as ~/.kiss/events.db.replaced-<time>)."
            return 0
            ;;
    esac
    if (( PULL_COMPLETE )); then
        # ... as long as that is still true.  Pass 1 read the remote minutes
        # ago; anything that happened there since -- a task started, a task
        # carried further, an event written -- is something this machine has
        # never seen, and the replacement would throw it away.
        remote_unchanged_since_pull || return 1
        warn "Replacing the database on $TARGET wholesale; its own tasks are" \
             "already here, and it is kept as ~/.kiss/history.db.replaced-<time>" \
             "(its events file, where it has one, as ~/.kiss/events.db.replaced-<time>)."
        return 0
    fi
    incomplete "Refusing to replace the task database on $TARGET: its tasks" \
               "could not be brought here first, and nothing on either machine" \
               "was changed. Fix what the warning above reports and deploy" \
               "again."
    return 1
}

# ---------------------------------------------------------------------------
# Pass 2's fallback: swap the database in while nothing on the remote has it
# open.  The web app is brought back by the exit trap — including when the
# upload fails — so a deployment is never left without one.  ``pkill`` is
# anchored on the remote's home directory: only a web app running out of that
# home is a candidate, never some unrelated process (or, when this script is
# driven by a test harness, the developer's own).
# ---------------------------------------------------------------------------
upload_whole_db() {
    local tasks="$1" running backup events_backup kept prepared=0
    # Stopping the web app kills the task it is running: the agent stops
    # mid-step and the steps it had left are gone.  A task counts as running
    # when its newest event is younger than the window (see
    # src/kiss/scripts/running_tasks.py); the rows an old database holds with
    # no end time and no recent event are not running tasks.
    # Only a database a reader can get a row out of can say anything about a
    # running task; the other states got here because nobody can.
    if [[ "${SORCAR_FORCE_RESTART:-}" != "1" && "$LIVE_TASK_WINDOW" != "0" \
          && "$REMOTE_DB_STATE" == "ok" ]]; then
        if [[ ! -f "$RUNNING_TASKS" ]]; then
            incomplete "$RUNNING_TASKS is missing, so it cannot be checked whether" \
                       "stopping the web app on $TARGET would kill a running task:" \
                       "its database was left as it is."
            return 0
        fi
        running="$(ssh "$TARGET" "python3 - \"\$HOME/.kiss/history.db\" \
            $(shquote "$LIVE_TASK_WINDOW")" < "$RUNNING_TASKS" 2>/dev/null \
            | head -1 | tr -d '[:space:]' || true)"
        if [[ "$running" != "0" ]]; then
            incomplete "'${running:-no answer}' task(s) are running on $TARGET;" \
                       "replacing its database means stopping the web app, which" \
                       "would kill them. Nothing was changed on either machine —" \
                       "sync again when they are done, or set SORCAR_FORCE_RESTART=1."
            return 0
        fi
    fi
    # The upload lands as a second file beside the database it replaces (one
    # file that holds the events too, so its size is that of both), so
    # the room for it has to be there before anything is stopped: a
    # transfer that dies half-way with "No space left on device" leaves the
    # remote without a web app for nothing, and (until this check) with a
    # partial file the size of the disk's remaining room.
    # A partial upload an earlier run left behind counts as room: the prepare
    # step below removes it before the upload, and it may be exactly the room
    # that is missing.
    local snapshot_bytes free_bytes
    snapshot_bytes="$(wc -c < "$SNAPSHOT" | tr -d ' ')"
    free_bytes="$(ssh "$TARGET" 'mkdir -p "$HOME/.kiss" && stale=0
                                  [ -f "$HOME/.kiss/history.db.incoming" ] && stale=$(wc -c < "$HOME/.kiss/history.db.incoming")
                                  df -Pk "$HOME/.kiss" | awk -v stale="$stale" "NR == 2 { print \$4 * 1024 + stale }"' \
        2>/dev/null | tr -d '[:space:]' || true)"
    if [[ ! "$free_bytes" =~ ^[0-9]+$ ]]; then
        incomplete "Could not read how much room ~/.kiss has on $TARGET, so its" \
                   "database was left as it is."
        return 0
    fi
    if (( free_bytes < snapshot_bytes )); then
        incomplete "Not enough room on $TARGET for the task database: $((free_bytes / 1048576)) MiB" \
                   "free in ~/.kiss, and the database is $((snapshot_bytes / 1048576)) MiB." \
                   "Nothing was changed there; make room (./rsorcar explains how) and sync again."
        return 0
    fi
    step "Stopping the remote web app so nothing holds its database open ..."
    REMOTE_WEB_APP_STOPPED=1
    # The last line looks once more for the file that says whose the tasks are,
    # and says with status 3 that it is there: a web app that was started on
    # the remote since the probe may have left one.
    ssh "$TARGET" "$SYNC_FENCE"' mkdir -p "$HOME/.kiss" && chmod 700 "$HOME/.kiss"
                   systemctl --user stop kiss-web.service >/dev/null 2>&1 || true
                   home_re=$(printf %s "$HOME" | sed "s/[][\\.^\$*+?(){}|\/]/\\\\&/g")
                   pkill -f "$home_re/.*kiss-web" >/dev/null 2>&1 || true
                   sleep 1
                   rm -f "$HOME"/.kiss/history.db.incoming || exit 1
                   [ ! -e "$HOME/.kiss/own-rows.json" ] && [ ! -L "$HOME/.kiss/own-rows.json" ] || exit 3' \
        || prepared=$?
    case "$prepared" in
        0) ;;
        3) REMOTE_HAS_RULE=1 ;;
        *) die "Could not prepare $TARGET for the upload." ;;
    esac

    # Asked again now that nobody can be let in there any more.
    remote_history_is_one_users || return 0
    # Nothing there can write any more, so this answer cannot go stale between
    # here and the swap.  It is the one that makes the replacement safe rather
    # than merely likely to be safe: whatever a last-second task wrote there
    # after pass 1 read the database is caught here, while the file it wrote it
    # to is still in place.
    if [[ "$REMOTE_DB_STATE" == "ok" ]] && ! remote_unchanged_since_pull; then
        return 0
    fi
    # The tasks that were in flight there stayed behind in pass 1 (their rows
    # were still going to change).  With the web app stopped they change no
    # more, and the file about to replace them has to carry them, or the
    # forced replacement would be the one thing that loses a task's history.
    if [[ "$REMOTE_DB_STATE" == "ok" ]]; then
        step "Bringing the tasks that were in flight on $TARGET into the upload ..."
        if [[ ! -f "$SYNC_DB" ]] \
                || ! python3 "$SYNC_DB" "$TARGET:~/.kiss/history.db" "$SNAPSHOT"; then
            incomplete "Could not bring the tasks that were in flight on $TARGET into" \
                       "the upload — its database was left as it is."
            return 0
        fi
        tasks="$(count_tasks "$SNAPSHOT" 2>/dev/null || true)"
        [[ "$tasks" =~ ^[0-9]+$ ]] || die "The snapshot of $DB is no longer a readable database."
    fi

    # gzip shrinks the database ~4x, so the upload takes a quarter as long.
    step "Uploading $tasks tasks to $TARGET ..."
    REMOTE_INCOMING_MADE=1
    gzip -1 -c "$SNAPSHOT" \
        | ssh "$TARGET" "$SYNC_FENCE"' gzip -dc > "$HOME/.kiss/history.db.incoming"' \
        || die "Uploading the task database to $TARGET failed."

    if ! ssh "$TARGET" "EXPECTED='$tasks' FENCE=$(shquote "$SYNC_FENCE") bash -s" > "$TMP_DIR/swap.out" <<'SWAP'
set -e
cd "$HOME/.kiss"
got=$(python3 -c 'import sqlite3
con = sqlite3.connect("file:history.db.incoming?mode=ro&immutable=1", uri=True)
if con.execute("PRAGMA quick_check").fetchone()[0] != "ok":
    raise SystemExit("the uploaded database is corrupt")
print(con.execute("SELECT count(*) FROM task_history").fetchone()[0])')
[ "$got" = "$EXPECTED" ] || { echo "ERROR: $got of $EXPECTED tasks arrived" >&2; exit 1; }
# The database being replaced is kept, not deleted.  The backup's name carries
# the time, so an earlier one -- possibly the only remaining copy of what it
# held -- is never written over.
#
# The backup is a second *link* to the same file rather than a rename of it, so
# the database stays where it is until the new one replaces it in one atomic
# step.  Renaming it away first leaves a window -- and, if what follows fails, a
# deployment with no database at all where a moment ago there was a full one.  A
# link costs no space; a filesystem that refuses one (some network mounts) gets
# a copy instead, and a backup that cannot be made at all stops the swap.
#
# The -wal comes first, before anything is kept: it holds pages the main file
# does not have yet, so a copy of the main file taken while they are still out
# there is a copy of an older database than the one being replaced.  Nothing
# holds the database open any more, so those pages can be folded in where they
# belong -- and whether they were is *read back* from the pragma rather than
# assumed: a checkpoint runs without error and still leaves frames behind when
# another reader holds an older view of the file (its first result is non-zero,
# "busy"), and deleting a -wal that was never folded in is losing exactly the
# rows that were only in it.
#
# A -wal that could not be folded in is kept beside the backup instead, where
# SQLite finds it again (it derives the -wal name from the file it opens), and
# it is *copied* there rather than moved, so that the database left behind is
# still complete if the last step below cannot be taken.  Either way the old
# -wal is gone before the new database takes its place: a -wal left beside a
# database it does not belong to is how a database gets corrupted.
#
# A database whose events are in a file of their own is replaced as the pair
# it is.  The file arriving holds its events itself, and an events.db left
# beside it would be taken for them by the web app, so that file is kept too,
# under the stamp of the history file's backup: events.db.replaced-<time>,
# which is where every reader of history.db.replaced-<time> looks for it.  It
# is renamed rather than linked -- nothing may be left under its name -- with
# its -wal folded in first where that can be done, and what is left of its
# -wal and -shm renamed before it, so that no file is ever beside a -wal that
# is not its own.  It goes back under its name if the last step cannot be
# taken.  An events.db found here without a history.db is kept the same way.
# The archive (history.old.db and events.old.db) is that machine's own and
# stays as it is.
#
# Fold the -wal of the database $1 into it; fails when frames are left in it.
fold_wal() {
    python3 -c 'import sqlite3, sys
con = sqlite3.connect(sys.argv[1], timeout=30)
try:
    busy, frames, _ = con.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
finally:
    con.close()
# TRUNCATE leaves an empty log behind when it folded everything in, so
# anything else -- a busy reader, frames still in the log -- means it did not.
sys.exit(0 if busy == 0 and frames <= 0 else 1)' "$1" 2>/dev/null
}
stamp="replaced-$(date -u +%Y%m%dT%H%M%SZ)"
while [ -e "history.db.$stamp" ] || [ -e "events.db.$stamp" ]; do stamp="$stamp+"; done
events_backup="events.db.$stamp"
if [ -f history.db ]; then
    backup="history.db.$stamp"
    folded=1
    if [ -f history.db-wal ]; then
        fold_wal history.db || folded=0
    fi
    ln history.db "$backup" 2>/dev/null || cp -p history.db "$backup" \
        || { echo "ERROR: cannot keep a copy of the database being replaced" >&2; exit 1; }
    if [ "$folded" = 0 ]; then
        cp -p history.db-wal "$backup-wal" \
            || { echo "ERROR: cannot keep the -wal of the database being replaced" >&2; exit 1; }
    fi
    echo "SORCAR_DB_BACKUP=$backup"
fi
# Once more right before the steps that change the database: a sync that took
# the lock over since may have put its own upload in history.db.incoming.  It
# ends the script here, while the events file still has its name.
eval "$FENCE"
put_events_back() {
    for suffix in "" -wal -shm; do
        [ ! -e "$events_backup$suffix" ] || mv "$events_backup$suffix" "events.db$suffix" || true
    done
}
if [ -f events.db ] && [ -f events.db-wal ]; then
    fold_wal events.db || true
fi
for suffix in -wal -shm ""; do
    [ -e "events.db$suffix" ] || continue
    if ! mv "events.db$suffix" "$events_backup$suffix"; then
        put_events_back
        echo "ERROR: cannot keep the events file of the database being replaced" >&2
        exit 1
    fi
done
# The -shm is an index into the -wal, and the local endpoint file describes a
# daemon that is gone; neither says anything about the database arriving.
# Then the one step that takes the old database away.  If either cannot be
# done, the old database is still here under its own name -- and gets its -wal
# and its events file back, so that what is here is the database that was
# here, whole.  Nothing else stands between the events file leaving its name
# and this: no command whose failure would end the script in between.
if ! rm -f history.db-wal history.db-shm sorcar-local.json \
        || ! mv -f history.db.incoming history.db; then
    # No backup means there was no database here to put back.
    if [ -n "${backup:-}" ] && [ -f "$backup-wal" ]; then
        cp -p "$backup-wal" history.db-wal || true
    fi
    put_events_back
    echo "ERROR: cannot put the new database in place; the previous one is still here" >&2
    exit 1
fi
[ ! -e "$events_backup" ] || echo "SORCAR_EVENTS_BACKUP=$events_backup"
SWAP
    then
        die "The upload did not verify on $TARGET — its previous database was kept."
    fi
    # The swap's last step renamed the file into place; there is nothing to
    # remove any more.
    REMOTE_INCOMING_MADE=0
    WHOLE_COPY_SENT=1
    backup="$(sed -n 's/^SORCAR_DB_BACKUP=//p' "$TMP_DIR/swap.out" | tail -1)"
    events_backup="$(sed -n 's/^SORCAR_EVENTS_BACKUP=//p' "$TMP_DIR/swap.out" | tail -1)"
    # The name comes back from the remote: only one the swap gives is repeated.
    [[ "$events_backup" =~ ^events\.db\.replaced-[0-9A-Za-z]+\+*$ ]] || events_backup=""
    info "Task database replaced on $TARGET ($tasks tasks)."
    if [[ -n "$backup" ]]; then
        kept="~/.kiss/$backup${events_backup:+ and ~/.kiss/$events_backup}"
        info "The database it replaced is kept as $kept."
        carry_over_counters "$backup" "$kept"
    elif [[ -n "$events_backup" ]]; then
        info "The events file found there without a history file is kept as" \
             "~/.kiss/$events_backup."
    fi
}

# ---------------------------------------------------------------------------
# What the replacement does not bring with it
#
# A sync moves the two tables that hold a machine's history.  A history.db has
# three more that no sync moves -- how often each model was chosen, each file
# opened, each task text run -- and a wholesale replacement would take those
# down with the file, in the one step that is supposed to lose nothing.  They
# are put back from the copy the replacement kept: rows only it had are
# inserted and every counter is raised to the larger of the two values, so
# running this twice changes nothing the second time.  The same goes for what
# a task cost: the database arriving holds this machine's copy of a task that
# ran there, which says what the task cost when the copy was made, and the
# replaced database may have charged its row since.  Tokens, cost and steps of
# a task both hold are raised to the larger value, and that machine's account
# of the sub-agents its tasks ran on other machines comes back with it (see
# src/kiss/scripts/carry_over_tables.py).
#
# A failure here is worth saying out loud but not worth failing the sync over:
# the history -- what the two passes exist for -- is already in place.
# ---------------------------------------------------------------------------
carry_over_counters() {
    # The history file the replacement kept, and the files that database is kept as.
    local backup="$1" kept="$2"
    # The name comes back from the remote, and goes into a remote command line.
    [[ "$backup" =~ ^history\.db\.replaced-[0-9A-Za-z]+\+*$ ]] \
        || { warn "'$backup' is not a name this script gave a backup — leaving it alone."
             return 0; }
    [[ -f "$CARRY_OVER" ]] || { warn "$CARRY_OVER is missing — the usage counters" \
        "of the replaced database were left in $kept."; return 0; }
    if ! ssh "$TARGET" "python3 - \"\$HOME/.kiss/$backup\" \"\$HOME/.kiss/history.db\"" \
            < "$CARRY_OVER"; then
        warn "Could not carry the usage counters of the replaced database over;" \
             "they are in $kept on $TARGET."
    fi
}

# ---------------------------------------------------------------------------
# The script the remote runs for the snapshot a first sync downloads.  It is a
# file rather than a heredoc inside a command substitution so that a failing
# ssh can be caught instead of aborting the whole sync.
# ---------------------------------------------------------------------------
cat "$TASK_DB_PY" - > "$TMP_DIR/remote-snapshot.py" <<'PY'
# Copy this machine's live task database to a self-contained snapshot.
database = os.path.expanduser("~/.kiss/history.db")
target = database + ".outgoing"
snapshot(database, target)
con = sqlite3.connect(read_only(target), uri=True)
tasks = con.execute("SELECT count(*) FROM task_history").fetchone()[0]
con.close()
# Said after the count: whether a file that says whose the tasks are lies
# beside the history.  Looked for once the snapshot is taken: a machine says
# who its users are before one of them records a task, so a snapshot that
# holds somebody else's task was taken with the file in place.
rule = os.path.lexists(os.path.join(os.path.dirname(database), "own-rows.json"))
print(f"{tasks} rule" if rule else tasks)
PY

case "$REMOTE_DB_STATE" in
    ok) pull_from_remote ;;
    unknown)
        # The probe never ran, so this says nothing about the remote: there
        # may well be tasks there that this run should have brought back.
        incomplete "Could not read the task database on $TARGET at all" \
                   "— nothing was brought back, and nothing there was replaced."
        ;;
    *)
        info "No usable task database on $TARGET yet ($REMOTE_DB_STATE)" \
             "— nothing to bring back."
        ;;
esac

# The remote's snapshot has served its purpose; do not leave a copy of the
# database lying around while the upload below needs the same disk.
if (( REMOTE_SNAPSHOT_MADE )); then
    ssh "$TARGET" "$SYNC_FENCE rm -f \"$REMOTE_SNAPSHOT\"" >/dev/null 2>&1 \
        && REMOTE_SNAPSHOT_MADE=0 \
        || warn "Could not remove $TARGET:$REMOTE_SNAPSHOT yet."
fi

if [[ -f "$DB" ]]; then
    push_to_remote
else
    warn "No $DB on this machine — nothing to send to $TARGET."
fi

# A run that could not finish one of its two passes has not synced the two
# machines, and says so with its exit status: the caller decides whether that
# is worth stopping for.  Nothing has been lost either way — every step above
# either did what it said or left both databases as they were.
if (( INCOMPLETE )); then
    die "The task databases here and on $TARGET are not in sync yet" \
        "(see the warnings above)."
fi
info "The task databases here and on $TARGET hold the same finished tasks."
