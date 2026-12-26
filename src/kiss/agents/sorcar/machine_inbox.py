# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The inbox of a machine home: how a login on the machine asks its daemon one question.

Whoever can log in to a machine's account over ssh may enrol a machine
with the daemon that runs there
(:func:`kiss.agents.sorcar.machines.add_and_introduce` with a
``user@host`` address).  The login is all it takes: one ``ssh``
command and no forwarded port.  The command (:func:`request_command`) is
a POSIX ``sh`` script that needs neither Python nor ``kiss-web`` on the
login's ``PATH``:

1. It finds the home of the daemon that runs on the machine (the endpoint
   file of a live process under ``$KISS_HOME``, ``~/.kiss`` or any other
   ``~/.*``, as told at :data:`REQUEST_COMMAND`).
2. It writes its standard input, the request, into the home's inbox
   (:data:`INBOX_DIR`, mode 0700, made by the daemon when it starts) as
   ``<id>.request``: staged under a name the shell must create, then
   renamed, so the daemon never reads half of it.  It writes there only
   when the inbox is a real directory of the login's own account that
   nobody else can enter.
3. It waits :data:`WAIT_SECONDS` for ``<id>.reply``, prints it and
   deletes it.  A daemon that does not answer in time is not running any
   more, or is of a version that has no inbox.

The daemon looks into the inbox every few seconds, takes the requests
out of it one at a time (:func:`take_request`), answers each
(:func:`put_reply`) and sweeps what a login left behind.  The directory
belongs to the account alone, so what lands in it comes from that
account, like every other file of the machine home.  The daemon holds
it to that (:func:`inbox`, :func:`_is_private`): a link in
its place, a directory of another account or one that others can enter
is neither read nor swept.
"""

from __future__ import annotations

import json
import os
import re
import stat
import time
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.local_endpoint import LOCAL_ENDPOINT_FILE
from kiss.core.brand import HOME_DIR
from kiss.core.utils import atomic_write_text

INBOX_DIR = "machine-inbox"
"""The inbox's name in a machine home."""

WAIT_SECONDS = 20
"""Seconds the login waits for the daemon's reply (the daemon looks every 2)."""

REQUEST_MAX_BYTES = 4 << 20
"""The most bytes of a request the daemon reads (a card is a few thousand)."""

STALE_SECONDS = 120.0
"""Seconds after which a file left in the inbox is deleted: its login is long gone."""

_ID = re.compile(r"[0-9a-f]{32}")

REQUEST_COMMAND = (
    "sh -c '"
    "for s in 1 0; do "
    f'for d in "$KISS_HOME" "$HOME/{HOME_DIR}" "$HOME"/.*; do '
    'case "$d" in ""|*/.|*/..) continue;; esac; '
    f'if [ -f "$d/{LOCAL_ENDPOINT_FILE}" ]; then '
    f'p=$(sed -n "s/^ *\\"pid\\": *\\([0-9]*\\),*$/\\1/p" "$d/{LOCAL_ENDPOINT_FILE}"); '
    '[ -n "$p" ] && kill -0 "$p" 2>/dev/null || continue; '
    '[ $s = 1 ] && m=$(ps -p "$p" -o etime= 2>/dev/null | awk -F"[-:]" "{ '
    'm = \\$(NF-1) + 1; if (NF > 2) m += 60 * \\$(NF-2); if (NF > 3) m += 1440 * \\$(NF-3); '
    'print m }" 2>/dev/null) && [ -n "$m" ] && '
    f'[ -n "$(find "$d/{LOCAL_ENDPOINT_FILE}" -mmin "+$m" 2>/dev/null)" ] && continue; '
    f'i="$d/{INBOX_DIR}"; '
    '[ -d "$i" ] || { echo "its kiss-web has no inbox for machines: update it" >&2; exit 3; }; '
    'set -- $(ls -ldn "$i" 2>/dev/null); '
    'case "$1" in d???--[-S]--[-T]*) ;; *) false;; esac && [ "$3" = "$(id -u)" ] || '
    '{ echo "its inbox for machines is not a private directory of this account" >&2; exit 2; }; '
    "umask 077; "
    't=$(mktemp -u "$i/.%ID%.XXXXXXXXXX") && (set -C; cat > "$t") && '
    'mv -f "$t" "$i/%ID%.request" || exit 2; '
    "n=0; while [ $n -lt %WAIT% ]; do "
    'if [ -f "$i/%ID%.reply" ]; then cat "$i/%ID%.reply"; rm -f "$i/%ID%.reply"; exit 0; fi; '
    "sleep 1; n=$((n+1)); done; "
    'rm -f "$i/%ID%.request"; exit 4; '
    "fi; done; done; "
    f'echo "no $HOME/.*/{LOCAL_ENDPOINT_FILE}" >&2; exit 1\''
)
"""The remote command that puts its standard input into the inbox and prints the reply.

``%ID%`` and ``%WAIT%`` are replaced by :func:`request_command`.  The
daemon's home is the first directory holding the endpoint file of a
running daemon among ``$KISS_HOME``, the local brand's home (``~/.kiss``)
and every other ``~/.*``: the remote daemon's brand (hence its state
directory) may differ from the local one and may change when it is
re-installed.  A stopped daemon removes its endpoint file, but one that
crashed or was killed leaves it behind, and so does the brand home of an
earlier install: an endpoint file whose ``pid`` is not alive (or
missing: no daemon wrote it) is passed over.  A live pid alone proves
little: that of a daemon killed with its machine is another process's
after the reboot.  So the homes are searched twice, and the first search
also passes over an endpoint file written before the process that has
its pid was born, which therefore did not write it (``ps``'s ``etime``
in whole minutes, rounded up, against ``find -mmin``; a machine where
the two give no answer passes nothing over).  The second search, made
when the first found no home, takes the live pid alone: a wall clock
stepped forward since a daemon started makes its own file look older
than it.

The exit status says what happened: 0 with the reply printed; 1 no
daemon runs there; 2 the request could not be written; 3 the daemon has
no inbox (an older version); 4 no reply came in time.  Nothing is
written into an inbox that is not what the daemon makes of it (status
2): ``ls -ldn`` must show a directory, not a link to one, that neither
its group nor others may read, write or enter, of the login's own user
id.  The request is
staged under a random name the shell must create (``mktemp -u`` names
it, the noclobber ``>`` opens it with ``O_EXCL``) and renamed.  The
login shell only sees a single-quoted string, so the command avoids
``!`` (csh expands history even in quotes); ``.`` and ``..`` are skipped
by the ``case``.
"""


def request_command(request_id: str) -> str:
    """Return :data:`REQUEST_COMMAND` for the request *request_id* (32 hexadecimal characters)."""
    return REQUEST_COMMAND.replace("%ID%", request_id).replace("%WAIT%", str(WAIT_SECONDS))


def inbox(home: Path) -> Path:
    """Return the inbox of the machine home *home*, a directory for this account alone.

    Made when missing.  What is there already is used only when it is
    a real directory of this account (a link is none: what the daemon
    reads and sweeps would be the link's target); others are shut out
    of it (mode 0700).

    Raises:
        OSError: The directory cannot be made, or what is there is no
            directory of this account.
    """
    folder = home / INBOX_DIR
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    status = os.lstat(folder)
    if not stat.S_ISDIR(status.st_mode) or not _own(status):
        raise PermissionError(f"{folder} is not a directory of this account")
    if status.st_mode & 0o077:
        os.chmod(folder, 0o700)
    return folder


def _own(status: os.stat_result) -> bool:
    """Whether the file with *status* is this account's (always, where files have no owner)."""
    return not hasattr(os, "getuid") or status.st_uid == os.getuid()


def _is_private(folder: Path) -> bool:
    """Whether *folder* is a real directory of this account that nobody else can enter.

    What :func:`inbox` leaves.  Asked again at every look into the
    inbox: a link or a directory that others can enter may have taken
    its place since.  Where files have no owner (Windows) a real
    directory is enough.
    """
    try:
        status = os.lstat(folder)
    except OSError:
        return False
    if not stat.S_ISDIR(status.st_mode):
        return False
    return not hasattr(os, "getuid") or (_own(status) and not status.st_mode & 0o077)


def _read_request(path: Path) -> Any:
    """Return what the request file *path* holds, or ``None`` when it is not a request.

    Read through a descriptor that follows no link and waits for
    nobody (a FIFO of that name has no writer to wait for): the file
    is a regular one of this account, at most :data:`REQUEST_MAX_BYTES`
    long and holds JSON, or it is no request.
    """
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError:
        return None
    try:
        status = os.fstat(descriptor)
        if (
            not stat.S_ISREG(status.st_mode) or not _own(status)
            or status.st_size > REQUEST_MAX_BYTES
        ):
            return None
        with os.fdopen(descriptor, "rb", closefd=False) as file:
            return json.loads(file.read(REQUEST_MAX_BYTES).decode("utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    finally:
        os.close(descriptor)


def _removed(entry: os.DirEntry[str]) -> bool:
    """Delete *entry* of the inbox (a file, a link, an empty directory); whether it is gone."""
    try:
        if entry.is_dir(follow_symlinks=False):
            os.rmdir(entry.path)
        else:
            os.unlink(entry.path)
    except OSError:
        return False
    return True


def take_request(folder: Path) -> tuple[str, Any] | None:
    """Take the oldest request waiting in the inbox *folder* out of it.

    One at a time: a request that is taken is in no inbox any more, so
    the daemon that took it answers it before it stops, and the ones it
    has not taken wait there for the next daemon.

    Every file older than :data:`STALE_SECONDS` is deleted unread: a
    request whose login gave up before a daemon ran, a reply nobody
    collected, a staging file of a login that died.  Nothing is read
    and nothing deleted in a *folder* that is no longer a private
    directory of this account (:func:`_is_private`).

    Args:
        folder: The inbox (:func:`inbox`).

    Returns:
        The id of the request and what it holds (``None`` for a file
        that is not a request (:func:`_read_request`), which the
        daemon answers with an error), or ``None`` when no request
        waits.  The file is gone: one that cannot be deleted is not
        taken, or it would be taken at every look.
    """
    if not _is_private(folder):
        return None
    try:
        entries = list(os.scandir(folder))
    except OSError:
        return None
    now, waiting = time.time(), []
    for entry in entries:
        try:
            written = entry.stat(follow_symlinks=False).st_mtime
        except OSError:
            continue
        request_id, _, kind = entry.name.partition(".")
        if now - written > STALE_SECONDS:
            _removed(entry)
        elif kind == "request" and _ID.fullmatch(request_id):
            waiting.append((written, request_id, entry))
    for _written, request_id, entry in sorted(waiting, key=_age):
        request = _read_request(Path(entry.path))
        if _removed(entry):
            return request_id, request
    return None


def _age(waiting: tuple[float, str, os.DirEntry[str]]) -> float:
    """Return when the request *waiting* was written (the sort key of :func:`take_request`)."""
    return waiting[0]


def put_reply(folder: Path, request_id: str, reply: dict[str, Any]) -> None:
    """Write the daemon's *reply* to the request *request_id* into the inbox *folder*.

    Whole or not at all (staged, then renamed), readable by this account alone.

    Raises:
        OSError: The reply cannot be written.
    """
    atomic_write_text(folder / f"{request_id}.reply", json.dumps(reply), mode=0o600)
