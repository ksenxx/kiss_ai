# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Links a chat page plays or downloads a file of the daemon's machine by.

A video or a sound file opened in a content tab is too big to travel
base64-encoded inside the ``fileContent`` reply, and a ``<video>``
element wants to fetch the parts it plays (HTTP ``Range``).  So the
``openFile`` handler, once it has resolved the file and checked that
the requester may read it, files it here under a random token and
replies with the address ``/file/<token>/<name>``, which
:meth:`~kiss.server.web_server.RemoteAccessServer._file_link_response`
answers with the file's bytes.  The same link, with ``?download=1``,
downloads a file no tab can show.

Only the connection the reply went to learns the token (32 random
bytes), and the link serves the one file it was issued for, opened
again for every request the way ``openFile`` opens it: under the
context of the command that asked for it (:meth:`FileLinks.open`),
so a guest of the machine reads through the link no file the guest
may not read.  A link asks for no sign-in, so it also keeps who sent
that command: the opener is told at every request, and opens nothing
for somebody the daemon works for no longer.  The links are
kept in memory only, at most :data:`MAX_LINKS`, the oldest dropped
first, and none is kept for a user whose files were deleted
(:meth:`FileLinks.forget_user`) or whom the daemon works for no
longer: what a link is made of (the file's path, the work folder, who
asked, the context of the command) is that user's.  Whether it still
works for the sender is one question, asked of a link when it is
filed (:meth:`FileLinks.issue`), at every request for it
(:meth:`FileLinks.open`) and when the links are looked through after
somebody went (:meth:`FileLinks.forget_senders`): which of the three
comes first does not matter.
"""

from __future__ import annotations

import contextvars
import re
import secrets
import threading
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO

MAX_LINKS = 256
"""The most links kept."""

# A longer number is no range: ``int`` refuses one past its digit limit
# (4300 by default, never under 640).
_RANGE_RE = re.compile(r"bytes=(\d{0,600})-(\d{0,600})", re.IGNORECASE)


class FileLinks:
    """The files issued links, by token; safe to use from several threads."""

    def __init__(self) -> None:
        self._links: OrderedDict[
            str, tuple[Path, str, dict[str, Any], contextvars.Context],
        ] = OrderedDict()
        # The links being issued, until it is known that their sender is still worked for
        # (:meth:`issue`): nobody has their token yet, and they take no link's place.
        self._undecided: dict[str, tuple[Path, str, dict[str, Any], contextvars.Context]] = {}
        self._lock = threading.Lock()

    def issue(
        self, path: Path, work_dir: str, sender: dict[str, Any],
        gone: Callable[[dict[str, Any]], object],
    ) -> str:
        """File *path* under a new token and return the token.

        Called in the context of the command that asked for the file:
        the link keeps a copy of it to open the file in.  No link is
        kept for a sender that *gone* names or whose links were
        dropped while it was asked (the token returned is then one no
        link has), nor for one that it cannot be asked about: what
        *gone* raises is raised here.

        Args:
            path: The resolved file ``openFile`` found the requester may read.
            work_dir: The work folder of a guest's command, which the
                file is opened under again for every request; the
                owner's is ``""``.
            sender: The stamps of that command that say who sent it
                (``user``, ``isOwner``, ``userEpoch``): whose the link
                is, which the opener is told at every request.
            gone: Says whether the daemon works for a sender no longer,
                by the sender's stamps: the question the opener goes
                by (:meth:`open`) and the links are looked through
                with (:meth:`forget_senders`).  Asked without the lock
                (it may block), while the link waits apart from those
                that can be opened, where it pushes out nobody's link
                and the look through the links finds it: a sender who
                went while the file was read is seen here, or their
                link is by the look that follows their going,
                whichever comes later.
        """
        token = secrets.token_urlsafe(32)
        with self._lock:
            self._undecided[token] = (path, work_dir, sender, contextvars.copy_context())
        kept = False
        try:
            kept = not gone(sender)
        finally:
            with self._lock:
                # None: dropped meanwhile, with the links of its sender.
                link = self._undecided.pop(token, None)
                if kept and link is not None:
                    self._links[token] = link
                    while len(self._links) > MAX_LINKS:
                        self._links.popitem(last=False)
        return token

    def open(
        self, token: str, opener: Callable[[Path, str, dict[str, Any]], BinaryIO | None],
    ) -> tuple[Path, BinaryIO] | None:
        """Open the file filed under *token*; ``None`` when no link has the token.

        A link whose sender the daemon works for no longer is none
        from the request that finds it so: the opener says it, what
        the link was made of is dropped, and the answer is that of a
        token no link has.

        Args:
            token: The link's token.
            opener: Opens a resolved file for a work folder and the
                sender the link was issued to, as
                ``RemoteAccessServer._open_linked_file`` does; run in
                the context the link was issued in.  It answers
                ``None`` for a sender the daemon works for no longer.

        Returns:
            The file's path and its open file.

        Raises:
            OSError: The file cannot be opened.
            kiss.core.guest.Refused: The guest who asked may not read it.
        """
        with self._lock:
            link = self._links.get(token)
        if link is None:
            return None
        path, work_dir, sender, context = link
        # A copy: one context cannot be entered by two threads at once,
        # and a player asks for several parts of its file at a time.
        file = context.copy().run(opener, path, work_dir, sender)
        if file is None:
            with self._lock:
                # None: a link that newer ones pushed out meanwhile.
                self._links.pop(token, None)
            return None
        return path, file

    def forget_user(self, user: str) -> None:
        """Drop every link that was issued to *user*: nothing of them is kept.

        For the module that deletes all a machine keeps for a guest
        (``multiuser``, :mod:`kiss.core.singularity`): the path of each
        file the guest was given a link to, its work folder and the
        context of the command go with the files.  Such a link is
        answered as a token no link has from then on (:meth:`open`),
        one that is being issued is not kept (:meth:`issue`), and the
        guest's next ``openFile`` issues a new one.

        Args:
            user: The guest's address, as the stamps of the guest's
                commands have it (``user``).
        """
        with self._lock:
            for links in (self._links, self._undecided):
                theirs = [token for token, link in links.items() if link[2].get("user") == user]
                for token in theirs:
                    del links[token]

    def forget_senders(self, gone: Callable[[dict[str, Any]], object]) -> None:
        """Drop the links of every sender that *gone* names: nothing of them is kept.

        For the module that knows when the daemon works for somebody
        no longer (``multiuser``, :mod:`kiss.core.singularity`): a
        guest who was taken off the machine, or whose address went to
        another holder.  None is filed for such a sender
        (:meth:`issue`) and a request for such a link drops it
        (:meth:`open`); this drops the links that nobody asks for.

        Args:
            gone: Says whether the links of a sender go, by the stamps
                the links were issued with (:meth:`issue`).  Asked
                once for each link, without the lock: it may block.
        """
        with self._lock:
            senders = [
                (token, link[2])
                for links in (self._links, self._undecided)
                for token, link in links.items()
            ]
        theirs = [token for token, sender in senders if gone(sender)]
        with self._lock:
            for token in theirs:
                # In one of the two, or in neither: newer links pushed it out meanwhile.
                self._links.pop(token, None)
                self._undecided.pop(token, None)


def counts_bytes(header: str) -> bool:
    """Whether a ``Range`` header is in the ``bytes`` unit.

    One in any other unit is to be ignored, the request answered as if
    it had none (RFC 9110, 14.2), as is a request without the header
    (``""``).

    Args:
        header: The request's ``Range`` header, ``""`` when it has none.
    """
    return header.strip().lower().startswith("bytes=")


def byte_range(header: str, size: int, most: int) -> tuple[int, int] | None:
    """The bytes a ``Range`` header in the ``bytes`` unit asks of a file of *size* bytes.

    One range of the ``bytes`` unit (``a-b``, ``a-`` or ``-n``), cut to
    the file's end and to at most *most* bytes: a browser playing a
    video asks for ``bytes=0-`` and takes what a 206 answer carries.

    Args:
        header: The request's ``Range`` header.
        size: The file's size.
        most: The most bytes one answer carries.

    Returns:
        The first and last byte (inclusive), or ``None`` when no byte
        of the file is asked for (a start past its end, a malformed
        header, several ranges).
    """
    match = _RANGE_RE.fullmatch(header.strip())
    if match is None or match.group(1) == match.group(2) == "":
        return None
    first, last = match.group(1), match.group(2)
    if first == "":
        start = max(size - int(last), 0)
        end = size - 1
    else:
        start = int(first)
        end = int(last) if last else size - 1
    end = min(end, size - 1, start + most - 1)
    if start > end:
        return None
    return start, end
