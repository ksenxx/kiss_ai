# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""HTML documents a chat page staged for its "Open in Browser" button.

A browser tab cannot be handed a file of the daemon's machine: a remote
page has no ``file://`` access to it and the page's origin serves no
files.  So the page uploads the document its preview shows
(``stageHtmlView``, pictures inlined) under a random token and opens
``/view/<token>/<name>`` in a new tab, which
:meth:`~kiss.server.web_server.RemoteAccessServer._html_view_response`
answers from the :class:`HtmlViews` of the daemon.

The documents are kept in memory only, at most :data:`MAX_DOCUMENTS` of
them and :data:`MAX_BYTES` in total, the oldest dropped first.  The
upload and the tab's request race, so a request that comes first waits
for the upload (:meth:`HtmlViews.get`).

A request asks for no sign-in, so a document also keeps who sent the
command that staged it, and the context of that command, as a
``/file/`` link does (:mod:`kiss.server.file_links`): the document is
that user's.  No new upload is kept for a user whom the daemon works
for no longer or whose files are closed, and at every request a
document is served only while neither is so (:func:`_unserved`).  The
documents that nobody asks for go by two calls of the module that
knows the users:
:meth:`HtmlViews.forget_user` drops those of a user whose files are
deleted or locked, by the user's name, and
:meth:`HtmlViews.forget_senders` those of the senders the daemon
works for no longer, which is all it asks.  The module that knows
the users makes the first call whenever a user's files are closed (a
lock, a sign-out, the seal of an idle store, a stay that ended), so
no document outlasts the files it was staged from.
"""

from __future__ import annotations

import asyncio
import contextvars
import os
import re
import threading
from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

from kiss.core import guest, singularity, user_context

TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{16,64}")
"""What a document's token looks like: the page mints 16 random bytes in hex."""
MAX_DOCUMENTS = 8
"""The most documents kept."""
MAX_BYTES = 64 * 1024 * 1024
"""The most UTF-8 bytes the kept documents hold together (one frame carries no more)."""
WAIT_SECONDS = 10.0
"""How long a request waits for a document that is not staged yet."""
MAX_WAITERS = 8
"""The most requests that wait at a time; a further one is answered at once."""
RESPONSE_HEADERS = [
    (
        "Content-Security-Policy",
        "sandbox allow-scripts allow-popups allow-popups-to-escape-sandbox "
        "allow-forms allow-modals allow-downloads",
    ),
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "no-referrer"),
]
"""The headers every answer carrying a staged document must have.

``sandbox`` without ``allow-same-origin`` gives the document an opaque
origin: its scripts run, but cannot reach the storage, the cookies or
the WebSocket of the chat page, which the same host serves.  That
isolation is why a document is only ever served under these headers.
"""


class _Staged(NamedTuple):
    """A staged document and whose it is.

    Attributes:
        document: The document's UTF-8 bytes.
        sender: The stamps of the command that staged it (``user``,
            ``isOwner``, ``userEpoch``).
        context: The context of that command, which says whose files
            the document came from.
    """

    document: bytes
    sender: dict[str, Any]
    context: contextvars.Context


def _closed() -> bool:
    """Say whether the files of whoever the calling code runs for look closed at this moment.

    A guest of the machine has a private KISS home
    (:attr:`~kiss.core.user_context.UserContext.store`).  The module
    that seals it (``multiuser.user_store``,
    :mod:`kiss.core.singularity`) marks an open one with the file
    ``store.open`` beside it: the mark is written last when the home
    is opened and goes first when it is sealed, before the folder
    does, and neither is there once the home is deleted.  That
    module also says when the home is locked with a user key: from
    the first step of the lock on, also when the seal then fails and
    folder and mark stay.  All of these are looks, and nothing is
    held for them: whoever holds a store keeps it from being sealed
    for that moment, and a user who locks it then is told that it is
    in use.  The owner has no such home (no guest context): the
    owner's files are never closed.  A guest whom that module does
    not answer for is not served.

    Raises:
        OSError: Nobody can tell whether the store is locked.
    """
    ctx = user_context.current()
    if ctx is None:
        return False
    # The folder and its mark first: what cannot be looked at counts as missing.
    if not (os.path.isdir(ctx.store) and os.path.lexists(ctx.store.with_name("store.open"))):
        return True
    stores = singularity.module("multiuser.user_store")
    locked: bool = stores is None or stores.locked(ctx.user)
    return locked


def _unserved(
    gone: Callable[[dict[str, Any]], object], sender: dict[str, Any], wait: bool = False,
) -> bool:
    """Say whether no document of *sender* is kept or served at this moment.

    Called in the context of the command that staged the document, on
    a thread that may wait.  None is kept or served for a sender that
    *gone* names, nor for a guest of the machine whose files look
    closed (:func:`_closed`).

    Args:
        gone: Says whether the daemon works for a sender no longer, by
            the sender's stamps: ``TaskRunner._removed_user_refusal``.
        sender: The stamps of the command that staged the document.
        wait: Whether files that look closed are asked for: for the
            upload of a document.  They are asked for as for any
            work of a page's command
            (:func:`kiss.core.guest.store_held`), which waits for
            files that are being opened and refuses the ones that
            are not open: the closed ones, and those that nobody
            has started to open.  A request names no user: it
            waits for nobody's files and holds none.

    Raises:
        OSError: As :func:`_closed`.
    """
    if gone(sender):
        return True
    if not _closed():
        return False
    if not wait:
        return True
    try:
        with guest.store_held():
            return False
    except guest.Refused:
        return True


class HtmlViews:
    """The documents staged on one daemon, oldest first.

    :meth:`stage` and :meth:`get` run on the daemon's event loop;
    :meth:`forget_user` and :meth:`forget_senders` on any thread.

    Attributes:
        waiting: The requests waiting for their document right now.
    """

    def __init__(self) -> None:
        self._documents: dict[str, _Staged] = {}
        # The documents being staged, until it is known that their sender is still served
        # (:meth:`stage`): no request gets them yet, and they take no document's place.
        self._undecided: dict[str, _Staged] = {}
        self._lock = threading.Lock()
        self._staged = asyncio.Condition()
        self.waiting = 0

    async def stage(
        self, token: str, html: str, sender: dict[str, Any],
        gone: Callable[[dict[str, Any]], object],
    ) -> None:
        """Keep *html* as the document of *token* and wake the requests waiting for it.

        Called in the context of the command that carries the
        document: the document keeps a copy of it, to be asked about
        in.  A malformed token is ignored.  No document is kept for a
        sender who is not served (:func:`_unserved`, which waits for
        files that are being opened) or whose documents were dropped
        while that was asked, nor for one that it cannot be asked
        about: what the question raises is raised here.  The oldest
        documents are dropped until the limits hold again.

        Args:
            token: The page's random name for the document.
            html: The document's text.
            sender: The stamps of the command that say who sent it
                (``user``, ``isOwner``, ``userEpoch``): whose the
                document is.
            gone: Says whether the daemon works for a sender no longer,
                by the sender's stamps: the question every request
                for the document goes by (:meth:`get`) and the
                documents are looked through with
                (:meth:`forget_senders`).  Asked on a worker thread
                (it may block), while the document waits apart from
                those that are served, where it pushes out nobody's
                document and the look through the documents finds it.
        """
        if not TOKEN_RE.fullmatch(token):
            return
        # JSON may carry a lone surrogate, which has no UTF-8 form.
        staged = _Staged(
            html.encode("utf-8", errors="replace"), sender, contextvars.copy_context(),
        )
        with self._lock:
            self._undecided[token] = staged
        kept = False
        try:
            kept = not await asyncio.to_thread(_unserved, gone, sender, True)
        finally:
            with self._lock:
                # Another one, or none: staged again or dropped meanwhile.
                if self._undecided.get(token) is staged:
                    del self._undecided[token]
                    if kept:
                        self._documents[token] = staged
                        while (
                            len(self._documents) > MAX_DOCUMENTS
                            or sum(len(one.document) for one in self._documents.values())
                            > MAX_BYTES
                        ):
                            del self._documents[next(iter(self._documents))]
        if kept:
            async with self._staged:
                self._staged.notify_all()

    def _kept(self, token: str) -> _Staged | None:
        """Return the document kept under *token*, ``None`` when there is none."""
        with self._lock:
            return self._documents.get(token)

    async def get(
        self, token: str, gone: Callable[[dict[str, Any]], object],
    ) -> bytes | None:
        """Return the document staged under *token*, waiting for one still on its way.

        A request for a well-formed token that is not staged waits up to
        :data:`WAIT_SECONDS` for it, unless :data:`MAX_WAITERS` requests
        are waiting already.  A document whose sender is not served
        (:func:`_unserved`) is none from the request that finds it so:
        it is dropped, and the answer is that of a token no document
        has.  So is the answer for a document that was dropped while
        that was asked.  What the question raises is raised here, and
        nothing is served.

        Args:
            token: The token the request names.
            gone: Says whether the daemon works for a sender no longer,
                by the stamps the document was staged with
                (:meth:`stage`).  Asked on a worker thread, in the
                context the document was staged in.

        Returns:
            The document's UTF-8 bytes, or ``None`` when there is none.
        """
        async with self._staged:
            if (
                self._kept(token) is None
                and TOKEN_RE.fullmatch(token)
                and self.waiting < MAX_WAITERS
            ):
                self.waiting += 1
                try:
                    async with asyncio.timeout(WAIT_SECONDS):
                        await self._staged.wait_for(partial(self._kept, token))
                except TimeoutError:
                    pass
                finally:
                    self.waiting -= 1
        staged = self._kept(token)
        if staged is None:
            return None
        # A copy: one context cannot be entered by two threads at once,
        # and two requests may ask for one document at a time.
        unserved = await asyncio.to_thread(
            staged.context.copy().run, _unserved, gone, staged.sender,
        )
        with self._lock:
            # Another one, or none: staged again or dropped meanwhile.
            if self._documents.get(token) is not staged:
                return None
            if unserved:
                del self._documents[token]
                return None
        return staged.document

    def forget_user(self, user: str) -> None:
        """Drop every document that *user* staged: nothing of them is kept.

        For the module that deletes or locks all a machine keeps for a
        guest (``multiuser``, :mod:`kiss.core.singularity`): the text
        of each document the guest's pages uploaded and the context of
        the command go with the files.  Such a document is answered
        as a token no document has from then on (:meth:`get`), one
        that is being staged is not kept (:meth:`stage`), and the
        guest's next ``stageHtmlView`` stages a new one.

        Args:
            user: The guest's address, as the stamps of the guest's
                commands have it (``user``).
        """
        with self._lock:
            for documents in (self._documents, self._undecided):
                theirs = [
                    token for token, staged in documents.items()
                    if staged.sender.get("user") == user
                ]
                for token in theirs:
                    del documents[token]

    def forget_senders(self, gone: Callable[[dict[str, Any]], object]) -> None:
        """Drop the documents of every sender that *gone* names: nothing of them is kept.

        For the module that knows when the daemon works for somebody
        no longer (``multiuser``, :mod:`kiss.core.singularity`): a
        guest who was taken off the machine, or whose address went to
        another holder.  None is kept for such a sender
        (:meth:`stage`) and a request for such a document drops it
        (:meth:`get`); this drops the documents that nobody asks for.

        Args:
            gone: Says whether the documents of a sender go, by the
                stamps the documents were staged with (:meth:`stage`).
                Asked once for each document, without the lock: it
                may block.
        """
        with self._lock:
            all_staged = [
                (token, staged)
                for documents in (self._documents, self._undecided)
                for token, staged in documents.items()
            ]
        theirs = [(token, staged) for token, staged in all_staged if gone(staged.sender)]
        with self._lock:
            for token, staged in theirs:
                for documents in (self._documents, self._undecided):
                    # Another one, or none: staged again or pushed out meanwhile.
                    if documents.get(token) is staged:
                        del documents[token]
