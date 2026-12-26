# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The web app's sign-in window, driven by a brand's ``$KISS_HOME/signin`` hook.

A brand can want the user signed in to a service of its own (Seamless
Loop's hub, say).  It installs an executable ``$KISS_HOME/signin``, and
the daemon drives it over this protocol, one JSON object per stdout
line::

    signin status
        {"logged_in": bool, "email": str, "title": str,
         "providers": [{"id": str, "label": str}, ...]}

    signin login <provider id>
        first line  {"url": str}            the page to sign in on
        ... waits for the sign-in to end: the provider's redirect to the
            hook's own loopback port, or the redirect URL / code the user
            pasted into the window, which the daemon writes on its stdin
        last line   {"logged_in": true, "email": str}   and exit 0, or
                    {"error": str}                       and exit 1

Every page that sends ``ready`` while ``status`` says the user is not
logged in gets a ``signin`` event (``title``, ``providers``) once its
tabs are restored, and shows the window: one button per provider.  The
``status`` answer is cached for :data:`STATUS_CACHE_TTL` seconds and
dropped by a ``signinDone``, so a reconnect storm (every window of a
restarted daemon) runs the hook once; the answer is handed to the page
under the same lock that drops it, so a page never gets a ``signin``
after the ``signinDone`` that closed its window.  A click sends ``signinLogin``;
the daemon starts ``login`` and answers the window with ``signinUrl``,
then, when the hook exits, ``signinDone`` (broadcast, so the window
closes in every browser of this daemon) or ``signinError``.
``signinPaste`` forwards a pasted redirect URL or code to the hook's
stdin, for a browser on another machine, whose redirect to the hook's
loopback port cannot land; ``signinCancel`` ends the login.  A page
that lost the connection it clicked on sends the click's ``signinLogin``
again before it pastes: the running login then answers the connection
the page has now (:meth:`SigninLogin.start`).

Without the hook, or with a broken one (not executable, non-zero exit,
bad JSON, slow), the web app shows nothing: a brand's sign-in must never
lock the user out of their own daemon.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import struct
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

if sys.platform != "win32":
    import fcntl
    import termios
else:  # pragma: no cover — Windows-only branch
    import _winapi
    import msvcrt

from kiss.core.config import machine_home
from kiss.core.locked import locked_call
from kiss.core.processes import (
    child_environ,
    exited_unreaped,
    kill_process_group,
    popen_process_group,
    run_capped,
    terminate_process_group,
)

logger = logging.getLogger(__name__)

SIGNIN_HOOK = "signin"
"""Basename, under ``$KISS_HOME``, of the brand's sign-in hook."""

STATUS_TIMEOUT = 10.0
"""Seconds ``signin status`` may take before the daemon gives up on it."""

STATUS_CACHE_TTL = 60.0
"""Seconds one ``signin status`` answer serves every ``ready``: the hook is a process
(a Python interpreter for Seamless Loop) that every page load and reconnect would
otherwise run again, N at once after a daemon restart.  A sign-in through the window
drops the answer at once (:func:`_signed_in`); one made elsewhere (the brand's CLI)
shows after the TTL."""

HOOK_END_TIMEOUT = 2.0
"""Seconds a replaced or cancelled ``login`` hook gets to exit on SIGTERM before SIGKILL."""

HOOK_EXIT_POLL = 0.05
"""Seconds between the relay's looks, while the ``login`` hook's stdout is silent, at what
the pipe holds and whether the hook is still running (:func:`_hook_lines`)."""

OUTPUT_LIMIT = 1 << 20
"""Bytes of a hook's output the daemon holds: ``status``'s whole answer (more is a broken
hook), and the unfinished line of ``login`` (a line past it keeps its tail, no JSON object)."""

PASTE_LIMIT = 4096
"""Characters of a paste handed to the hook: enough for any redirect URL, less than a pipe holds."""

ENDED_ELSEWHERE = "The sign-in was ended from another window: click a button to start it again."
"""The ``signinError`` of a window whose login another window's click or "Not now" ended."""

OUTCOMES_KEPT = 64
"""The clicks whose login the daemon remembers having run (:meth:`SigninLogin.start`): more
than the windows a user has open, and a bound on what a page that clicks without end makes
the daemon keep."""

Reply = Callable[[dict[str, Any], bool], None]
"""Delivers an event to the window that clicked (``False``) or to every window (``True``)."""

StatusReply = Callable[[dict[str, Any]], None]
"""Delivers the ``signin`` event to the window whose ``ready`` asked for it."""


def signin_hook() -> Path | None:
    """The sign-in hook's path when ``$KISS_HOME/signin`` is an executable file, else ``None``."""
    hook = machine_home() / SIGNIN_HOOK
    if hook.is_file() and os.access(hook, os.X_OK):
        return hook
    return None


def _hook_env() -> dict[str, str]:
    """The hook's environment: the daemon's, with ``KISS_HOME`` spelled out."""
    return {**child_environ(), "KISS_HOME": str(machine_home())}


def _names_one_click(attempt: str) -> bool:
    """Whether *attempt* is a token no other click has, in any window: a UUID.

    The page makes one for each click (``genTabId`` of ``main.js``).  A
    page of an earlier version counted its clicks (``signin-1``, alike
    in every window), and a page that sends no token names nothing.
    """
    try:
        uuid.UUID(attempt)
    except ValueError:
        return False
    return True


def _parse(line: str) -> dict[str, Any]:
    """The JSON object on *line*, or ``{}`` when it holds none."""
    try:
        value = json.loads(line)
    except (ValueError, RecursionError):  # RecursionError: nested past the parser's depth
        return {}
    return value if isinstance(value, dict) else {}


def _unread_bytes(fd: int) -> int:
    """How many bytes the pipe read through *fd* holds that have not been read yet (0 at EOF)."""
    if sys.platform == "win32":  # pragma: no cover — Windows-only branch
        try:
            return int(_winapi.PeekNamedPipe(msvcrt.get_osfhandle(fd))[0])
        except BrokenPipeError:  # every write end closed and nothing left to read
            return 0
    return int(struct.unpack("i", fcntl.ioctl(fd, termios.FIONREAD, b"\0\0\0\0"))[0])


def _hook_lines(proc: subprocess.Popen[str]) -> Iterator[str]:
    """The lines of *proc*'s stdout until, once *proc* has exited, what it held then.

    EOF cannot bound the read: a helper the hook started with its stdout
    inherited (a browser opener, say) keeps the pipe's write end open
    for as long as it lives, which may be long after the hook printed
    its last line and exited.  So the pipe is looked at, every
    :data:`HOOK_EXIT_POLL` seconds while it is silent, for what it holds
    and for the hook's exit (the same on every platform: Windows has no
    readiness wait for a pipe), and at the exit exactly the bytes the
    pipe holds then (everything the hook wrote is among them) are read:
    a helper that keeps writing cannot keep the read going either.  The
    helper is left alone: it may be the user's browser.  The exit is
    seen without reaping the hook: reaping is for whoever holds the
    login's lock (:meth:`SigninLogin._relay`, :meth:`SigninLogin._end_locked`),
    so no pid is freed between a look at the hook and a signal to its group.
    """
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    pending = b""
    unread = None  # bytes the pipe held at the hook's exit that are still to read
    while unread is None or unread > 0:
        held = unread
        if held is None:
            exited = exited_unreaped(proc)
            held = _unread_bytes(fd)
            if exited:
                unread = held
                continue
            if not held:
                time.sleep(HOOK_EXIT_POLL)
                continue
        chunk = os.read(fd, min(held, 65536))
        if unread is not None:
            unread -= len(chunk)
        lines = (pending + chunk).split(b"\n")
        pending = lines.pop()[-OUTPUT_LIMIT:]
        for line in lines:
            yield line.decode("utf-8", errors="replace")
    if pending:
        yield pending.decode("utf-8", errors="replace")


_status_lock = threading.RLock()
_status_cache: tuple[float, dict[str, Any] | None] | None = None
"""``(expires_at, event)`` of the last ``signin status`` run, under ``_status_lock``."""


def send_signin(reply: StatusReply) -> None:
    """Hand *reply* the ``signin`` event when the page must sign in.

    Runs ``signin status``, at most once per :data:`STATUS_CACHE_TTL`
    seconds (concurrent callers wait for the one run and share its
    answer), and calls *reply* with the answer, a copy, while still
    holding the status lock: a sign-in that succeeds meanwhile waits for
    that lock to drop the answer and announce ``signinDone``
    (:func:`_signed_in`), so an answer computed before the sign-in is
    never delivered after it.  Nothing without a hook, when the hook
    says the user is logged in, when it offers no provider, and when it
    is broken (a non-zero exit, no JSON, or more than
    :data:`STATUS_TIMEOUT` seconds: logged, never shown).  Blocking:
    callers run it off the event loop.

    Args:
        reply: Delivers the event to the page; it only queues a frame.
    """
    hook = signin_hook()
    if hook is None:
        return
    locked_call(_status_lock, _send_cached_status, hook, reply)


def _signed_in(reply: Reply, email: str) -> None:
    """Drop the cached answer and tell every window ``signinDone`` (lock held).

    One step with :func:`_send_cached_status`'s delivery, so no window
    gets a ``signin`` after the ``signinDone`` that closed its window.
    """
    global _status_cache
    _status_cache = None
    reply({"type": "signinDone", "email": email}, True)


def _send_cached_status(hook: Path, reply: StatusReply) -> None:
    """Deliver the cached ``signin`` event of *hook*, run anew once expired (lock held)."""
    global _status_cache
    now = time.monotonic()
    if _status_cache is None or now >= _status_cache[0]:
        _status_cache = (now + STATUS_CACHE_TTL, _query_status(hook))
    if _status_cache[1] is not None:
        reply(dict(_status_cache[1]))


def _query_status(hook: Path) -> dict[str, Any] | None:
    """Run ``signin status`` of *hook*; the ``signin`` event it calls for, else ``None``.

    In a process group of its own, ended whole at :data:`STATUS_TIMEOUT`:
    a child the hook started must not outlive it.
    """
    try:
        run = run_capped(
            [str(hook), "status"], limit=OUTPUT_LIMIT, timeout=STATUS_TIMEOUT, env=_hook_env()
        )
    except OSError as exc:
        logger.warning("sign-in hook %s failed: %s", hook, exc)
        return None
    stdout = run.stdout.decode("utf-8", errors="replace").strip()
    status = _parse(stdout.splitlines()[-1] if stdout else "")
    if run.returncode != 0 or run.truncated or not status:
        logger.warning(
            "sign-in hook %s: status exited %s (timed out %s, truncated %s) with %r",
            hook,
            run.returncode,
            run.timed_out,
            run.truncated,
            stdout[-200:],
        )
        return None
    if status.get("logged_in"):
        return None
    listed = status.get("providers")
    providers = [
        {"id": str(p["id"]), "label": str(p.get("label") or p["id"])}
        for p in (listed if isinstance(listed, list) else [])
        if isinstance(p, dict) and p.get("id")
    ]
    if not providers:
        return None
    return {
        "type": "signin",
        "title": str(status.get("title") or "Sign in"),
        "providers": providers,
    }


class SigninLogin:
    """The daemon's one running ``signin login``: start it, feed it a paste, end it.

    One login at a time: a new :meth:`start` ends the running one, so a
    second click (another window's, a retry, the other provider) never
    leaves two hooks waiting on two loopback ports.  A window whose
    login another window ended is told so (:data:`ENDED_ELSEWHERE`),
    and its pastes never reach the login that replaced its own
    (:meth:`paste`).  A login answers the connection of its click, or
    the one its page has since named the click on again (:meth:`start`).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._owner = ""
        """The window whose :meth:`start` ran ``_proc`` (``""``: none to tell), with the
        provider it clicked, the click's attempt token and its reply; all under ``_lock``."""
        self._provider = ""
        self._attempt = ""
        self._reply: Reply | None = None
        self._url = ""
        """The sign-in page ``_proc`` has named (``""``: none yet), under ``_lock``."""
        self._outcomes: dict[str, dict[str, Any] | None] = {}
        """The clicks, by the token that names each among every window's, whose login this
        object has run, oldest first and :data:`OUTCOMES_KEPT` at most, each with the last
        answer of its hook (``None``: none, the login runs or was ended); under ``_lock``."""
        self._ending: list[threading.Thread] = []
        """The :meth:`_end` threads of ended hooks not yet gone, under ``_lock``."""
        self._closed = False
        """Set by :meth:`close`, under ``_lock``: no :meth:`start` runs a hook any more."""
        self._announced = 0
        """The ``signinDone`` announcements made (:meth:`_announce`), counted under ``_lock``."""

    def start(self, provider: str, reply: Reply, owner: str = "", attempt: str = "") -> None:
        """Run ``signin login`` *provider*; relay its lines to *reply* from a thread.

        The window that clicked gets ``signinUrl`` (``provider``, ``url``)
        as soon as the hook prints the page to open, then ``signinError``
        when the hook fails; ``signinDone`` (``email``) goes to every
        window.  A hook that cannot start, or whose relay thread cannot,
        or that prints no URL first, is a ``signinError`` too.  After
        :meth:`close` no hook is run, and nothing is sent; nor for a
        click that waited for the lock while a sign-in was announced:
        the ``signinDone`` closed its window, so its hook would wait
        for a paste nobody can give.

        A click this object has run the login of, made again (its
        *attempt* is a token no other click has), starts nothing: its
        page lost the connection it clicked on, where the login's
        answers went, and names the click on the one it has now.  The
        running login answers *reply* from here on, and names its page
        again if it has one; a login that is over gives *reply* the
        last answer of its hook (its ``signinError``, or ``signinDone``)
        and nothing when it was ended instead: its window pastes into a
        login that is gone, and is told so then.

        Args:
            provider: The provider id from the ``signin`` event.
            reply: Delivers an event to the clicking window
                (``reply(event, False)``) or to every window
                (``reply(event, True)``).
            owner: The clicking window (its connection id): the one
                told when another window ends this login, and the one
                whose own running login this click ends silently.
            attempt: The click's token (``""``: the page sent none): a
                :meth:`paste` naming another one is not for this login.
        """
        hook = signin_hook()
        announced = self._announced  # read before the wait for the lock
        with self._lock:
            if self._closed:  # the daemon is shutting down: a hook would outlive it
                return
            if announced != self._announced:  # signed in meanwhile: the window is gone
                return
            if attempt in self._outcomes:  # the click of a login run here, made again
                answer = self._outcomes[attempt]
                if self._proc is not None and attempt == self._attempt:
                    self._owner, self._reply = owner, reply
                    url = {"type": "signinUrl", "provider": self._provider, "url": self._url}
                    answer = url if self._url else None
                if answer is not None:
                    reply(answer, False)
                return
            if hook is None:  # nothing to run: the running login, if any, stays
                error = {"type": "signinError", "provider": provider, "error": "no sign-in hook"}
                reply(error, False)
                return
            self._end_locked(owner)
            try:
                # In a group of its own: a helper the hook starts (and
                # that inherits its stdout) is ended with it, or the
                # relay would stay blocked on the pipe the helper holds.
                proc = popen_process_group(
                    [str(hook), "login", provider],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    encoding="utf-8",
                    errors="replace",  # output that is not UTF-8 is not JSON, not a crash
                    env=_hook_env(),
                )
            except (OSError, ValueError) as exc:  # ValueError: a NUL in the provider id
                reply({"type": "signinError", "provider": provider, "error": str(exc)}, False)
                return
            assert proc.stdin is not None
            os.set_blocking(proc.stdin.fileno(), False)  # see paste()
            self._proc = proc
            self._owner, self._provider, self._reply = owner, provider, reply
            self._attempt, self._url = attempt, ""
            if _names_one_click(attempt):
                self._outcomes[attempt] = None
                if len(self._outcomes) > OUTCOMES_KEPT:
                    del self._outcomes[next(iter(self._outcomes))]
        thread = threading.Thread(
            target=self._relay,
            args=(proc, provider, reply, attempt),
            name="signin-login",
            daemon=True,
        )
        try:
            thread.start()
        except RuntimeError as exc:  # no thread to be had: nothing would read the hook
            with self._lock:
                if self._proc is proc:  # else cancel() or a newer start() ended it: silent
                    self._end_locked()
                    reply({"type": "signinError", "provider": provider, "error": str(exc)}, False)
            assert proc.stdout is not None
            proc.stdout.close()  # the relay's job, done here for want of one

    def paste(self, text: str, owner: str = "", attempt: str = "") -> bool:
        """Write the pasted redirect URL or code to the running hook's stdin.

        Only a paste for the click that started the hook reaches it.  One
        from another window that has clicked is refused: that window's
        own login was replaced or has ended, and the paste was on its
        way, or typed into the paste row its window still shows.  So is
        one naming another attempt than the hook's click.  A page that
        reconnected since its click names the click again before it
        pastes (:meth:`start`) and is the login's window from then on;
        one that does not pastes on a connection that has
        clicked nothing (``owner=""``): it is recognised by the attempt,
        which it must name.  The page names every click by an id no
        other click has, in any window, so the attempt tells the
        windows apart.  A page of an earlier version counts its clicks
        instead, alike in every window: that is why a connection that
        has clicked is still held to its own login, and such a page,
        reconnected after its login was replaced by a click counted the
        same, is taken for the replacement's.

        The text is cut to :data:`PASTE_LIMIT` characters (a redirect URL
        or a code is far shorter) and written to the non-blocking pipe
        in one ``os.write``: a paste that does not fit because the hook
        is not reading is refused, never parked on the pipe.  A parked
        writer would hold up :meth:`cancel`, the next :meth:`start` and
        the close of the pipe after the hook's exit (hence its
        ``signinDone``) for as long as any process holding the pipe's
        read end lives, which a descendant of the hook may well do
        after the hook itself is gone.  As nothing can block, the write
        happens under the lock, so the stream is closed only once no
        paste can reach it any more.

        Args:
            text: The pasted redirect URL or code.
            owner: The pasting window (its connection id), ``""`` for
                a connection that has started no login.
            attempt: The token of the click the paste is for, ``""``
                when the page sent none.

        Returns:
            ``False`` when no login is running (or the paste is not for
            the running one, or the hook closed its stdin, or is not
            reading it), so the window can say so.  A paste that a
            nearly full pipe took only in part ends the login: only a
            write of at most ``PIPE_BUF`` bytes is all or nothing, and
            the part written, with no newline, would be glued to the
            next paste the hook reads.
        """
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None or proc.stdin is None:
                return False
            if owner != self._owner and (owner or not attempt):  # another window's
                return False
            if attempt and attempt != self._attempt:  # another click's
                return False
            data = (text.strip()[:PASTE_LIMIT] + "\n").encode()
            try:
                written = os.write(proc.stdin.fileno(), data)
            except (OSError, ValueError):  # the pipe is full, closed or gone
                return False
            if written < len(data):  # cut short: the stream now holds a line fragment
                self._end_locked()
                return False
        return True

    def cancel(self, owner: str = "") -> None:
        """End the running login, if any; its relay thread then stays silent.

        Returns at once: the hook is sent SIGTERM here, and a thread
        sees it gone (:meth:`_end_locked`).

        Args:
            owner: The window that cancels (its connection id); another
                window's login is told that it was ended.
        """
        with self._lock:
            self._end_locked(owner)

    def close(self) -> None:
        """End the running login for good: no :meth:`start` runs a hook from here on.

        For the daemon's shutdown, during which a click may still be
        on its way to :meth:`start` (its thread not yet at the lock):
        the hook it then ran would have no one left to end it.  Returns
        at once, like :meth:`cancel`.
        """
        with self._lock:
            self._closed = True
            self._end_locked()

    def shutdown(self) -> None:
        """End the running login for good and wait, bounded, until every ended hook is gone.

        For the daemon's shutdown: the :meth:`_end_locked` threads are
        daemon threads, which the interpreter's exit abandons, so a hook
        that ignored SIGTERM would otherwise live on past the daemon
        with a pipe to nowhere.  Waits :data:`HOOK_END_TIMEOUT` seconds
        plus one for all of them together.
        """
        self.close()
        with self._lock:
            threads = list(self._ending)
        deadline = time.monotonic() + HOOK_END_TIMEOUT + 1.0
        for thread in threads:
            thread.join(max(0.0, deadline - time.monotonic()))

    def _end_locked(self, by: str = "") -> None:
        """End the running hook and forget it (the lock is held).

        The window that started it is told (:data:`ENDED_ELSEWHERE`)
        when *by* names another one: it is waiting for an answer the
        hook's relay no longer sends.  Its own cancel or new click, and
        an end naming no window (the daemon's shutdown), stay silent.

        Its stdin is closed and its process group is sent SIGTERM at
        once; a thread (:meth:`_end`) then kills whatever of the group
        ignores that after :data:`HOOK_END_TIMEOUT` seconds.  (The relay
        thread cannot do this: it is reading the hook's stdout.)  With no
        thread to be had, the group is seen out here, bounded the same
        way.  A hook that has exited already (reaped here; the relay
        thread reaps only under the lock, and only the hook still current)
        is signalled nothing: a reaped pid may be a stranger's by now, and
        a helper the hook left behind is left alone as after any exit of
        its own.  Whether it has is settled before its stdin is closed: a
        hook that exits on that close (EOF on its ``read``) must still be
        ended with its group.
        """
        proc, self._proc = self._proc, None
        if proc is None:
            return
        exited = proc.poll() is not None
        assert proc.stdin is not None
        proc.stdin.close()
        if by and self._owner not in ("", by):
            error = {"type": "signinError", "provider": self._provider, "error": ENDED_ELSEWHERE}
            self._tell(error)
        if exited:
            return
        try:
            kill_process_group(proc.pid, signal.SIGTERM)
        except OSError:
            proc.terminate()
        thread = threading.Thread(target=self._end, args=(proc,), name="signin-end", daemon=True)
        try:
            thread.start()
        except RuntimeError:
            terminate_process_group(proc, HOOK_END_TIMEOUT)
            return
        self._ending.append(thread)

    def _end(self, proc: subprocess.Popen[str]) -> None:
        """Thread body of :meth:`_end_locked`: see the ended *proc* and its group out."""
        terminate_process_group(proc, HOOK_END_TIMEOUT)
        with self._lock:
            self._ending.remove(threading.current_thread())

    def _tell(self, event: dict[str, Any]) -> None:
        """Send *event* to the window the login last started answers (the lock is held)."""
        assert self._reply is not None
        self._reply(event, False)

    def _conclude(self, attempt: str, event: dict[str, Any]) -> None:
        """Send *event*, the last answer of the hook last started, the one of the click
        *attempt*, to its window, and keep it for that click made again (the lock is held)."""
        if attempt in self._outcomes:
            self._outcomes[attempt] = event
        self._tell(event)

    def _relay(
        self, proc: subprocess.Popen[str], provider: str, reply: Reply, attempt: str
    ) -> None:
        """Thread body of :meth:`start`: the hook's first and last lines, as events.

        They go to the window the login answers when they are sent: the
        one that clicked (*reply*), or the one that click was made again
        from since (:meth:`start`).

        A hook that :meth:`cancel` or a newer :meth:`start` has ended by
        the time a line is read sends nothing: its URL (a dead loopback
        port) must not reach the window after the replacement's, so the
        "still current" check and the send happen under the lock (the
        reply only queues the frame).  Its failure at the end is sent
        the same way: a retry that started between the check and the
        send would otherwise see the old failure reported after its own
        URL.  A first line that names no page, and is no verdict either,
        ends the hook: it would wait for a sign-in the window offers no
        way to make.  A sign-in that succeeded is announced
        (:meth:`_announce`) whoever ended the hook since: the user is
        signed in.  The lines are read until the hook's exit
        (:func:`_hook_lines`), so a helper that outlives it with its
        stdout cannot hold up the result.
        """
        assert proc.stdout is not None
        lines = _hook_lines(proc)
        first = _parse(next(lines, ""))
        url = first.get("url")
        with self._lock:
            if self._proc is proc and url:
                self._url = str(url)
                self._tell({"type": "signinUrl", "provider": provider, "url": self._url})
            elif self._proc is proc and not (first.get("logged_in") or first.get("error")):
                self._end_locked()
                error = "the sign-in hook printed no sign-in page"
                failure = {"type": "signinError", "provider": provider, "error": error}
                self._conclude(attempt, failure)
        last = first
        for line in lines:
            if line.strip():
                last = _parse(line)
        with self._lock:
            if self._proc is not proc:  # ended by cancel() or a newer start()
                proc.stdout.close()
                # _end_locked() closed its stdin and reaps it, after its group's signals.
                if not last.get("logged_in"):
                    return
            else:
                self._proc = None
                proc.wait()  # at once: the lines ran out at its exit; reaped by the lock holder
                proc.stdout.close()
                # Closed here, not left to the Popen's finaliser (a ResourceWarning
                # and a pipe held open until the collector gets to it).  No paste()
                # reaches the stream any more (it is not the current hook's), and
                # the stream buffers nothing (paste() writes the descriptor), so
                # the close cannot block or fail.
                assert proc.stdin is not None
                proc.stdin.close()
                if proc.returncode != 0 or not last.get("logged_in"):
                    error = last.get("error") or (
                        f"the sign-in hook exited with status {proc.returncode}"
                    )
                    failure = {"type": "signinError", "provider": provider, "error": str(error)}
                    self._conclude(attempt, failure)
                    return
        locked_call(_status_lock, self._announce, reply, str(last.get("email") or ""), attempt)

    def _announce(self, reply: Reply, email: str, attempt: str) -> None:
        """End any login still running and tell every window ``signinDone`` (status lock held).

        The window of the click *attempt*, whose login succeeded, gets
        it again when it names that click once more (:meth:`start`): it
        may have been without a connection for the announcement.

        A login started since the one that succeeded (another click
        displaced it, or came after its end) waits for nothing: the
        ``signinDone`` closes its window too.  The end and the
        announcement are one step under this lock, so no login started
        before the announcement outlives it, and a click waiting for the
        lock meanwhile runs no hook (:meth:`start`).  The order of the two locks
        (status, then this one, held only briefly) keeps :meth:`close`
        from ever waiting on a ``status`` run.
        """
        with self._lock:
            self._end_locked()
            if attempt in self._outcomes:
                self._outcomes[attempt] = {"type": "signinDone", "email": email}
            _signed_in(reply, email)
            self._announced += 1
