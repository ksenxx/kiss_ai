# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Show a tab of the user's own Chrome as a streamed Browser tab.

``attach_to_chrome`` and ``use_my_chrome`` drive tabs of a Chrome the
daemon did not launch, which a user at another computer, on a phone or
in front of a headless machine cannot see.  The daemon's Browser tab
service (:mod:`kiss.server.browser_tab`) streams such a tab to every
KISS surface, as it streams a page of its own browser, once the tool
that drives the tab hands it a :class:`MirrorSession`: the DevTools
protocol of that one tab, over whatever reaches it (the DevTools
endpoint the tool attached to, or the debugger of the Bridge
extension).

This module is the seam between the two sides.  A daemon registers
its service while it serves (:func:`set_mirrors`,
:func:`unset_mirrors`); the tools call :func:`mirror` and
:func:`unmirror`, which do nothing in a process without a serving
daemon and never raise: showing the tab is best effort, and must
neither fail nor slow the tool call.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class MirrorError(Exception):
    """A mirrored tab could not be attached, or did not run a DevTools command."""


class TabGoneError(MirrorError):
    """The mirrored tab no longer exists in its browser: nothing is left to show."""


class Taken(str):
    """Why a session ended, when its tab may still be there: its browser took the debugger away.

    A browser ends the debugger of a tab that closed and of one it lets
    nobody debug any more (the tab went to a page of the browser's own)
    in the same words.  The service keeps the Browser tab of a session
    that ended for this and attaches it again: an attach that finds the
    tab gone raises :class:`TabGoneError`.
    """


class MirrorSession(Protocol):
    """The DevTools protocol of one tab of a browser the daemon did not launch.

    Thread-safe; a method may block for a round trip to the browser.
    A session never closes, navigates or resizes its tab on its own.
    """

    def attach(
        self,
        on_event: Callable[[str, dict[str, Any]], None],
        on_detached: Callable[[str], None],
    ) -> None:
        """Start a DevTools session on the tab.

        Args:
            on_event: Called with the method and the params of every
                DevTools event of the tab, from any thread, in the
                order the browser sent them.
            on_detached: Called once, from any thread, with the reason,
                when the session ends other than through
                :meth:`detach`: the tab was closed, the user cancelled
                the debugger, the connection to the browser was lost.
                A :class:`Taken` reason leaves the tab's Browser tab
                open; any other closes it.

        Raises:
            TabGoneError: The browser has no such tab any more; the service
                closes the tab's Browser tab.
            MirrorError: The tab cannot be attached now (another
                debugger holds it, its browser cannot be reached); the
                service shows the reason and tries again when a viewer
                next shows the tab.
        """
        ...

    def send(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Run one DevTools command on the tab.

        Args:
            method: The command, e.g. ``"Page.startScreencast"``.
            params: Its parameters.

        Returns:
            The command's result.

        Raises:
            MirrorError: The session is not attached, or the browser
                refused the command or did not answer.
        """
        ...

    def detach(self) -> None:
        """End the session and leave the tab as it is; a no-op when not attached."""
        ...


class TabMirrors(Protocol):
    """What streams mirrored tabs: the daemon's Browser tab service."""

    def mirror(self, key: str, session: MirrorSession, url: str = "", title: str = "") -> None:
        """Show the tab *session* speaks for as a Browser tab on every surface.

        Returns at once; the tab is announced like one an agent opens
        with ``show_browser()``.  The session is attached only while a
        viewer has the tab on screen.

        Args:
            key: What names the mirrored tab among all mirrors, e.g.
                ``"chrome:412"``.  A key that is mirrored already keeps
                its Browser tab, and *session* is not used.
            session: The DevTools protocol of the tab.
            url: The page the tab shows, for the Browser tab's address.
            title: The page's title.
        """
        ...

    def unmirror(self, key: str) -> None:
        """Close the Browser tab of *key*'s mirror; the mirrored tab itself stays open.

        Args:
            key: The key given to :meth:`mirror`; one that is not
                mirrored is ignored.
        """
        ...


_mirrors: TabMirrors | None = None
_registering = threading.Lock()


def set_mirrors(mirrors: TabMirrors) -> None:
    """Register the service that streams mirrored tabs, in place of the one before.

    Args:
        mirrors: The Browser tab service of a daemon that starts to serve.
    """
    global _mirrors
    with _registering:
        _mirrors = mirrors


def unset_mirrors(mirrors: TabMirrors) -> None:
    """Unregister *mirrors*; a service registered since stays registered.

    Args:
        mirrors: The Browser tab service of a daemon that stops serving.
    """
    global _mirrors
    with _registering:
        if _mirrors is mirrors:
            _mirrors = None


def mirroring() -> bool:
    """Whether a service is registered: whether a tab handed to :func:`mirror` is shown at all.

    For a tool that has to ask its browser what to hand over: it
    need not ask in a process that shows nothing.
    """
    return _mirrors is not None


def mirror(key: str, session: MirrorSession, url: str = "", title: str = "") -> None:
    """Show the tab *session* speaks for as a Browser tab, if a daemon runs here.

    Args:
        key: What names the mirrored tab (:meth:`TabMirrors.mirror`).
        session: The DevTools protocol of the tab.
        url: The page the tab shows.
        title: The page's title.
    """
    mirrors = _mirrors
    if mirrors is None:
        return
    try:
        mirrors.mirror(key, session, url, title)
    except Exception:
        logger.warning("The Browser tab of %s could not be opened", key, exc_info=True)


def unmirror(key: str) -> None:
    """Close the Browser tab that mirrors *key*, if there is one.

    Args:
        key: The key given to :func:`mirror`.
    """
    mirrors = _mirrors
    if mirrors is None:
        return
    try:
        mirrors.unmirror(key)
    except Exception:
        logger.warning("The Browser tab of %s could not be closed", key, exc_info=True)
