# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The DevTools endpoint an agent attaches to on the Browser tab's browser.

For a viewer on a HiDPI screen the Browser tab draws a page enlarged:
``zoom`` times its CSS size (:mod:`kiss.server.browser_tab`).  The
browser then takes pointer positions in the pixels of that picture, and
a screenshot taken over another DevTools connection puts the page back
to its plain size.  An agent drives the page through its own DevTools
client (Playwright's ``connect_over_cdp``), which knows nothing of the
zoom and speaks CSS pixels.  :class:`CdpRelay` stands between the two.
It forwards every message as it is, except, for the page of a tab:

* an ``Input`` command, whose pointer position it multiplies by the
  page's zoom, so that a click lands where the agent aimed.  While the
  service changes that page's zoom (:meth:`CdpRelay.hold`) the command
  waits for the zoom it will meet, and the change for the browser's
  answer to the commands the page already has.  A connection is
  forwarded in the order it was sent, so what the same agent sent
  after that command waits behind it, for its other pages too.  For
  the agents a hold therefore ends after ``_HOLD_TIMEOUT`` seconds,
  released or not: a page that hangs in the change holds up an
  agent's connection no longer, and its pointer events pass from then
  on, at a zoom they may not meet.
* ``Page.captureScreenshot``, which it has the service take, through
  the session that sets the zoom and in turn with its changes: Chrome
  ends a screenshot by putting back the metrics the page had for that
  session when it began.

A page drawn at its plain size gets the positions the agent sent.

The relay acts on the commands of flattened sessions only (``flatten``
in ``Target.attachToTarget`` and ``Target.setAutoAttach``, which is
how Playwright attaches).  A command nested in the deprecated
``Target.sendMessageToTarget`` passes as it is: its positions are taken
in the picture's pixels, and its screenshot is the browser's own, which
leaves an enlarged page at its plain size.

The browser's answer to a pointer event is no proof that the page has
handled it: Chrome answers the oldest unanswered one of every session
when the page has handled one, a viewer's or another agent's sent
before it.  A change that waited for that answer alone reached the
page ahead of the event, which then landed where another zoom put it:
seen with an agent and a viewer pressing at once on a machine with two
to three times as much work as cores.  So when :meth:`CdpRelay.hold`
has returned, the service waits for the page itself before it changes
the zoom (``BrowserTabService._handled``).

The relay has a thread and an event loop of its own.  What an agent and
the browser say to each other must not wait for the Browser tab
service's loop, which carries the frames of every page it streams and
whose stall would look to the agent like a browser that hangs.  Only a
screenshot goes through that loop, where the pages' sessions live.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import http
import json
import logging
import socket
import threading
import uuid
from collections.abc import Callable, Coroutine
from typing import TYPE_CHECKING, Any

from websockets.asyncio.client import ClientConnection, connect
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed, InvalidHandshake

if TYPE_CHECKING:
    from websockets.http11 import Request, Response

logger = logging.getLogger(__name__)

# What a message must contain to be worth parsing: one that may be one
# of the events or of the commands the relay acts on (the parsed method
# decides).
_ATTACHED = '"Target.attachedToTarget"'
_DETACHED = '"Target.detachedFromTarget"'
_INPUT = '"Input.'
_CAPTURE = '"Page.captureScreenshot"'
# The one ``Input`` command whose position Chrome takes in whole pixels.
_WHOLE_PIXELS = "Input.emulateTouchFromMouseEvent"
# How long the browser, a local process, gets to accept an agent's
# connection, and either side to answer a close before its socket is
# dropped: together what :meth:`CdpRelay.close` can take.
_CONNECT_TIMEOUT = 5.0
_CLOSE_TIMEOUT = 1.0
# The browser's answer to an ``Input`` command is shorter than this, and
# a hold waits no longer than that for the answers still to come: a page
# whose script hangs answers none.
_ANSWER_LENGTH = 1024
_ANSWER_TIMEOUT = 1.0
# How long a hold keeps the agents' pointer events back at most: a page
# that hangs in the change must not stop an agent's connection for as
# long as it hangs.  A page that answers is held for less: 0.05 s for a
# change of its size or scale and 0.2 s for a screenshot of 3840x2160
# pixels on an idle machine; with 80 browser tests at once on 80 cores,
# 2.3 s at most where sizes and scales change and 3.8 s for such a
# screenshot.
_HOLD_TIMEOUT = 5.0


def _settle(held: concurrent.futures.Future[None]) -> None:
    """Tell the caller of a hold that it may go on, unless it was told or waits no more."""
    with contextlib.suppress(concurrent.futures.InvalidStateError):
        held.set_result(None)


def _scale_points(params: dict[str, Any], zoom: float, whole: bool) -> None:
    """Turn the pointer positions of an ``Input`` command from CSS pixels into the picture's.

    Args:
        params: The command's parameters, changed in place: ``x`` and
            ``y`` of a mouse or drag event and of every touch point.
        zoom: How many times its CSS size the page is drawn.
        whole: Whether the browser takes the command's position in
            whole pixels only: the nearest are sent.
    """
    for point in (params, *params.get("touchPoints", ())):
        for axis in ("x", "y"):
            if axis in point:
                scaled = point[axis] * zoom
                point[axis] = round(scaled) if whole else scaled


class CdpRelay:
    """One browser's DevTools endpoint as agents see it, from its creation to :meth:`close`.

    Attributes:
        url: ``ws://127.0.0.1:<port>/devtools/browser/<id>``; the id is
            minted here, so it names this browser instance as the
            browser's own endpoint does.
    """

    def __init__(
        self,
        browser_url: Callable[[], str],
        zoom: Callable[[str], float | None],
        screenshot: Callable[[str, dict[str, Any]], Coroutine[Any, Any, dict[str, Any]]],
        pages_loop: asyncio.AbstractEventLoop,
    ) -> None:
        """Listen for agents on a free local port, on a thread of the relay's own.

        Args:
            browser_url: Returns the browser's own DevTools endpoint;
                asked, on the relay's thread, when an agent connects.
            zoom: For the Chromium target id of a tab's page, how many
                times its CSS size the page is drawn; ``None`` for any
                other target.  Called on the relay's thread.
            screenshot: Takes the screenshot of the tab's page with the
                given target id for the given ``Page.captureScreenshot``
                parameters, and returns the command's result.  Run on
                *pages_loop*.
            pages_loop: The Browser tab service's event loop, on which
                :meth:`hold`, :meth:`release` and :meth:`close` are
                called.

        Raises:
            OSError: No local port can be listened on.
            RuntimeError: No thread can be started to serve it.
        """
        self._browser_url = browser_url
        self._zoom = zoom
        self._screenshot = screenshot
        self._pages_loop = pages_loop
        # Whether close() was called; of the pages' loop, like the calls it guards.
        self._closed = False
        # Of the relay's loop.  Per page between a hold and its release,
        # by its target id: the event that ends the hold, set once the
        # page's pointer events are held back no more.
        self._held: dict[str, asyncio.Event] = {}
        # The ``Input`` commands the browser has not answered yet, as
        # (agent, session id, command id), each with the target id of
        # its page; and per page the hold that waits for those answers.
        self._unanswered: dict[tuple[ServerConnection, str, int], str] = {}
        self._settling: dict[str, concurrent.futures.Future[None]] = {}
        self._path = f"/devtools/browser/{uuid.uuid4()}"
        # Bound and listening here, so the relay's thread has only to watch
        # the socket: that fails only where the kernel is out of memory
        # or of epoll watches, and there the loop made below, which
        # watches a socket of its own, fails first, in this call.
        # A relay that cannot be made leaves nothing behind: the socket, the
        # loop and the coroutine are the thread's only once it has started.
        with contextlib.ExitStack() as unmade:
            listener = unmade.enter_context(socket.create_server(("127.0.0.1", 0)))
            self.url = f"ws://127.0.0.1:{listener.getsockname()[1]}{self._path}"
            self._loop = asyncio.new_event_loop()
            unmade.callback(self._loop.close)
            self._closing = asyncio.Event()
            serving = self._serve(listener)
            unmade.callback(serving.close)
            self._thread = threading.Thread(
                target=self._loop.run_until_complete,
                args=(serving,),
                name="kiss-cdp-relay",
                daemon=True,
            )
            self._thread.start()
            unmade.pop_all()

    async def _serve(self, listener: socket.socket) -> None:
        """Serve the agents that connect to *listener* until :meth:`close`."""
        async with serve(
            self._relay,
            sock=listener,
            process_request=self._refuse_strangers,
            # DevTools messages have no size limit (a screenshot is one).
            max_size=None,
            compression=None,
            ping_interval=None,
            close_timeout=_CLOSE_TIMEOUT,
        ) as server:
            await self._closing.wait()
            # A hold that waits for answers would outlast the loop, and a
            # connection that waits for a hold to end could not close.
            self._answered(set(self._unanswered))
            for target_id in list(self._held):
                self._release(target_id)
            # Nor could that of an agent that reads no more: its close
            # waits for the agent to take what it was sent before.
            for agent in server.connections:
                self._loop.call_later(_CLOSE_TIMEOUT, agent.transport.abort)

    async def close(self) -> None:
        """Drop the agents' connections, stop listening and end the relay's thread."""
        self._closed = True
        self._loop.call_soon_threadsafe(self._closing.set)
        await asyncio.to_thread(self._thread.join)
        self._loop.close()

    async def hold(self, target_id: str) -> None:
        """Keep the agents' pointer events for one page back until :meth:`release`.

        For the caller to change that page's zoom in between: an event
        forwarded while the zoom changes would be multiplied by one zoom
        and meet the other.  Returns once the relay forwards no more of
        them and the browser has answered the ones it has, or has not
        for ``_ANSWER_TIMEOUT`` seconds.  One hold of a page at a time;
        every call is followed by a :meth:`release`, also one that did
        not return (the caller was cancelled).  A release that has not
        come ``_HOLD_TIMEOUT`` seconds after the call is waited for no
        longer: the events pass again.

        Args:
            target_id: The page's Chromium target id.
        """
        if self._closed:
            return
        held: concurrent.futures.Future[None] = concurrent.futures.Future()
        self._loop.call_soon_threadsafe(self._hold, target_id, held)
        await asyncio.wrap_future(held)

    def _hold(self, target_id: str, held: concurrent.futures.Future[None]) -> None:
        ended = self._held[target_id] = asyncio.Event()
        # Set by then at the latest; the hold stays the page's until its release.
        self._loop.call_later(_HOLD_TIMEOUT, ended.set)
        if target_id in self._unanswered.values():
            self._settling[target_id] = held
            self._loop.call_later(_ANSWER_TIMEOUT, _settle, held)
        else:
            _settle(held)

    def _answered(self, commands: set[tuple[ServerConnection, str, int]]) -> None:
        """Note that *commands* wait for no answer any more.

        The hold of a page that waited for the last of its answers goes on.
        """
        for command in commands:
            self._unanswered.pop(command, None)
        for target_id in self._settling.keys() - self._unanswered.values():
            _settle(self._settling.pop(target_id))

    def release(self, target_id: str) -> None:
        """End the :meth:`hold` of the page *target_id*: its pointer events flow again."""
        if not self._closed:
            self._loop.call_soon_threadsafe(self._release, target_id)

    def _release(self, target_id: str) -> None:
        self._settling.pop(target_id, None)
        self._held.pop(target_id).set()

    def _refuse_strangers(self, agent: ServerConnection, request: Request) -> Response | None:
        """Answer 404 to a connection that does not name this browser instance, 403 to a web page's.

        A browser names the origin of the page whose script connects, a
        DevTools client names none: the browser's own endpoint refuses
        the first in the same way.
        """
        if request.path != self._path:
            return agent.respond(http.HTTPStatus.NOT_FOUND, "")
        if "Origin" in request.headers:
            return agent.respond(http.HTTPStatus.FORBIDDEN, "")
        return None

    async def _relay(self, agent: ServerConnection) -> None:
        """Carry one agent's connection to the browser and back until either side closes."""
        try:
            browser = await connect(
                self._browser_url(),
                max_size=None,
                compression=None,
                ping_interval=None,
                open_timeout=_CONNECT_TIMEOUT,
                close_timeout=_CLOSE_TIMEOUT,
            )
        except (OSError, InvalidHandshake) as exc:
            # The browser exited, or hangs (a timeout is an OSError): the
            # agent's connection closes, as the browser's own endpoint
            # would refuse it.
            logger.debug("cdp relay: the browser does not answer: %s", exc)
            return
        # Of this agent: the page (its target id) each session is attached to.
        sessions: dict[str, str] = {}
        captures: set[asyncio.Task[None]] = set()
        # The last ends when the agent's connection closes (the agent
        # left, or the relay closes): a pump that waits for the browser
        # to take a message does not hear that.
        tasks = [
            asyncio.ensure_future(self._to_browser(agent, browser, sessions, captures)),
            asyncio.ensure_future(self._to_agent(browser, agent, sessions)),
            asyncio.ensure_future(agent.wait_closed()),
        ]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (*tasks, *captures):
                task.cancel()
            self._answered({command for command in self._unanswered if command[0] is agent})
            try:
                async with asyncio.timeout(_CLOSE_TIMEOUT):
                    await browser.close()
            except TimeoutError:
                # A browser that reads no more: the close waits for it
                # to take what was sent before.
                browser.transport.abort()

    async def _to_agent(
        self, browser: ClientConnection, agent: ServerConnection, sessions: dict[str, str]
    ) -> None:
        """Forward the browser's messages, noting its answers to ``Input`` commands.

        And the page each session is attached to, until it is detached.
        """
        try:
            while True:
                message = await browser.recv()
                if self._unanswered and len(message) < _ANSWER_LENGTH:
                    # An event has no id, and answers nothing.
                    answer = json.loads(message)
                    self._answered({(agent, answer.get("sessionId", ""), answer.get("id"))})
                if isinstance(message, str) and (_ATTACHED in message or _DETACHED in message):
                    event = json.loads(message)
                    if event.get("method") == "Target.attachedToTarget":
                        info = event["params"]["targetInfo"]
                        if info["type"] == "page":
                            sessions[event["params"]["sessionId"]] = info["targetId"]
                    elif event.get("method") == "Target.detachedFromTarget":
                        sessions.pop(event["params"]["sessionId"], None)
                await agent.send(message)
        except ConnectionClosed:
            pass

    async def _to_browser(
        self,
        agent: ServerConnection,
        browser: ClientConnection,
        sessions: dict[str, str],
        captures: set[asyncio.Task[None]],
    ) -> None:
        """Forward the agent's commands, the pointer events of a tab's page in its pixels.

        A screenshot of such a page is answered from a task of its own
        (kept in *captures* until it ends): a page that does not answer
        must not hold up the commands that follow, the ones that would
        recover it among them.
        """
        try:
            while True:
                message = await agent.recv()
                if isinstance(message, str) and (_INPUT in message or _CAPTURE in message):
                    command = json.loads(message)
                    session = command.get("sessionId", "")
                    target = sessions.get(session, "")
                    method = command.get("method", "")
                    if "id" not in command:
                        pass  # The browser's to refuse, as it is.
                    elif method == "Page.captureScreenshot" and self._zoom(target) is not None:
                        capture = asyncio.ensure_future(self._capture(agent, command, target))
                        captures.add(capture)
                        capture.add_done_callback(captures.discard)
                        continue
                    elif method.startswith("Input."):
                        # Nothing yields between the end of the page's
                        # hold and the event's way out: this pump alone
                        # sends to the browser.
                        while (held := self._held.get(target)) is not None and not held.is_set():
                            await held.wait()
                        zoom = self._zoom(target)
                        if zoom is not None and zoom != 1:
                            params = command.setdefault("params", {})
                            _scale_points(params, zoom, method == _WHOLE_PIXELS)
                            message = json.dumps(command)
                        self._unanswered[agent, session, command["id"]] = target
                await browser.send(message)
        except ConnectionClosed:
            pass

    async def _capture(self, agent: ServerConnection, command: dict[str, Any], target: str) -> None:
        """Answer the agent's screenshot *command* with the one the service takes of *target*."""
        reply: dict[str, Any] = {"id": command["id"], "sessionId": command["sessionId"]}
        try:
            reply["result"] = await asyncio.wrap_future(
                asyncio.run_coroutine_threadsafe(
                    self._screenshot(target, command.get("params", {})), self._pages_loop
                )
            )
        except Exception as exc:  # noqa: BLE001 — the agent is told, as the browser would tell it
            reply["error"] = {"code": -32000, "message": str(exc)}
        with contextlib.suppress(ConnectionClosed):
            await agent.send(json.dumps(reply))
