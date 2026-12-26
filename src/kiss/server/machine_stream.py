# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A stream to a machine's daemon: the socket, its sends and the thread relaying its frames.

The base of :class:`kiss.server.remote_tabs.RemoteTab` (a bound tab's
stream) and :class:`kiss.server.remote_views.RemoteViewStream` (a
machine's terminals and browser pages).  A subclass keeps its own
bookkeeping and decodes the relayed frames (:meth:`_relay_frame`); its
owner is told when the stream ends (``owner.dropped(stream, lost)``).

A frame by which the machine's daemon asks for this machine's browser
(a sign-in page of a task that runs there) is not relayed: the stream's
:class:`~kiss.server.user_browser.StreamHost` serves it.
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any

from websockets.exceptions import ConnectionClosed
from websockets.sync.client import ClientConnection

from kiss.agents.sorcar import local_endpoint
from kiss.agents.sorcar.machines import REQUEST_TIMEOUT, Machine, MachineError, link_for
from kiss.server.user_browser import StreamHost

logger = logging.getLogger(__name__)

DROPPED_FIELDS = ("connId", "machine")
"""Fields of a forwarded command that only mean something on this daemon."""


class MachineStream:
    """One socket to the daemon of a remote machine and the thread relaying its frames.

    Attributes:
        machine: The machine the stream talks to, as its link dialled
            it: an entry that an older version wrote has its key (and
            the URL it is dialled at from then on) once that dial has
            enrolled it, as the registry has.
        lock: Guards the subclass's bookkeeping and ``retired``.  An
            ``RLock``: the relay thread takes it per frame, so a
            holder pauses relaying and can still route its own
            commands meanwhile (a test's way of fixing the order of a
            frame and a command).
        retired: Set (under ``lock``) once the owner took the stream
            out of service; frames still in flight are dropped.
        registered: Set by the owner once it has decided whether the
            stream is the one in service (``retired`` says so by then),
            and by :meth:`close`.  No frame is relayed before: of two
            streams dialled at once for one place the machine sends
            both the same frames, and the one that loses it relays none.
    """

    def __init__(self, machine: Machine, owner: Any, name: str, views: bool = False) -> None:
        """Connect to *machine* and start relaying its frames on the thread *name*.

        A subclass calls this last: the relay thread reads the
        subclass's attributes as soon as it starts.  *views* says that
        the stream shows no chat tab: the machine then sends it none of
        a chat tab's frames
        (:meth:`~kiss.agents.sorcar.machines.MachineLink.open_connection`).

        Raises:
            MachineError: When the machine is unreachable or refuses
                this machine's link, or the relay thread cannot start
                (the socket is closed then).
        """
        self.machine = machine
        self.lock = threading.RLock()
        self.retired = False
        self.registered = threading.Event()
        self._owner = owner
        self._closed = False
        self._host = StreamHost(self.send)
        link = link_for(machine)
        self._ws: ClientConnection = link.open_connection(bundle=True, views=views, slices=True)
        self.machine = link.machine
        self._thread = threading.Thread(target=self._relay, name=name, daemon=True)
        try:
            self._thread.start()
        except RuntimeError as exc:
            # Thread exhaustion: nothing would ever read or close the
            # socket, and the machine would keep its state for it.
            self._close_socket()
            raise MachineError(f"{machine.name}: the stream could not start: {exc}") from exc

    def _frame(self, cmd: dict[str, Any]) -> dict[str, Any]:
        """*cmd* as :meth:`send` forwards it: without this daemon's own :data:`DROPPED_FIELDS`."""
        return {k: v for k, v in cmd.items() if k not in DROPPED_FIELDS}

    def send(self, cmd: dict[str, Any]) -> None:
        """Forward *cmd* to the machine's daemon, without this daemon's own fields.

        Bounded by :data:`~kiss.agents.sorcar.machines.REQUEST_TIMEOUT`:
        a plain ``ws.send`` has no deadline and holds the connection's
        write lock, so one stuck on a daemon that stopped reading would
        block the client's command loop for good and wedge the
        stream's :meth:`close` (``closeTab``, daemon shutdown) behind
        it.  A write that misses the deadline closes the socket
        underneath, which ends the stream as a lost connection.

        Raises:
            MachineError: When the socket is gone, the daemon did not
                accept the command in time or the write could not start
                (the socket is closed then: a failed send ends the stream).
        """
        try:
            local_endpoint.send(self._ws, json.dumps(self._frame(cmd)), timeout=REQUEST_TIMEOUT)
        except (ConnectionClosed, OSError) as exc:
            raise MachineError(f"{self.machine.name}: the connection is lost: {exc}") from exc
        except RuntimeError as exc:  # thread exhaustion: the write's helper thread did not start
            self._close_socket()
            raise MachineError(f"{self.machine.name}: the command was not sent: {exc}") from exc

    def close(self) -> None:
        """Close the socket; the relay thread then ends without an error."""
        self._closed = True
        self.registered.set()
        self._close_socket()

    def _close_socket(self) -> None:
        try:
            self._ws.close()
        except Exception:
            logger.debug("closing %s failed", self._thread.name, exc_info=True)

    def _relay(self) -> None:
        """Hand every decoded frame to :meth:`_relay_frame`; tell the owner when the stream ends.

        Except a frame the stream's host takes: the machine's daemon
        asking for this machine's browser, which no page is to see.
        The first frame waits for the owner's decision on the stream
        (``registered``).

        The socket goes with the relay, whatever ended it: a stream
        reported lost because a frame's delivery raised must not keep
        its socket (and the machine's resources for it) open.
        """
        # A big frame of the machine's comes as parts
        # (``local_endpoint.frame_parts``) and a replayed transcript as
        # slices (``local_endpoint.Transcript``), joined here, the
        # events of the slices as text only
        # (``local_endpoint.EventTexts``: no relay reads them); this
        # daemon's send to its own clients cuts the frame again.  The
        # frames of a burst come as one bundle
        # (``local_endpoint.bundle_frame``), each relayed as the frame
        # it is.
        joiner = local_endpoint.FrameJoiner()
        try:
            for raw in self._ws:
                for one in local_endpoint.bundle_frames(raw):
                    text = one if isinstance(one, str) else one.decode("utf-8", errors="replace")
                    try:
                        whole = joiner.feed(json.loads(text), text)
                    except ValueError:
                        continue
                    if (
                        whole is not None
                        and isinstance(whole[0], dict)
                        and not self._host.handle(whole[0])
                    ):
                        self.registered.wait()
                        self._relay_frame(whole[0], whole[1])
        except (ConnectionClosed, OSError) as exc:
            if not self._closed:
                logger.warning(
                    "%s: the connection to %s is lost: %r",
                    self._thread.name, self.machine.name, exc,
                )
        finally:
            lost = not self._closed
            self._close_socket()
            try:
                self._host.close()
            finally:
                self._owner.dropped(self, lost=lost)

    def _relay_frame(self, msg: dict[str, Any], text: str) -> None:
        """Deliver one decoded frame (*text* is its wire form) to this daemon's clients."""
        raise NotImplementedError
