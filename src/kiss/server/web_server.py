# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Standalone web server for remote KISS Sorcar access.

Provides HTTP(S) + WS(S) access to the Sorcar chat interface from any
browser, including mobile devices.  Uses the ``websockets`` library to
serve both the HTML page and static media assets and the WebSocket
(for bidirectional command/event communication) on a single port.
Peers on this machine's loopback are served plain HTTP; everything else
(LAN, tunnel, machine links) speaks TLS, decided per connection by
sniffing the first byte (see ``_HeadAwareServerConnection``).  When no
explicit certificate is provided a machine-local CA and a server
certificate signed by it are auto-generated in ``$KISS_HOME/tls/``
(:mod:`kiss.core.tls_certs`).  Trusting the CA once (``kiss-web
--trust-ca`` on this machine, the ``/ca.crt`` download on a phone)
removes the browser warning on the LAN URL.

Authentication uses the ``remote_password`` setting from
``$KISS_HOME/config.json`` (set in Settings > Remote password on the
machine itself or by ``install.sh``; every frame of a
password-authenticated client is checked against it).  A
browser on this machine itself (a loopback peer with no forwarded
client IP) is admitted without it.  While no password is set, the server is
localhost-only: non-loopback peers are refused with 403 (HTTP and the
WebSocket upgrade alike) and no tunnel is started, so neither the LAN
nor the internet can reach the app.  An optional ``cloudflared`` tunnel can
expose the server through Cloudflare so devices outside the LAN can
connect without manual port-forwarding.

By default (no token), a **quick-tunnel** is used, which assigns a
random ``*.trycloudflare.com`` URL that changes on every restart.  To
get a **fixed** (non-dynamic) URL, create a named tunnel in the
`Cloudflare Zero Trust dashboard <https://one.dash.cloudflare.com/>`_,
copy its token, and set it via the ``CLOUDFLARE_TUNNEL_TOKEN``
environment variable or the ``tunnel_token`` key in
``$KISS_HOME/config.json``.

Usage::

    # Quick tunnel (random URL, changes on restart):
    server = RemoteAccessServer(port=8787, use_tunnel=True)
    server.start()

    # Named tunnel (fixed URL):
    server = RemoteAccessServer(port=8787, use_tunnel=True,
                                tunnel_token="eyJ...")
    server.start()
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import collections
import contextlib
import contextvars
import errno
import functools
import gc
import hashlib
import html
import ipaddress
import json
import logging
import mimetypes
import os
import platform
import re
import secrets
import shutil
import signal
import socket
import ssl
import stat as stat_module
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
import weakref
from asyncio import sslproto
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterable, Iterator
from concurrent.futures import Future as ConcurrentFuture
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from http import HTTPStatus
from pathlib import Path
from typing import Any, BinaryIO, Literal, Protocol, cast, overload
from urllib.parse import parse_qs, quote, unquote, urlsplit

import websockets
from websockets.asyncio.server import Server as WebSocketServer
from websockets.asyncio.server import ServerConnection, broadcast, serve
from websockets.datastructures import Headers
from websockets.extensions.permessage_deflate import ServerPerMessageDeflateFactory
from websockets.http11 import Request, Response
from websockets.protocol import State

from kiss import apps
from kiss.agents.sorcar import (
    chrome_bridge,
    cron_agent,
    history_archive,
    local_endpoint,
    machine_channel,
    machine_inbox,
    machines,
    tab_mirror,
)
from kiss.agents.sorcar.git_worktree import (
    GitWorktreeOps,
    inside_kiss_worktree,
    strip_worktree_suffix,
)
from kiss.agents.sorcar.persistence import (
    _load_all_chat_events_by_chat_id,
    _load_chat_events_by_task_id,
    _load_subagent_rows_by_parent_task_id,
    _queue_chat_event,
    _shutdown_persist_in_flight_results,
    task_end_ms,
)
from kiss.agents.sorcar.run_config import set_user_budget, valid_budget
from kiss.agents.sorcar.sea_settings import file_stamp
from kiss.agents.sorcar.useful_tools import _worktree_index, remap_vanished_worktree
from kiss.core import guest, singularity, tls_certs, tool_interrupt, user_config, user_context
from kiss.core.brand import BRAND, HOME_DIR, PRODUCT_NAME, chrome_extension_dir_name
from kiss.core.browser_handoff import (
    in_docker,
    open_in_default_browser,
    open_with_default_app,
    set_browser_tab_opener,
)
from kiss.core.config import dev_install, machine_home, read_remote_urls, remote_url_file
from kiss.core.config import get_jobs_root as get_jobs_root
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.locked import locked_call
from kiss.core.processes import (
    child_environ,
    find_bash,
    pin_process,
    suppress_error_dialogs,
    unpin_process,
)
from kiss.core.processes import pid_alive as _is_pid_alive
from kiss.core.processes import process_identity as _process_identity
from kiss.core.remote_password import password_accepted
from kiss.core.user_config import (
    apply_config_to_env,
    load_api_keys,
    load_config,
    startup_work_dir,
    voice_chat_id,
)
from kiss.core.utils import (
    atomic_write_text,
    default_route_ip,
    read_bytes_waiting_for_writer,
)
from kiss.server import (
    access,
    agent_state,
    deferred_restart,
    drive_home,
    file_links,
    html_views,
    machine_brand,
    machine_enrolment,
    standalone_app,
    tunnel_backends,
    user_store,
    users,
)
from kiss.server import sorcar as sorcar_api
from kiss.server.commands import (
    broadcast_to_conn,
    broadcast_tricks_data,
    request_generation,
    sea_commands_event,
    str_field,
)
from kiss.server.dictation import DictationStreams, by_deadline, transcribe_command
from kiss.server.heap_keeper import HeapKeeper
from kiss.server.helpers import (
    MEDIA_DIR,
    media_dirs,
    media_file,
    media_looks,
    media_sources,
    media_text,
    read_media,
)
from kiss.server.http_speed import STORED_ANSWERS, replayable, speed_up_response, warm
from kiss.server.install_problems import NOTICE_ID as INSTALL_PROBLEMS_NOTICE_ID
from kiss.server.install_problems import install_problems_notice
from kiss.server.json_printer import (
    JsonPrinter,
    named_senders,
    named_tab,
    shown_to,
    stamp_event_ts,
    task_metrics_from_session,
    with_synthesized_events,
)
from kiss.server.server import AgentServer
from kiss.server.services import Services
from kiss.server.signin import send_signin
from kiss.server.speech import (
    MODEL_NAME,
    SpeakerIdentifier,
    default_models_dir,
    download_once,
    save_voice_recording,
    update_voice_recording_info,
)
from kiss.server.stall_watchdog import start_loop_watchdog, start_stall_watchdog
from kiss.server.task_update import (
    TaskUpdate,
    is_side_channel,
    starting_update,
)
from kiss.server.tips import tips_data
from kiss.server.tricks import read_tricks_data
from kiss.server.user_browser import UserBrowser
from kiss.server.vscode_retired import vscode_retired_notice
from kiss.viz_trajectory.server import list_jobs as list_jobs

__all__ = ["RemoteAccessServer", "WebPrinter"]

simpleapp = singularity.module("simpleapp.hosted")
"""The Baby TV app (private), served under ``/simpleapp``; None in a release."""

sdlc = singularity.module("sdlc.hosted")
"""The SDLC app (private), served under ``/sdlc``; None in a release."""

connect_hosted = singularity.module("connect.hosted_client")
"""What keeps the connectors in step with KISS Connect (private); None in a release."""

private_webapp = singularity.module("webapp")
"""The private parts of the web app (:mod:`kiss.core.singularity`); None in a release."""


class TunnelBackend(Protocol):
    """A tunnel that something other than this module's ``cloudflared`` code keeps up.

    A :class:`RemoteAccessServer` that is given one starts, watches and
    stops it in place of ``cloudflared``.

    Attributes:
        provider: Who runs the tunnel; it labels the logs.
        notify: Set by the server.  Called with a notice for the user's
            message board when the tunnel waits for its user to log in;
            the board is not private, so the notice names no credential.
    """

    provider: str
    notify: Callable[[str], None] | None

    def start(self, local_port: int, superseded: Callable[[], bool]) -> str | None:
        """Forward a public ``https://`` URL to ``127.0.0.1:<local_port>``.

        Args:
            local_port: The web app's port.
            superseded: Asked before the tunnel is brought up, once a
                :meth:`stop` from then on is seen without it: whether the
                server asked for the tunnel to be stopped before that.

        Returns:
            The URL, or None when the tunnel did not come up.
        """
        ...

    def is_alive(self) -> bool:
        """Return whether the tunnel is running."""
        ...

    def stop(self) -> None:
        """Stop the tunnel."""
        ...


logger = logging.getLogger(__name__)

# At DEBUG the websockets library logs every request header and every frame,
# so the ticket of a visitor's sign-in and the remote password of the ``auth``
# frame.  Its loggers stay at INFO whatever level this process logs at.
logging.getLogger("websockets").setLevel(logging.INFO)

# An outbound payload: serialised JSON, or a replay slot reserved by
# ``JsonPrinter.replay_snapshot`` whose JSON is supplied later.
Payload = str | ConcurrentFuture[str]


class _Bundle:
    """The frames one send carries to a client that takes bundles.

    A frame queued for such a client while an earlier send to it has
    not begun to write joins that send instead of costing a send of
    its own (:meth:`WebPrinter._queue_send`): a burst of events is one
    wake-up of the event loop, one task and one WebSocket frame.  The
    bundle has the place of its first frame in the client's send order.
    """

    __slots__ = ("frames", "chars", "joined")

    def __init__(self, frame: str) -> None:
        """Start with *frame*, the one the send was queued for."""
        self.frames = [frame]
        self.chars = len(frame)
        """Characters of the frames and of the line breaks between them."""
        self.joined = 0
        """What the frames that joined were charged to the client's backlog."""


# A send queued for the event loop (``WebPrinter._queue_send``): its
# future, the context of the thread that queued it, and what
# ``WebPrinter._locked_send`` is called with: the endpoint, the payload,
# whether it goes ahead and the user it is meant for.
_QueuedSend = tuple[
    ConcurrentFuture[None], contextvars.Context, ServerConnection, Payload | _Bundle, bool, str,
]


VOICE_MODEL_URL = (
    "https://ccoreilly.github.io/vosk-browser/models/"
    "vosk-model-small-en-us-0.15.tar.gz"
)


def _voice_model_cache_path() -> Path:
    """Return the wake-word archive path under the active KISS home.

    Resolved on every call so a ``KISS_HOME`` set after this module
    was imported is honoured — freezing it at import time made the
    browser wake-word pipeline re-download the 40MB archive into an
    empty test home instead of reusing ``$KISS_HOME/models``.
    """
    return default_models_dir() / f"{MODEL_NAME}.tar.gz"


def _open_regular_file(path: Path, work_dir: str = "") -> BinaryIO:
    """Open the regular file *path* for reading; never wait on the open.

    ``openFile`` and ``saveFile`` resolve the path first
    (``RemoteAccessServer._resolve_tab_file``), and the name can be
    given to something else before the open: a plain ``open`` of a
    FIFO waits for a writer, holding the executor worker and, for a
    save, :data:`kiss.server.fs_actions.MUTATION_LOCK`.  ``O_NONBLOCK`` makes the open
    return at once and the descriptor's own ``fstat`` then refuses
    whatever is not a regular file; for a regular file the flag
    changes nothing.  ``O_NOCTTY``: a terminal the name was given to
    must not become the daemon's own.

    For a guest of the machine the file is opened the way
    :func:`kiss.core.guest.open_file` opens one: a symbolic link that a
    program of the guest puts in its place once the path was resolved
    opens nothing of anybody else's.  A file the doors may not show
    whoever is current (:func:`kiss.core.guest.browsable`) is not
    opened: a ``/file/`` link opens its file here again at every
    request, so it stops opening once the folder is no longer shared.
    The owner's file is one a guest's program can reach too when its
    folder is lent, so the question is asked about what was opened and
    not about its name alone (:func:`kiss.core.guest.open_shown`): a
    link put in the place of a folder of the path after the question
    opens no file of another user.

    Args:
        path: The resolved file.
        work_dir: The work folder of a guest's command, as for
            :func:`kiss.core.guest.policy`; the owner needs none.

    Raises:
        OSError: *path* cannot be opened, is not a regular file or
            (``FileNotFoundError``) is not shown to whoever is current.
        kiss.core.guest.Refused: A guest may not read it.
    """
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_NOCTTY", 0)
        | getattr(os, "O_BINARY", 0)
    )
    hidden = FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path))
    if guest.active():
        if not guest.browsable(str(path), work_dir):
            raise hidden
        fd = guest.open_file(path, flags, work_dir)
    else:
        try:
            fd = guest.open_shown(path, flags)
        except guest.Refused:
            raise hidden from None
    try:
        regular = stat_module.S_ISREG(os.fstat(fd).st_mode)
    except OSError:
        os.close(fd)
        raise
    if not regular:
        os.close(fd)
        raise OSError(errno.EINVAL, "Not a regular file", str(path))
    return open(fd, "rb")


def _expand_user(raw_path: str) -> str:
    """``os.path.expanduser`` for whoever is current.

    A guest's ``~`` is the guest's own home, the ``HOME`` of the
    programs run for them, never the home of the owner's account.
    """
    ctx = user_context.current()
    if ctx is not None and (raw_path == "~" or raw_path.startswith("~/")):
        return str(ctx.home) + raw_path[1:]
    return os.path.expanduser(raw_path)


def _file_version(data: bytes) -> str:
    """Return the version stamp of a file's content: the SHA-256 of its bytes.

    Sent with ``fileContent`` and echoed by ``saveFile`` so
    ``RemoteAccessServer._handle_save_file`` can tell whether the file
    changed on disk while it was open in the remote editor.  A digest
    of the bytes rather than an ``st_mtime_ns:st_size`` stamp: file
    times are jiffy-grained on Linux (a few milliseconds), so a save
    that kept the size and landed in the same tick as the opened state
    left that stamp unchanged, and of two clients saving with the same
    opening stamp both passed the check (audit 2026-11-01).  The digest
    names the bytes the editor showed, whatever the clock did.
    """
    return hashlib.sha256(data).hexdigest()


def _ensure_voice_model() -> Path | None:
    """Return the cached wake-word model archive, downloading on first use.

    :func:`kiss.server.speech.download_once` serialises the download
    across threads AND sibling processes sharing ``$KISS_HOME`` (a
    second kiss-web daemon, a test running next to a live daemon) with
    a lock file next to the archive, downloads with bounded timeouts
    (a black-holed connection used to park every retrying
    ``/voice-model.tar.gz`` request on an executor thread) and
    publishes the archive atomically, so a partial download is never
    served.

    Returns:
        Path to the cached ``.tar.gz`` archive, or ``None`` when the
        download failed (e.g. no network).
    """
    try:
        return download_once(VOICE_MODEL_URL, _voice_model_cache_path())
    except Exception:
        logger.exception("voice model download failed: %s", VOICE_MODEL_URL)
        return None
# Per media asset: (stat fingerprints, sha256 prefix) of the bytes last
# hashed by _media_url.  The fingerprints (see _media_fingerprint) of
# the files the asset is made of (kiss.server.helpers.media_sources) are
# checked on every call so the hash is recomputed after one of them
# changes on disk; a file of private parts that is gone has None.
_MEDIA_VERSION_CACHE: dict[str, tuple[list[tuple[int, int, int, int] | None], str]] = {}

# Identity of this daemon process, served by GET /api/daemon.  A page
# that reconnects after a drop compares it with the one it saw at its
# first auth_ok and reloads itself when it changed: install.sh
# replaced the package and restarted the daemon, so the page's
# JavaScript is older than the daemon it is talking to.  A network
# blip keeps the token and so keeps the page.
DAEMON_INSTANCE = secrets.token_hex(8)
DAEMON_API = "/api/daemon"
WEBCLIP_PATH = "/webclip.mobileconfig"
"""The signed iOS Web Clip profile for the daemon's public URL (:mod:`kiss.scripts.webclip`)."""
WEBCLIP_MIME = "application/x-apple-aspen-config"
"""The MIME type iOS keys on to offer a configuration profile for installation."""

TRAJECTORY_TEMPLATE = (
    Path(__file__).resolve().parents[1]
    / "viz_trajectory"
    / "templates"
    / "index.html"
)

TUNNEL_CHECK_INTERVAL: float = 15
MACHINE_INBOX_POLL = 2.0
"""Seconds between the daemon's looks at its inbox for machines (``_watch_machine_inbox``)."""
_UNREGISTERED_MACHINE = "This machine is no longer registered here."
"""The ``text`` of the error that ends the link of a machine that was removed."""
REMOTE_PASSWORD_POLL = 1.0
"""Seconds between a password session's looks at the stored remote password."""
MACHINES_REGISTRY_POLL_SECONDS = 0.5
"""Seconds between the daemon's looks at ``machines.json`` (see ``_machines_registry_watch``).

One ``stat``.  The watch sends a machine added or removed to every
page's list of machines after this and at most
:data:`MACHINES_LISTING_GRACE_SECONDS`; it does not look while it waits
out that grace, so a change made then is sent a poll and a grace
after that wait.  These are the watch's own waits, not a bound on when
a page shows the change.  The time the daemon takes to list the
registry and write to each page comes on top (see
``_machines_registry_watch``).
"""
MACHINES_LISTING_GRACE_SECONDS = 1.0
"""Seconds the push of a changed registry waits for its pings before it lists without them.

The pings of machines that answer end well within it, and the pages are
then sent one list.  A machine that does not answer keeps its ping for
the link's whole budget: the pages are sent the registry as it is at
once (``ServerApi.broadcast_machine_listing``) and the pinged list when
it is there.
"""

_IP_CHANGE_DEBOUNCE_TICKS = 4

_BIND_RETRY_ATTEMPTS = 5
_BIND_RETRY_BACKOFF: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0)
_BIND_RETRYABLE_ERRNOS: frozenset[int] = frozenset({
    errno.EADDRINUSE, errno.EADDRNOTAVAIL,
})

_VERSION_CHECK_INTERVAL: float = 3600
# How long after its start the daemon first looks for chats to move into
# the archive of the history, and how often it looks again
# (``RemoteAccessServer._history_archive_loop``).  A look archives nothing
# while the last pass that did is less than a day old
# (``history_archive.RUN_EVERY_S``).
_HISTORY_ARCHIVE_FIRST_S = 120.0
_HISTORY_ARCHIVE_CHECK_S = 3600.0
# How often the daemon looks for running tasks whose time-left estimate
# is due again (``RemoteAccessServer._sweep_task_estimates``).
_TASK_ETA_SWEEP_S = 30.0
# How much of the name a ``getTaskUpdate`` gives its page (``viewer``) is
# kept with the page's word about its screen.  A daemon names its pages
# by their connection ids, 32 characters: no sender has more kept.
_VIEWER_NAME_CHARS = 64
# How often an armed "Update when idle" re-checks the agent registry for
# in-flight tasks before launching the installer.
_IDLE_UPDATE_POLL_S: float = 5.0
# The longest an installer's probe may have an idle daemon admit no task, for
# the stop or restart that follows it (``_active_tabs_holding_runs``).
_MAX_RESTART_HOLD_S: float = 30.0

_PYPI_LATEST_URL = "https://pypi.org/pypi/kiss-agent-framework/json"

_PYPI_FETCH_TIMEOUT = 5.0

_WS_PING_TIMEOUT = 10.0

# Threads of the event loop's default executor.  Every backend command
# (``_run_cmd``), file read, ``pgrep``, Playwright call and blocking
# socket probe of this module runs on it, so the library default of
# ``min(32, cpus + 4)`` (8 on a 4-core box) let a handful of slow
# commands hold up every connection's next frame.
_EXECUTOR_WORKERS = 64

_WS_HEARTBEAT_FRAME = json.dumps({"type": "heartbeat"})
"""Proof-of-life frame the watchdog sends every WSS client after each
successful keep-alive ping (see :meth:`RemoteAccessServer._ping_one_ws`)."""
# Catchable termination signals routed through
# ``RemoteAccessServer._handle_shutdown_signal``.  SIGHUP (terminal
# closed) does not exist on Windows, where only SIGTERM is available.
_SHUTDOWN_SIGNALS: tuple[int, ...] = tuple(
    sig
    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None))
    if sig is not None
)
if sys.platform != "win32":
    import fcntl
    import termios


_SO_NWRITE = 0x1024
"""macOS ``SOL_SOCKET`` option: bytes queued in a socket's send buffer (not in :mod:`socket`)."""


def _unsent_bytes(transport: asyncio.WriteTransport) -> int:
    """Return how many bytes written to *transport* its peer has not taken yet.

    The event loop's own write buffer (under TLS the SSL layer's and
    that of the TCP transport below it) plus, on Linux and macOS, the
    kernel's TCP send queue (what is still unsent or unacknowledged:
    ``TIOCOUTQ`` on Linux, ``SO_NWRITE`` on macOS, where that ioctl is
    for terminals only and fails with ``ENXIO`` on a socket); the
    loop's buffer alone shrinks only once the kernel reports the
    socket writable, which on Linux takes a third of the send buffer
    to drain, while the queue shrinks with every acknowledgement the
    peer sends as it reads.  The kernel's count is left out where it
    cannot be read.

    Args:
        transport: The peer's connection transport.
    """
    unsent = transport.get_write_buffer_size()
    # An SSL transport counts its own layer only; what it has encrypted
    # waits in the TCP transport below it, which asyncio keeps private.
    raw = getattr(getattr(transport, "_ssl_protocol", None), "_transport", None)
    if raw is not None:
        unsent += raw.get_write_buffer_size()
    sock = transport.get_extra_info("socket")
    if sock is None or sys.platform == "win32":
        return unsent
    try:
        if sys.platform == "darwin":
            return unsent + int(sock.getsockopt(socket.SOL_SOCKET, _SO_NWRITE))
        queued = fcntl.ioctl(sock.fileno(), termios.TIOCOUTQ, b"\0\0\0\0")
    except (OSError, ValueError, AttributeError):
        return unsent
    return unsent + int(struct.unpack("i", queued)[0])


class _DrainWatch:
    """Drop a peer that takes nothing of the frame being sent to it for a whole deadline.

    Armed by :meth:`WebPrinter._send_while_draining` around one send
    that has to wait and disarmed when the send returns.  While the
    send is pending the watch looks at the peer's unsent bytes
    (:func:`_unsent_bytes`) once a tick and, once they have not shrunk
    for *timeout* seconds, aborts the transport, which ends the
    pending send; ``expired`` then tells the sender a dropped peer
    from one that closed by itself.  It is a timer callback, not a
    task: a send that waits costs one ``call_later`` and its cancel,
    with no turn of the event loop for the watch; a frame the socket
    takes at once (nearly every one) is not watched at all.

    The deadline is counted in looks, a tick each, not read off the
    clock.  A look that runs late (a long step of the daemon's own
    event loop, a suspended machine) tells nothing of the peer in the
    meantime: the daemon read nothing either, and a pong the peer sent
    at once is still in the socket.  Charging the peer that time
    dropped a live client whose queued frames the daemon had just
    served in one long step, having resumed reading within it.

    Args:
        transport: The peer's connection transport.
        timeout: Seconds the unsent bytes may stay put before the
            peer is dropped; a quarter of it, at most a second, is
            the tick between two looks.
        loop: The event loop the send runs on.
        reply: The wait is for the peer's answer (a pong).  The daemon
            cannot see one while it has itself stopped reading the
            connection (a full receive queue,
            :data:`_RECEIVE_QUEUE_FRAMES`), so that time is not held
            against the peer.
    """

    def __init__(
        self,
        transport: asyncio.Transport,
        timeout: float,
        loop: asyncio.AbstractEventLoop,
        reply: bool = False,
    ) -> None:
        self.transport = transport
        self.timeout = timeout
        self.loop = loop
        self.reply = reply
        self.tick = min(1.0, timeout / 4)
        self.unsent = -1
        self.idle_looks = 0
        self.expired = False
        self.handle = loop.call_later(self.tick, self.look)

    def look(self) -> None:
        """Restart the deadline on a shrink since the last look; drop the peer once it is over."""
        # A keepalive ping written meanwhile grows the count; only a
        # shrink is the peer reading.
        now_unsent = _unsent_bytes(self.transport)
        unread = self.reply and not (self.transport.is_closing() or self.transport.is_reading())
        if now_unsent < self.unsent or unread:
            self.idle_looks = 0
        else:
            self.idle_looks += 1
            if self.idle_looks * self.tick >= self.timeout:
                self.expired = True
                self.transport.abort()
                return
        self.unsent = now_unsent
        self.handle = self.loop.call_later(self.tick, self.look)

    def cancel(self) -> None:
        """Disarm the watch: the send has returned."""
        self.handle.cancel()


async def _await_while_draining[T](
    transport: asyncio.Transport, awaitable: Awaitable[T], timeout: float, reply: bool = False,
) -> T:
    """Await *awaitable*; drop *transport*'s peer once it took nothing for a whole deadline.

    A :class:`_DrainWatch` looks at the peer's unsent bytes while the
    wait is pending and aborts the transport once they did not shrink
    for *timeout* seconds, which ends the wait with the connection's
    closing error; a peer that keeps reading, however slowly, is never
    given up on.  Shared by the frame sends that have to wait
    (:meth:`WebPrinter._send_while_draining`) and the watchdog's ping
    write and pong wait (:meth:`RemoteAccessServer._ping_one_ws`),
    which sit in the same TCP stream behind the frames queued ahead
    of them.

    Args:
        transport: The peer's connection transport.
        awaitable: The send, ping or pong wait bound to that transport.
        timeout: Seconds the unsent bytes may stay put before the
            peer is dropped.
        reply: The wait is for the peer's answer; see :class:`_DrainWatch`.

    Raises:
        TimeoutError: When the wait returned although the peer's
            unsent bytes did not shrink for *timeout* seconds.
    """
    watch = _DrainWatch(transport, timeout, asyncio.get_running_loop(), reply)
    try:
        result = await awaitable
    finally:
        watch.cancel()
    if watch.expired:
        raise TimeoutError(f"peer read nothing for {timeout:g}s")
    return result


_PART_ROOM_BYTES = local_endpoint.PART_CHARS
"""Unsent bytes a peer may have before the next part of a big frame is written to it.

``ServerConnection.send`` returns as soon as the transport took a part,
long before the peer did: the loop's write buffer, the kernel's send
queue (which macOS and Linux grow to megabytes for a peer that reads
slowly) and the peer's receive window hold many parts, so a sender
that wrote part after part ran that far ahead of the wire, and an
urgent reply let through between two parts
(:meth:`WebPrinter._locked_send`) still landed behind all of it: a
``history`` page took half a minute on a 1 Mbit/s link.  A later part
is therefore held until the peer's unsent bytes
(:func:`_unsent_bytes`) are down to about one part
(:func:`_send_when_room`), which keeps what an urgent reply waits
behind at about two parts whatever the link; a peer on a fast link has
taken the previous part before the first look and pays nothing.
"""

_PART_ROOM_TICK = 0.005
"""Seconds between two looks at a peer's unsent bytes (:func:`_send_when_room`)."""


async def _send_when_room(
    transport: asyncio.WriteTransport, endpoint: ServerConnection, text: str,
    closed_to: Callable[[ServerConnection, str], bool], user: str,
) -> bool:
    """Send *text*, a later part of a big frame, once the peer took the earlier ones.

    Waits until the peer's unsent bytes are down to
    :data:`_PART_ROOM_BYTES`, then sends.  Awaited under a
    :class:`_DrainWatch` (:meth:`WebPrinter._send_while_draining`),
    which aborts the transport of a peer whose unsent bytes stop
    shrinking, so the wait ends for a peer that reads nothing too (the
    send then fails with the connection's closing error).

    Args:
        transport: The peer's connection transport.
        endpoint: The peer's connection.
        text: The part to send.
        closed_to: The sender's :meth:`WebPrinter._closed_to`, asked
            once there is room, right before *text* is written: the
            wait lasts as long as the peer takes, and the password of
            its session or the user it belongs to may change meanwhile.
        user: The user the frame is meant for; empty when it names none.

    Returns:
        True when *text* was sent; False for an endpoint closed to the
        frame by then, which is sent nothing.
    """
    while not transport.is_closing() and _unsent_bytes(transport) > _PART_ROOM_BYTES:
        await asyncio.sleep(_PART_ROOM_TICK)
    if closed_to(endpoint, user):
        return False
    await endpoint.send(text)
    return True


_AT_ONCE_CHARS = 6000
"""The longest frame :meth:`_HeadAwareServerConnection.write_at_once` writes.

Its bytes (four a character at most, the frame's header, what
``permessage-deflate`` and TLS add) stay well under the 32 KiB a
connection may have unsent before ``ServerConnection.send`` waits for
the peer (the library's ``write_limit``): written to a connection with
nothing unsent, a frame this long leaves ``send`` nothing to wait for.
"""

_SEND_TIMEOUT = 30.0
"""Seconds a client may leave its socket unread before it is dropped.

The watchdog's 15 s ping only detects a dead peer, not one that merely
stops reading, so such a peer would otherwise hold its send lock forever
while every later broadcast queues another pending send for it without
bound.  The deadline restarts whenever the peer's socket took some of
what is being sent (:meth:`WebPrinter._send_while_draining`): a peer
on a slow network gets a transcript of megabytes however long that
takes, while one that reads nothing is dropped after this long.
"""

_TUNNEL_UNHEALTHY_LIMIT_NAMED = 3

_TUNNEL_UNHEALTHY_LIMIT_QUICK = 40

_TUNNEL_STARTUP_GRACE = 120

_TUNNEL_BACKOFF_INITIAL = 60

_TUNNEL_BACKOFF_MAX = 1800

_TUNNEL_RATE_LIMIT_BACKOFF = 900

_TUNNEL_RATE_LIMIT_JITTER = 300

_TUNNEL_FORCE_RESTART_COOLDOWN_INITIAL = 60

_TUNNEL_FORCE_RESTART_COOLDOWN_MAX = 3600

_TUNNEL_FORCE_RESTART_RESET_AFTER_HEALTHY = 600

_SPAWN_FAILFAST_WINDOW = 1.0

_RATE_LIMIT_INDICATORS = (
    "error code: 1015",
    "error code 1015",
    "429 too many requests",
    'status_code="429',
    "status_code=429",
    "rate-limited",
    "rate limited",
)

_AUTH_FAIL_MAX = 5

_AUTH_FAIL_WINDOW = 60.0

_MAX_RESTORED_TABS = 32

_MAX_ATTACHMENTS = 32

_SERVER_RESET_DELAY = 0.4

_SERVER_RESET_COMPLETE_DELAY = 3.0

_SERVER_RESET_FLAG_NAME = "server-reset-pending.json"

_SHUTDOWN_EXIT_FAILSAFE = 30.0

_MAX_PROMPT_BYTES = 1_000_000

_MAX_LINE_BYTES = 64 * 1024 * 1024

_SEND_BACKLOG_MAX_CHARS = 2 * _MAX_LINE_BYTES
"""The most that may wait to be sent to one client before it is dropped.

:data:`_SEND_TIMEOUT` drops a peer that reads nothing.  One that keeps
reading, but slower than its tasks print, never runs that deadline out,
while every broadcast queues another payload and send task for it.
A peer with more than this many characters queued when another payload
comes (each send counts as :data:`_SEND_OVERHEAD_CHARS` more, for its
task) is dropped the same way, and resumes from the replay when it
reconnects.  A single payload is sent whatever its size.

The text of a replay is not counted, only its send: a peer gets one
per request it made, a slow link takes a large one in parts over
minutes, and the page asks again for a replay it lost with its
connection, so a reader dropped for its replays would be dropped again.
"""

_SEND_SLICE_S = 0.004
"""Seconds the event loop starts queued sends for before it looks at anything else.

See :meth:`WebPrinter._start_some_sends`.  A send that is under way is
finished; the slice is a bound on how many are started back to back.
It is also how long the parts of long frames are written for between
two turns of the loop (:meth:`WebPrinter._turn_for_parts`).
"""

_SEND_OVERHEAD_CHARS = 1024

_DEFLATE = ServerPerMessageDeflateFactory(
    client_max_window_bits=12, compress_settings={"level": 3},
)
"""How the daemon deflates the frames of a peer that offers ``permessage-deflate``.

A page a network carries (one on this machine is sent no compressed
frame, see :meth:`RemoteAccessServer._process_request`).  The daemon
looks back the 32 KiB deflate allows and searches little (level 3):
the events of a chat repeat themselves further back than the 4 KiB
the library looks by default, so a transcript takes 18% fewer bytes
and under 60% of the time its level 6 took.  That costs about 300 KiB
a connection while it is open instead of about 60.  The peer's own
frames are short; it is asked to look back 4 KiB, as before.
"""

_RECEIVE_QUEUE_FRAMES = 1024
"""The most frames of one connection that wait for its handler.

A connection's frames are handled one at a time
(:meth:`RemoteAccessServer._ws_handler`), so the frames a client sends
while a slow command runs wait in the library's receive queue.  Past
this many the connection is read no further and the rest waits in the
peer's socket, until a quarter of them are left.  Far above anything a
surface sends in one go.  While reading is paused the peer's pong waits
too; the watchdog does not hold that time against the peer
(:class:`_DrainWatch`; with the library's default of 16 frames it used
to abort live clients).
"""

# Byte budget for the JSON tasks of one ``share_tasks`` reply, kept
# well under the 64 MiB frame limit (``_MAX_LINE_BYTES``) so the reply
# envelope and the frame's UTF-8 / escaping overhead never push a
# browser's share export past it.  Older tasks beyond the budget are
# dropped and the reply is flagged ``truncated`` (see
# _handle_share_chat_tasks).
_SHARE_TASKS_MAX_REPLY_BYTES = 24 * 1024 * 1024

# Echoed identifiers ride in every ``share_tasks`` reply; a client
# cannot make the reply overflow its frame by inflating them.
_SHARE_TASKS_MAX_ID_CHARS = 256


def use_daemon_executor(loop: asyncio.AbstractEventLoop) -> None:
    """Give *loop*, one the daemon owns, the daemon's default executor.

    :data:`_EXECUTOR_WORKERS` threads, for the reason given there.  Only
    for the loop of the blocking :meth:`RemoteAccessServer.start` and
    one a launcher creates for its daemon alone: a loop an embedder
    starts a server on (:meth:`RemoteAccessServer.start_async`) keeps
    the executor its owner gave it, for the embedder's own work too.

    Args:
        loop: The event loop whose default executor is replaced.
    """
    loop.set_default_executor(
        ThreadPoolExecutor(max_workers=_EXECUTOR_WORKERS, thread_name_prefix="kiss-web"),
    )


def _merging_tab_ids(admission: object) -> list[str]:
    """Return the tabs whose merge/discard claim is still live (see ``_await_active_merges``).

    Only the claims of the server labelled *admission* and of runs no
    server admitted: the registry is the process's, and a merge of
    another server of it is that server's to wait for
    (:func:`_merge_claimed_by_locked`).
    """
    with agent_state.STATE_LOCK:
        return [
            state.tab_id
            for state in agent_state.agent_states.values()
            if state.merge_in_progress()
            and _merge_claimed_by_locked(state) in (None, admission)
        ]


def _share_subagent_entries(
    root_task_id: str,
    max_bytes: int,
    peek: Callable[[str], list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], int, bool]:
    """Return every sub-agent transcript below *root_task_id*.

    Feeds the ``subagents`` list of one task in a ``share_tasks``
    reply (see :meth:`RemoteAccessServer._handle_share_chat_tasks`):
    the chat page's share export renders each sub-agent's
    transcript into a hidden section of the shared page, which the
    page's tab strip (``media/share.js``) opens and closes exactly
    like the live chat page's sub-agent tabs.

    Walks the ``parent_task_id`` tree breadth-first starting at the
    direct children of *root_task_id*
    (:func:`~kiss.agents.sorcar.persistence._load_subagent_rows_by_parent_task_id`,
    rowid order — the order the parent enqueued its sub-agents), so a
    sub-agent's own fan-outs (grandchildren, ...) ride along too.  A
    ``seen`` set guards against cycles and duplicate rows.

    A STILL-RUNNING sub-agent's events reach the database through an
    asynchronous writer, so its persisted transcript can lag the live
    run; when *peek* (the printer's ``peek_recording_for_task``)
    returns a live recording for a sub-agent, that recording replaces
    the persisted events — the same safeguard the session replay's
    ``_open_persisted_subagent_tabs`` applies.

    Args:
        root_task_id: ``task_history`` row id of the chat task.
        max_bytes: Byte budget; each entry is charged the UTF-8
            length of its JSON encoding and the walk stops (the
            overflow flag set) at the first entry that does not fit —
            BEFORE loading the rest, so an oversized chat can never
            make the daemon materialize transcripts it is going to
            drop anyway.
        peek: Live-recording lookup by task id.

    Returns:
        ``(entries, bytes_used, overflowed)``.  *entries* is a flat
        list, parents before their children, each
        ``{"task", "task_id", "parent_task_id", "events"}`` with the
        events led by the ensured ``task_settings`` event; empty when
        the task fanned out no sub-agents.  *bytes_used* is the JSON
        byte total already charged against *max_bytes*.  *overflowed*
        is True when the budget cut the walk short.
    """
    out: list[dict[str, Any]] = []
    used = 0
    seen = {str(root_task_id)}
    frontier = [str(root_task_id)]
    while frontier:
        next_frontier: list[str] = []
        for parent_id in frontier:
            # Metadata only: each child's transcript is read when its
            # turn comes (below), so the budget check can stop the walk
            # before the siblings' transcripts are ever read.
            for row in _load_subagent_rows_by_parent_task_id(parent_id):
                sub_id = str(row.get("task_id") or "")
                if not sub_id or sub_id in seen:
                    continue
                seen.add(sub_id)
                next_frontier.append(sub_id)
                events = peek(sub_id)
                if not events:
                    persisted = _load_chat_events_by_task_id(sub_id)
                    events = cast(
                        "list[dict[str, Any]]", (persisted or {}).get("events") or [],
                    )
                entry = {
                    "task": row.get("task", ""),
                    "task_id": sub_id,
                    "parent_task_id": parent_id,
                    "events": with_synthesized_events(events, row),
                    "metrics": task_metrics_from_session(row),
                }
                # ``json.dumps`` escapes to ASCII: its length is the byte size.
                used += len(json.dumps(entry))
                if used > max_bytes:
                    return out, used, True
                out.append(entry)
        frontier = next_frontier
    return out, used, False

# Bound the opening handshake, including preparation of an HTTP answer.
# Once a download is under way, only a stall times it out (see
# ``_HeadAwareServerConnection.send_context``).
_OPEN_TIMEOUT_SECONDS = 300.0

# A connection that has only been sent stored answers (the app's files,
# ``http_speed.StoredAnswers``) is still in its opening handshake as
# far as ``websockets`` knows, and is cut off when ``open_timeout`` is
# over.  It answers from the store for this long, so that the last
# such answer has as long again to reach its reader; a later request
# is answered the ordinary way, which closes the connection.
_STORED_ANSWER_SECONDS = _OPEN_TIMEOUT_SECONDS / 2

_MAX_VOICE_AUDIO_B64 = 4 * 1024 * 1024

_TLS_DIR: Path | None = None


def _tls_dir() -> Path:
    """Return the directory holding the self-signed TLS cert/key pair."""
    return _TLS_DIR if _TLS_DIR is not None else machine_home() / "tls"


def _tunnel_backoff_delay(failure_count: int) -> int:
    """Return the backoff delay for *failure_count* consecutive failures.

    The first failure delays by :data:`_TUNNEL_BACKOFF_INITIAL` seconds
    and each additional failure doubles the delay, capped at
    :data:`_TUNNEL_BACKOFF_MAX`.  A *failure_count* of zero returns
    zero (no backoff).

    Args:
        failure_count: Number of consecutive failures observed.

    Returns:
        Seconds to wait before the next restart attempt.
    """
    if failure_count <= 0:
        return 0
    delay: int = _TUNNEL_BACKOFF_INITIAL * (2 ** (failure_count - 1))
    return min(delay, _TUNNEL_BACKOFF_MAX)


def _is_rate_limit_line(line: str) -> bool:
    """Return True if *line* indicates Cloudflare rate-limiting.

    Matches the substrings in :data:`_RATE_LIMIT_INDICATORS`
    case-insensitively.  A typical rate-limited cloudflared stderr
    line looks like::

        ERR Error unmarshaling QuickTunnel response: error code: 1015
            error="invalid character 'e' ..."  status_code="429 Too Many Requests"

    Args:
        line: A single line of cloudflared stderr.

    Returns:
        True when the line names HTTP 429 or Cloudflare error 1015.
    """
    low = line.lower()
    return any(ind in low for ind in _RATE_LIMIT_INDICATORS)


def _rate_limit_backoff_seconds() -> int:
    """Return the backoff to apply after a rate-limited tunnel attempt.

    Uses :data:`_TUNNEL_RATE_LIMIT_BACKOFF` as the floor and adds a
    cryptographically-random jitter of up to
    :data:`_TUNNEL_RATE_LIMIT_JITTER` seconds so concurrent daemons on
    the same egress IP do not synchronise into the same retry window
    and re-trigger the rate-limit cooldown.
    """
    jitter = secrets.randbelow(_TUNNEL_RATE_LIMIT_JITTER + 1)
    return _TUNNEL_RATE_LIMIT_BACKOFF + jitter


def _bound_loopback(*ws_servers: Any, wildcard_v4: bool = True) -> tuple[str, int]:
    """Return the ``(host, port)`` a same-machine client should dial.

    A listener bound to ``localhost`` or a wildcard may hold several
    sockets (IPv4 and IPv6, each with its own ephemeral port when the
    daemon asked for port 0).  Prefers an IPv4 socket reachable at
    ``127.0.0.1``, then an IPv6 one reachable at ``::1``, over the
    given servers in order (``None`` entries are skipped); when no
    socket is reachable over loopback, the first bound address.

    Args:
        ws_servers: ``websockets`` servers whose ``sockets`` are bound.
        wildcard_v4: Whether a socket bound to ``0.0.0.0`` is reached
            at ``127.0.0.1``.  Not on macOS while another process holds
            that address of the port: it is that process which answers
            there (:meth:`RemoteAccessServer._wants_loopback_alias`).

    Returns:
        The URL host (IPv6 in brackets) and the port of the chosen socket.
    """
    fallback: tuple[str, int] | None = None
    v6: tuple[str, int] | None = None
    sockets = [
        sock for server in ws_servers if server is not None for sock in server.sockets
    ]
    for sock in sockets:
        addr, port = sock.getsockname()[:2]
        if sock.family == socket.AF_INET:
            if addr == "127.0.0.1" or (wildcard_v4 and addr == "0.0.0.0"):
                return "127.0.0.1", port
        elif sock.family == socket.AF_INET6 and addr in ("::1", "::") and v6 is None:
            v6 = ("[::1]", port)
        if fallback is None:
            fallback = (f"[{addr}]" if sock.family == socket.AF_INET6 else addr, port)
    if v6 is not None:
        return v6
    if fallback is None:
        raise RuntimeError("the WSS listener has no bound socket")
    return fallback


def _hop_address(hop: str) -> str:
    """Return the address one forwarded hop names, without the brackets or port a relay may add.

    The forms in use are ``203.0.113.9``, ``203.0.113.9:4711``,
    ``2001:db8::1``, ``[2001:db8::1]`` and ``[2001:db8::1]:4711``.
    """
    hop = hop.strip()
    if hop.startswith("["):
        return hop[1:].partition("]")[0]
    if hop.count(":") == 1:
        return hop.partition(":")[0]
    return hop


def _forwarded_client_ip(websocket: ServerConnection) -> str:
    """Return the visitor's address as a relay on this machine reported it, or ``""``.

    The returned value must be treated as trusted **only** for
    loopback TCP peers (see :meth:`RemoteAccessServer._client_ip`):
    such a peer is a relay on this machine, cloudflared or a reverse
    proxy.

    A relay hands on the ``X-Forwarded-For`` it is sent with the
    address of the peer it accepted appended.  The list therefore
    reads, left to right, the visitor's own text and then one hop per
    relay, and the visitor is the last hop that is not a loopback
    address (a loopback hop is a relay on this machine in front of
    another one).  On the tunnel Cloudflare's edge writes that hop,
    the address it also puts in ``Cf-Connecting-Ip``.  An earlier hop
    is never read: the visitor changes it with every request, and a
    lockout keyed on it never trips.

    ``Cf-Connecting-Ip`` is read only when the list names no visitor:
    a proxy that is not Cloudflare passes the visitor's own through.

    A request that carries either header was relayed, whatever the
    header says.  So was one that carries ``X-Forwarded-Host`` or
    ``X-Forwarded-Proto``: a Go reverse proxy sets both and drops
    ``X-Forwarded-For`` when it does not know its peer's address.  A
    relayed request whose headers name no address but this machine's
    reads as ``"?"``, never as no header and never as a loopback
    address: either would pass the visitor for a client on this
    machine, which needs no password.  Several lines of one header are
    read as one comma-separated list.

    Args:
        websocket: The server connection whose upgrade request headers
            are inspected.

    Returns:
        The forwarded client IP as a string, ``"?"`` when the headers
        name none that can be believed, or ``""`` when the request
        carries none of these headers.
    """
    request = getattr(websocket, "request", None)
    headers = getattr(request, "headers", None)
    if headers is None:
        return ""
    forwarded_for = headers.get_all("X-Forwarded-For")
    cloudflare = headers.get_all("Cf-Connecting-Ip")
    hops = ",".join(forwarded_for).split(",")[::-1] + ",".join(cloudflare).split(",")[:1]
    for hop in hops:
        address = _hop_address(hop)
        if address and not sorcar_api.is_loopback_ip(address):
            return address
    relayed = (
        forwarded_for
        or cloudflare
        or "X-Forwarded-Host" in headers
        or "X-Forwarded-Proto" in headers
    )
    return "?" if relayed else ""


def _names_this_machine(request: Request) -> bool:
    """Whether *request* names this machine alone as its ``Host`` and its ``Origin``.

    A browser on this machine also sends the requests of other sites'
    pages, over loopback and with no forwarded client IP.  A
    cross-site script's names its site as ``Origin``.  After a DNS
    rebinding (the site's name re-pointed at 127.0.0.1) the page's
    requests are same-origin and the browser lets it read the answers:
    only the ``Host`` they name tells them from those of the web app
    opened at ``http://127.0.0.1:<port>``.  A header that is absent
    names nobody: a program on this machine need send neither.

    Returns:
        True when every ``Host`` and ``Origin`` line of the request
        names ``localhost`` or a loopback address.
    """
    headers = request.headers
    urls = [f"//{host}" for host in headers.get_all("Host")] + headers.get_all("Origin")
    try:
        hosts = [urlsplit(url).hostname or "" for url in urls]
    except ValueError:  # ``Host: [``
        return False
    return all(host == "localhost" or sorcar_api.is_loopback_ip(host) for host in hosts)


def _basic_auth_password(request: Request) -> str:
    """Return the password of *request*'s ``Authorization: Basic`` header, ``""`` when none.

    The user name before the colon is ignored: the daemon has one
    password, not accounts.  An unreadable credential, or more than
    one header line, reads as no password.
    """
    credentials = request.headers.get_all("Authorization")
    scheme, _, credential = (credentials[0] if len(credentials) == 1 else "").partition(" ")
    if scheme.lower() != "basic":
        return ""
    try:
        decoded = base64.b64decode(credential.strip(), validate=True).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return ""
    return decoded.partition(":")[2]


def _no_password_refusal() -> Response:
    """The 403 page for a peer that is not local while no remote password is set."""
    return _error_page(
        403,
        "This device is not allowed yet",
        f"Remote access to this {PRODUCT_NAME} server is turned "
        f"off. On the computer running {PRODUCT_NAME}, set a "
        "remote password in Settings (or run install.sh); "
        "then come back to this page.",
        "Only localhost may connect while no remote password "
        f"is set (remote_password in ~/{HOME_DIR}/config.json); "
        "set one in Settings on that computer or run install.sh.",
    )


_HEAD_200 = (
    b"HTTP/1.1 200 OK\r\n"
    b"Content-Length: 0\r\n"
    b"Connection: close\r\n"
    b"\r\n"
)

_HEAD_403 = (
    b"HTTP/1.1 403 Forbidden\r\n"
    b"Content-Length: 0\r\n"
    b"Connection: close\r\n"
    b"\r\n"
)


def _peer_ip(connection: Any) -> str:
    """Return *connection*'s raw TCP peer address, or ``""`` when unknown."""
    addr = getattr(connection, "remote_address", None)
    return str(addr[0]) if addr else ""


def _auth_bucket(ip: str) -> str:
    """Return the lockout bucket of the client address *ip*.

    Failed logins are counted per bucket, not per address as written:
    a host is routinely given a whole IPv6 /64, and counted per
    address it would have :data:`_AUTH_FAIL_MAX` guesses for each of
    its 2**64 addresses and for each spelling of one.  An IPv4 address
    is its own bucket, an IPv4-mapped IPv6 address
    (``::ffff:203.0.113.9``, how a dual-stack socket names an IPv4
    peer) the bucket of that IPv4 address, and any other IPv6 address
    the /64 network it is in.  Brackets and a zone id (``%eth0``) are
    not part of the address.

    Args:
        ip: A client address as :meth:`RemoteAccessServer._client_ip`
            returns it.

    Returns:
        The bucket: ``203.0.113.9``, ``2001:db8:5:6::/64``, or *ip*
        itself when it is no address (``"?"``).
    """
    try:
        address = ipaddress.ip_address(ip.partition("%")[0].strip("[]"))
    except ValueError:
        return ip
    if isinstance(address, ipaddress.IPv6Address):
        mapped = address.ipv4_mapped
        if mapped is None:
            return str(ipaddress.ip_network(f"{address}/64", strict=False))
        return str(mapped)
    return str(address)


def _connection_peer_is_loopback(connection: Any) -> bool:
    """Return True when *connection*'s raw TCP peer is loopback.

    Deliberately ignores the forwarded-client headers that
    :meth:`RemoteAccessServer._client_ip` trusts for loopback peers:
    this check gates ACCESS (the empty-password localhost-only
    lockdown), so only the unforgeable transport-level peer address
    may be consulted.  An unknown peer address counts as NOT loopback
    (fail closed).

    Args:
        connection: A WebSocket server connection (or any object with
            a ``remote_address`` tuple).

    Returns:
        True when the TCP peer is an IPv4/IPv6 loopback address.
    """
    return sorcar_api.is_loopback_ip(_peer_ip(connection))


def _head_health_response(connection: Any, remote_password: Callable[[], str]) -> bytes:
    """Return the reply for a HEAD health check from *connection*.

    Cloudflare's origin health checks arrive from the local
    cloudflared (a loopback peer) and must keep getting 200 so the
    tunnel stays registered.  A NON-loopback HEAD probe is answered
    403 while the configured ``remote_password`` is empty, matching
    the localhost-only lockdown that
    :meth:`RemoteAccessServer._process_request` enforces for every
    parsed request — without this, a LAN peer's HEAD would bypass the
    gate (it is answered before the websockets HTTP parser runs).
    *remote_password* is consulted only on that non-loopback path,
    and it is the server's stat-cached reader
    (:meth:`RemoteAccessServer._stored_remote_password`), so a LAN
    peer hammering HEAD costs the event loop a ``stat`` per probe,
    not a config parse, and the hot loopback checks pay nothing.

    Args:
        connection: The server connection that received the HEAD.
        remote_password: Returns the configured ``remote_password``.

    Returns:
        The raw HTTP response bytes to write to the transport.
    """
    if _connection_peer_is_loopback(connection):
        return _HEAD_200
    if not remote_password():
        return _HEAD_403
    return _HEAD_200

# Cap on the bytes buffered while waiting for the first CRLF of an
# incoming request line.  Matches the conventional HTTP request-line
# limit; anything longer is fed to the websockets parser (which
# rejects it) instead of being buffered without bound (F4-08).
_MAX_HEAD_LINE_BYTES = 8192


# Seconds a freshly accepted peer gets to send its first byte (a TLS
# ClientHello or an HTTP request line) before the socket is dropped.
_SNIFF_TIMEOUT_SECONDS = 10.0

_SNIFF_EXECUTOR = ThreadPoolExecutor(
    max_workers=_EXECUTOR_WORKERS, thread_name_prefix="kiss-web-sniff",
)
"""Workers isolated from blocking daemon work for Windows' socket peeks."""

_SIMPLEAPP_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="kiss-web-simpleapp")
"""Workers of the Baby TV page's API calls (:meth:`RemoteAccessServer._serve_simpleapp`).

Each call waits for this daemon's own answers on a connection of its
own, and such an answer may need a worker of the default executor: the
calls must never be what holds those workers.
"""

_SDLC_EXECUTOR = ThreadPoolExecutor(max_workers=16, thread_name_prefix="kiss-web-sdlc")
"""Workers of the SDLC pages' calls (:meth:`RemoteAccessServer._serve_sdlc_socket`).

A call reads and writes the app's store and may ask a model: it must
never hold a worker of the default executor, nor the event loop.
"""

_SDLC_GUEST_TOKEN_WAIT = 10.0
"""Seconds a tester's page has to send the token of its link (``/sdlc/guest-ws``)."""

_PLAIN_HTTP_REFUSAL = (
    b"HTTP/1.1 400 Bad Request\r\n"
    b"Content-Type: text/plain; charset=utf-8\r\n"
    b"Connection: close\r\n"
    b"Content-Length: 58\r\n\r\n"
    b"Plain HTTP is served to this computer only; use https://.\n"
)


def _queue_sdlc_frame(
    loop: asyncio.AbstractEventLoop, outbox: asyncio.Queue[str | None], frame: str | None,
) -> None:
    """Queue *frame* for an SDLC page from any thread; ``None`` ends the page's socket.

    Args:
        loop: The event loop that serves the page's socket.
        outbox: The frames of that page (:meth:`RemoteAccessServer._write_sdlc_frames`).
        frame: A text frame, or None to close the socket.
    """
    loop.call_soon_threadsafe(outbox.put_nowait, frame)


async def _peek_first_byte(sock: Any) -> bytes:
    """Return the first byte a peer sent on *sock* without consuming it.

    *sock* is the transport's ``TransportSocket``, whose reading is
    paused.  A duplicate descriptor shares its open file, so waiting
    for the duplicate to become readable (the loop refuses a reader on
    the transport's own descriptor) and ``MSG_PEEK``-ing it leaves the
    bytes in the kernel buffer for the transport to read afterwards.
    ``b""`` means the peer closed the connection first.

    Windows' proactor loop has no reader callbacks: there a worker
    thread blocks on its own duplicate (:func:`_peek_first_byte_blocking`),
    which it closes itself, so a cancelled caller never leaves the
    thread waiting on a descriptor that was closed and reused.
    """
    with sock.dup() as peek_sock:
        while True:
            try:
                await _wait_readable(peek_sock.fileno())
            except NotImplementedError:
                break
            try:
                return bytes(peek_sock.recv(1, socket.MSG_PEEK))
            except BlockingIOError:
                continue
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_SNIFF_EXECUTOR, _peek_first_byte_blocking, sock)


def _peek_first_byte_blocking(sock: Any) -> bytes:
    """Thread half of :func:`_peek_first_byte`: peek on a blocking duplicate of *sock*.

    Returns ``b""`` when the peer closed first or nothing arrived
    within the sniff timeout.
    """
    peek_sock = sock.dup()
    peek_sock.settimeout(_SNIFF_TIMEOUT_SECONDS)
    try:
        return bytes(peek_sock.recv(1, socket.MSG_PEEK))
    except OSError:  # includes the socket timeout
        return b""
    finally:
        peek_sock.close()


async def _wait_readable(fd: int) -> None:
    """Wait until *fd* is readable through the loop's reader callbacks.

    Raises ``NotImplementedError`` on a loop without them (Windows'
    proactor loop).
    """
    loop = asyncio.get_running_loop()
    readable: asyncio.Future[None] = loop.create_future()
    loop.add_reader(fd, _settle, readable)
    try:
        await readable
    finally:
        loop.remove_reader(fd)


def _settle(future: asyncio.Future[None]) -> None:
    if not future.done():
        future.set_result(None)


class _HeadAwareServerConnection(ServerConnection):
    """``ServerConnection`` that speaks TLS or plain HTTP as the peer does.

    One port serves both: the first byte of a connection is peeked at
    before ``websockets`` sees the transport.  A TLS ClientHello
    (``0x16``) wraps the transport in TLS with the server's certificate,
    as every LAN browser, tunnel edge and machine link sends; any
    other first byte is plain HTTP, served to peers on this machine's
    loopback (``http://127.0.0.1:8787``, cloudflared's origin) and
    refused with 400 from anywhere else, so a password never crosses a
    network in the clear.

    It also answers the HEAD health checks Cloudflare tunnels send
    (``websockets`` accepts only GET and would otherwise mark the
    origin unhealthy): a first request line starting with ``HEAD ``
    gets a 200 and the connection is closed.

    And it answers a request for one of the app's files from memory
    when the answer to that very URL is stored (:meth:`_send_stored`),
    and leaves the connection open for the next request, which is
    looked at in the same way.  ``websockets`` sees none of these
    requests; it gets the connection with the first request that is
    not answered here (the page, a WebSocket upgrade, a file not yet
    stored), answers it and closes as it always did.

    A connection ``websockets`` has not been given yet (sniffing, or in
    its TLS handshake) is not in the server's ``connections``, so
    ``Server.close()`` would leave it open: *sniffing* collects the raw
    transports of those connections, and
    :meth:`RemoteAccessServer._close_ws_listeners` closes them.  It
    also holds the transport of a connection kept open after a stored
    answer, which ``Server.close()`` would wait for until its opening
    handshake times out.

    The connection of another machine's link gets a :attr:`channel` in
    its handshake (:meth:`ServerApi._admit_machine
    <kiss.server.sorcar.ServerApi._admit_machine>`,
    :mod:`kiss.agents.sorcar.machine_channel`).  From then on
    :meth:`send` seals every message and :meth:`recv` (and so the
    iteration over the connection) opens every one, so the rest of the
    daemon reads and writes the link as it does any client; a message
    the channel refuses ends the connection.
    """

    def __init__(
        self,
        protocol: Any,
        server: Any,
        remote_password: Callable[[], str],
        ssl_context: ssl.SSLContext | None = None,
        sniffing: set[Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(protocol, server, **kwargs)
        self._ssl_context = ssl_context
        self._sniffing = sniffing if sniffing is not None else set()
        self._remote_password = remote_password
        self._raw_transport: Any = None
        self._sniff_task: asyncio.Task[None] | None = None
        # Whether ``websockets`` has been given the transport (plain
        # right after the sniff; TLS once the handshake is done).
        self._attached: bool = False
        # The task running the opening handshake, while it runs.
        self._handshake_task: asyncio.Task[Any] | None = None
        self._head_buffer: bytes = b""
        self._head_checked: bool = False
        # Until when a request is answered from the stored answers.
        self._stored_until = time.monotonic() + _STORED_ANSWER_SECONDS
        # Whether the client left a handshake nothing had gone wrong in
        # (see ``_drop_handshake``).
        self._client_left: bool = False
        # The channel of a machine link, once its handshake made one.
        self.channel: machine_channel.Channel | None = None
        # Held from the sealing of a message to its write: the other
        # end opens the messages in the order they were sealed.
        self._sealing = asyncio.Lock()

    async def send(self, message: Any, text: bool | None = None) -> None:
        """Send *message*, sealed once the connection has a channel.

        Args:
            message: The text or the bytes to send.
            text: As for ``ServerConnection.send``; a sealed message is
                always sent as a binary one.

        Raises:
            ConnectionClosed: The connection is closed, or the channel
                could not seal the message.
        """
        if self.channel is None:
            await super().send(message, text)
            return
        async with self._sealing:
            try:
                sealed = self.channel.seal(message)
                await super().send(sealed)
            except BaseException as error:
                # A message that was not sealed, or was counted and did
                # not go out whole: nothing sent after it would open.
                self.transport.abort()
                if isinstance(error, machine_channel.ChannelError):
                    raise machine_channel.violated(error) from error
                raise

    def write_at_once(self, text: str) -> bool:
        """Write the frame *text* now where ``await send(text)`` would not wait either.

        ``send`` makes the frame, hands it to the transport and then
        waits while the connection has more unsent than its limit.  A
        short frame for an open connection with nothing unsent is
        never waited for, and what is left of ``send`` then is what
        the library's ``broadcast`` does in one plain call: no
        coroutine, no context manager and no task for a frame the
        socket takes at once.  Right after the pause between two
        events of a stream, when nothing the loop runs is in the
        processor's caches, those were 10 to 15 us of the 40 the
        loop took to write a frame.

        A machine link's frame (:attr:`channel`) is sealed and written
        in that one call, with no wait between the two, so the other
        end still opens the messages in the order they were sealed;
        while a ``send`` holds the sealing lock the frame is left to
        ``send``, which queues behind it.  A frame that was not
        sealed, or was counted and not written, ends the connection
        as it does in :meth:`send`.

        Every other frame is left to :meth:`send`: a long one
        (:data:`_AT_ONCE_CHARS`), and one for a connection that is
        closing (``send`` raises its closing error) or has unsent
        bytes (``send`` waits for the peer when they are too many).

        Args:
            text: One frame, or one part of a big one.

        Returns:
            True when *text* was written; False when ``send`` has to
            send it.

        Raises:
            ExceptionGroup: The transport refused the frame.
            ConnectionClosed: The channel could not seal the frame.
        """
        transport = self.transport
        if (
            len(text) > _AT_ONCE_CHARS
            or self.state is not State.OPEN
            or transport.is_closing()
            or transport.get_write_buffer_size()
        ):
            return False
        if self.channel is None:
            broadcast((self,), text, raise_exceptions=True)
            return True
        if self._sealing.locked():
            return False
        try:
            broadcast((self,), self.channel.seal(text), raise_exceptions=True)
        except BaseException as error:
            transport.abort()
            if isinstance(error, machine_channel.ChannelError):
                raise machine_channel.violated(error) from error
            raise
        return True

    @overload
    async def recv(self, decode: Literal[True]) -> str: ...

    @overload
    async def recv(self, decode: Literal[False]) -> bytes: ...

    @overload
    async def recv(self, decode: bool | None = None) -> str | bytes: ...

    async def recv(self, decode: bool | None = None) -> str | bytes:
        """Return the next message, opened once the connection has a channel.

        Args:
            decode: As for ``ServerConnection.recv``: ``True`` for text,
                ``False`` for bytes, ``None`` for what the sender sent.

        Raises:
            ConnectionClosed: The connection is closed, or the message
                is not the next one the other end sealed (altered,
                repeated, out of order, or sent in the clear).
        """
        if self.channel is None:
            return await super().recv(decode)
        try:
            message = self.channel.open(await super().recv())
        except machine_channel.ChannelError as error:
            self.transport.abort()
            raise machine_channel.violated(error) from error
        return machine_channel.as_asked(message, decode)

    def connection_made(self, transport: Any) -> None:
        """Hold a fresh transport back until its first byte says TLS or plain.

        Called twice for a TLS connection: with the raw transport (which
        is only sniffed) and, once the handshake is done, by the TLS
        layer with the TLS transport, which ``websockets`` gets.
        """
        if self._ssl_context is None or self._attached:
            self._attach(transport)
            return
        self._raw_transport = transport
        self._sniffing.add(transport)
        transport.pause_reading()
        self._sniff_task = asyncio.get_running_loop().create_task(self._sniff(transport))

    def _attach(self, transport: Any) -> None:
        self._sniffing.discard(self._raw_transport)
        self._attached = True
        super().connection_made(transport)

    async def _sniff(self, transport: Any) -> None:
        try:
            await self._sniff_or_raise(transport)
        except Exception:
            # Whatever went wrong, a paused transport must not linger.
            logger.debug("sniffing a connection failed", exc_info=True)
            transport.close()

    async def _sniff_or_raise(self, transport: Any) -> None:
        try:
            first = await asyncio.wait_for(
                _peek_first_byte(transport.get_extra_info("socket")),
                _SNIFF_TIMEOUT_SECONDS,
            )
        except (TimeoutError, OSError):
            first = b""
        if not first:
            transport.close()
            return
        if first == b"\x16":
            # What ``loop.start_tls`` does, except that the TLS layer
            # calls ``connection_made`` itself when the handshake
            # completes: the request a TLS 1.3 client sends right behind
            # its Finished (and a close_notify after it) then reaches an
            # attached connection, in order, before the TLS layer acts
            # on the EOF.  ``start_tls`` would hand the transport back
            # only later, after those bytes were delivered.
            self._attached = True
            loop = asyncio.get_running_loop()
            handshake: asyncio.Future[None] = loop.create_future()
            handshake.add_done_callback(self._handshake_done)
            # ``connection_made`` sniffs only when a context is set.
            assert self._ssl_context is not None
            tls = sslproto.SSLProtocol(
                loop, self, self._ssl_context, handshake, server_side=True,
            )
            transport.set_protocol(tls)
            tls.connection_made(transport)
            transport.resume_reading()
            return
        peer = transport.get_extra_info("peername")
        if peer and sorcar_api.is_loopback_ip(str(peer[0])):
            self._attach(transport)
            transport.resume_reading()
            return
        transport.write(_PLAIN_HTTP_REFUSAL)
        transport.close()

    def _handshake_done(self, handshake: asyncio.Future[None]) -> None:
        """Read a failed TLS handshake's exception (it is logged by the TLS layer).

        The TLS layer reports a connection lost during the handshake
        here only (never through :meth:`connection_lost`), so the raw
        transport leaves the sniffing set here too.
        """
        self._sniffing.discard(self._raw_transport)
        if not handshake.cancelled():
            handshake.exception()

    async def handshake(self, *args: Any, **kwargs: Any) -> None:
        """Run the opening handshake; :meth:`_drop_handshake` ends it for a client that left.

        The answer to a request is prepared across awaits (the page
        render, the certificate check, its compression).  ``websockets``
        finishes one whose client left meanwhile and logs two errors
        for the write to a connection that is closed already.
        """
        self._handshake_task = asyncio.current_task()
        self._open_timer = self.loop.call_later(_OPEN_TIMEOUT_SECONDS, self.transport.abort)
        try:
            await super().handshake(*args, **kwargs)
        finally:
            self._open_timer.cancel()
            self._handshake_task = None

    @contextlib.asynccontextmanager
    async def send_context(self, *, expected_state: State = State.OPEN) -> AsyncIterator[None]:
        """Drain an HTTP reply before websockets starts closing its connection."""
        async with super().send_context(expected_state=expected_state):
            yield
            if expected_state is State.CONNECTING and self.protocol.close_expected():
                # websockets 15 server.py:524-539 queues the HTTP reply then EOF.
                # asyncio/connection.py:903-954 starts close_timeout *before*
                # writing them and aborts after 10 s. Under TLS, drain() can
                # return with most of the wake-word archive still queued on
                # the TCP transport. Defer EOF (including TLS shutdown)
                # until the reply has drained, however long that takes.
                for data in self.protocol.data_to_send():
                    if data:  # the empty chunk signals EOF
                        self.transport.write(data)
                if (
                    self.transport.get_write_buffer_size()
                    or self._socket_transport().get_write_buffer_size()
                ):
                    self._open_timer.cancel()
                    await _await_while_draining(self.transport, self._drain_http(), _SEND_TIMEOUT)
                if self.transport.can_write_eof():
                    self.transport.write_eof()
                else:
                    self.transport.close()

    async def _drain_http(self) -> None:
        # Pipelined input would start the same timer in data_received().
        # Let send_context start it once, after the last byte has gone.
        timeout = self.close_timeout
        self.close_timeout = None
        try:
            while not self.transport.is_closing() and _unsent_bytes(self.transport):
                await asyncio.sleep(_PART_ROOM_TICK)
        finally:
            self.close_timeout = timeout

    def _drop_handshake(self) -> None:
        """Cancel the opening handshake of a client that has left.

        Nobody is left to read an answer, and ``websockets`` would log
        the lost connection as a failed handshake, with a traceback: a
        request still being answered, a browser's unused preconnect, a
        HEAD health check answered here (``websockets`` never sees that
        request).  Two handshakes stay with ``websockets``, which logs
        them: one whose request it could not parse, and one whose
        answer this server failed to prepare.

        Called at the client's EOF and again at the loss, which is what
        cancels when the EOF came with the TLS handshake's last flight,
        before the handshake task existed.
        """
        failure = self.protocol.handshake_exc
        if failure is None or (
            self.request is not None and isinstance(failure, websockets.InvalidHandshake)
        ):
            self._client_left = True
        if self._client_left and self._handshake_task is not None:
            self._handshake_task.cancel()

    def eof_received(self) -> None:
        """Drop the handshake under way: a FIN closes ``websockets``' side before the loss."""
        self._drop_handshake()
        super().eof_received()

    def connection_lost(self, exc: Exception | None) -> None:
        """Stop a pending sniff; hand the loss to ``websockets`` once it knows the transport.

        A handshake still under way is dropped (:meth:`_drop_handshake`):
        nobody is left to read an answer.
        """
        self._sniffing.discard(self._raw_transport)
        if self._sniff_task is not None and not self._sniff_task.done():
            self._sniff_task.cancel()
        self._drop_handshake()
        if hasattr(self, "transport"):
            self._sniffing.discard(self._socket_transport())
            super().connection_lost(exc)

    def _socket_transport(self) -> Any:
        """Return the transport of the connection's socket: the one under the TLS layer, if any."""
        return self.transport if self._raw_transport is None else self._raw_transport

    def _send_stored(self) -> bool:
        """Answer the request in the buffer from the stored answers, if one answers it.

        The request has to be one a stored answer may answer
        (:func:`~kiss.server.http_speed.replayable`), from a peer the
        page and its files are served to: one on this machine, or
        anyone while a remote password is set, the rule of
        :meth:`RemoteAccessServer._process_request` and of
        :func:`_head_health_response`, checked for every request.  The
        connection has nothing unsent (a client is sent one stored
        answer at a time, so a peer that asks and never reads makes
        the daemon hold one answer, not as many as it asks for) and is
        younger than :data:`_STORED_ANSWER_SECONDS`.

        Returns:
            True when the answer was written: the connection stays open
            and its next bytes are a new request.  False when the
            request is ``websockets``' to answer.
        """
        asked = replayable(self._head_buffer)
        if (
            asked is None
            or not (_connection_peer_is_loopback(self) or self._remote_password())
            or time.monotonic() > self._stored_until
            or self.transport.get_write_buffer_size()
            or self._socket_transport().get_write_buffer_size()
        ):
            return False
        answer = STORED_ANSWERS.find(*asked)
        if answer is None:
            return False
        self.transport.writelines(answer)
        return True

    def data_received(self, data: bytes) -> None:
        """Intercept HEAD requests and requests with a stored answer before the websockets parser.

        Buffers incoming bytes until the first HTTP request line is
        complete.  If it starts with ``HEAD ``, writes a 200 OK and
        closes.  If the bytes are a request with a stored answer
        (:meth:`_send_stored`), writes that and takes the connection's
        next bytes for a new request.  Otherwise, feeds all buffered
        data to the normal websockets pipeline, which has the
        connection from then on.

        Args:
            data: Raw bytes from the transport.
        """
        if self._head_checked:
            super().data_received(data)
            return
        self._head_buffer += data
        idx = self._head_buffer.find(b"\r\n")
        if idx == -1:
            if len(self._head_buffer) > _MAX_HEAD_LINE_BYTES:
                # An unauthenticated peer sent an over-long first
                # request line; stop buffering (which would otherwise
                # grow without bound) and hand everything to the
                # websockets HTTP parser, whose own limits reject it.
                self._head_checked = True
                buffered = self._head_buffer
                self._head_buffer = b""
                super().data_received(buffered)
            return
        first_line = self._head_buffer[:idx]
        if first_line.startswith(b"HEAD "):
            self._head_checked = True
            self.transport.write(_head_health_response(self, self._remote_password))
            self.transport.close()
            return
        if self._send_stored():
            self._head_buffer = b""
            self._sniffing.add(self._socket_transport())
            return
        self._head_checked = True
        self._sniffing.discard(self._socket_transport())
        buffered = self._head_buffer
        self._head_buffer = b""
        super().data_received(buffered)


# The most text the remote webapp's editor is handed in one
# fileContent reply.
_OPEN_FILE_MAX_BYTES = 2_000_000

# An HTML page the webapp shows in its preview frame rather than in
# the editor (a shared chat page of a long task runs to tens of MB)
# has a far higher cap: past the editor cap it is served read-only,
# without a ``version`` stamp, so the client opens the preview and no
# editor for it, and its text travels in several frames
# (_reply_frames).  A page past this cap is too large to display.
_PREVIEW_SUFFIXES: frozenset[str] = frozenset({".html", ".htm"})
_OPEN_PREVIEW_MAX_BYTES = 64 * 1024 * 1024

# The most text one ``fileContent`` frame carries.  A bigger reply is
# split over frames of this size, every one but the last flagged
# ``more`` (:func:`_reply_frames`); ``media/main.js`` joins them
# (``joinFileContentChunks``), as does a machine link relaying a
# machine's reply (``MachineLink._exchange``).  Sized so one frame
# goes out well within ``_SEND_TIMEOUT`` on a slow link.
_FILE_CONTENT_CHUNK_CHARS = 4 * 1024 * 1024


def _reply_frames(reply: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Yield the frame(s) that carry *reply* to a client.

    Any reply but a ``fileContent`` with more text than
    :data:`_FILE_CONTENT_CHUNK_CHARS` is one frame, *reply* itself.
    Such a ``fileContent`` (an HTML page of tens of MB, see
    ``_PREVIEW_SUFFIXES``) is split: the first frame is *reply* with
    the first slice of its ``content``, every later frame carries the
    next slice under the reply's ``type``, ``path``, ``tabId``,
    ``token`` and ``machine`` (what the receiver matches the pieces
    by), and every frame but the last is flagged ``more``.

    Args:
        reply: The reply to send, as the handlers build it.
    """
    content = reply.get("content")
    size = _FILE_CONTENT_CHUNK_CHARS
    if (
        reply.get("type") != "fileContent"
        or not isinstance(content, str)
        or len(content) <= size
    ):
        yield reply
        return
    rest = {k: reply[k] for k in ("type", "path", "tabId", "token", "machine") if k in reply}
    for start in range(0, len(content), size):
        frame = (reply if start == 0 else rest) | {"content": content[start:start + size]}
        if start + size < len(content):
            frame["more"] = True
        yield frame


# Binary files the remote webapp shows in a tab instead of refusing: a
# PDF opens in the browser's built-in viewer, an image as a picture.
# Their bytes travel base64-encoded inside the fileContent reply, so
# the cap keeps one reply well under the 64 MiB WebSocket frame limit.
_OPEN_BINARY_MAX_BYTES = 24 * 1024 * 1024
# The largest file the Explorer takes in one ``fsAction`` ``upload``: above
# the 25 MiB a file of the users' chat has by default, so one dragged out of
# a chat is stored.  In base64 it is 43 MiB of the 64 MiB frame limit.
_UPLOAD_MAX_BYTES = 32 * 1024 * 1024
_INLINE_BINARY_MIMES: frozenset[str] = frozenset(
    {
        "application/pdf",
        "image/png",
        "image/jpeg",
        "image/gif",
        "image/webp",
        "image/bmp",
        "image/x-icon",
        "image/vnd.microsoft.icon",
        "image/avif",
    }
)


def _inline_binary_mime(path: Path) -> str:
    """The MIME type *path* is served inline as, or ``""`` for text/other."""
    mime = mimetypes.guess_type(path.name, strict=False)[0] or ""
    return mime if mime in _INLINE_BINARY_MIMES else ""


# A video or a sound file opens in a player tab that streams it from a
# /file/ link (kiss.server.file_links) instead of carrying it in the
# reply: one answer to a ``Range`` request carries at most this much,
# and an answer to a request without one (a download) the whole file
# up to the second cap.  An answer is one body, held in memory several
# times over on its way out (the read, the serialized answer, the
# transport's buffer), so a bigger file is never answered whole and the
# reply that links it says so (``noDownload``).
_FILE_LINK_CHUNK_BYTES = 8 * 1024 * 1024
_FILE_LINK_WHOLE_MAX_BYTES = 64 * 1024 * 1024


def _stream_mime(path: Path) -> str:
    """The ``video/*`` or ``audio/*`` type *path* is played as, or ``""``."""
    mime = mimetypes.guess_type(path.name, strict=False)[0] or ""
    return mime if mime.startswith(("video/", "audio/")) else ""


def _download_mime(path: Path) -> str:
    """The MIME type the bytes of *path* are offered for download as.

    The type its name says, so the device that saves the file knows
    what opens it; ``application/octet-stream`` for a name that says
    none, and for a document a browser runs (HTML, SVG and every other
    XML type): opened from its download link in a tab of its own, such
    a document would run in the webapp's origin.
    """
    mime = mimetypes.guess_type(path.name, strict=False)[0] or ""
    if not mime or mime in ("text/html", "text/xml", "application/xml") or mime.endswith("+xml"):
        return "application/octet-stream"
    return mime

# Caps on an openFile directory-listing reply, so one click on a huge
# directory (node_modules, .git/objects, ...) cannot produce a
# multi-megabyte WSS message: at most this many entries, and at most
# this many characters of entry lines (deep absolute prefixes repeat on
# every line, so an entry cap alone does not bound the reply size); the
# header and truncation-note lines are the only text beyond that.
_DIR_LISTING_MAX_ENTRIES = 2_000
_DIR_LISTING_MAX_CHARS = 512_000


def _folders_first(entry: tuple[str, bool, bool]) -> tuple[bool, str]:
    """Order a folder's ``(name, is a folder, is a link)`` entries: folders first, by name."""
    return not entry[1], entry[0]


def _directory_listing_text(directory: Path, work_dir: str = "") -> str:
    """Render *directory* as the plain-text listing served for a dir click.

    The remote-web client shows ``openFile`` replies in a text content
    tab, so a clicked directory link is answered with this listing
    instead of file bytes: one absolute path per line, directories
    first (marked with a trailing ``/``), each group sorted by name.
    Unreadable directories raise ``OSError`` for the caller's existing
    error handling; listings longer than
    :data:`_DIR_LISTING_MAX_ENTRIES` entries or whose entry lines would
    exceed :data:`_DIR_LISTING_MAX_CHARS` characters are truncated with
    a trailing note.

    Args:
        directory: The resolved, existing directory to list.
        work_dir: The work folder of a guest's command
            (:func:`kiss.server.explorer.folder_entries`); the owner
            needs none.

    Returns:
        The listing text, starting with a ``<path>:`` header line.

    Raises:
        OSError: The directory cannot be read.
        kiss.core.guest.Refused: A guest may not read it.
    """
    from kiss.server.explorer import folder_entries

    entries = sorted(folder_entries(directory, work_dir), key=_folders_first)
    lines = [f"{directory}:", ""]
    used_chars = 0
    # A line is built only for an entry the reply may show.
    for name, is_dir, _ in entries[:_DIR_LISTING_MAX_ENTRIES]:
        entry_line = f"{directory / name}/" if is_dir else str(directory / name)
        if used_chars + len(entry_line) + 1 > _DIR_LISTING_MAX_CHARS:
            break
        lines.append(entry_line)
        used_chars += len(entry_line) + 1
    omitted = len(entries) + 2 - len(lines)  # two lines are the header's
    if omitted:
        lines.append(f"... {omitted} more entries not shown")
    if not entries:
        lines.append("(empty directory)")
    return "\n".join(lines) + "\n"

# The curl installer (scripts/install.sh) clones the public repo into
# ~/.kiss/kiss_ai; the Update button runs the install.sh of that clone.  Kept
# literal (not $KISS_HOME-relative) to match the installer exactly.
_KISS_AI_ROOT = Path.home() / ".kiss" / "kiss_ai"

# The public curl bootstrap (README's install one-liner).  When
# ~/.kiss/kiss_ai/install.sh is missing (the clone was deleted) the
# Update button falls back to this script, which clones ~/.kiss/kiss_ai
# and hands over to its install.sh.
_DEFAULT_BOOTSTRAP_INSTALL_URL = (
    "https://raw.githubusercontent.com/ksenxx/kiss_ai/main/scripts/install.sh"
)


_BOOTSTRAP_CONNECT_SECONDS = 30
"""How long the bootstrap's download waits for its server: to connect, and (wget) for more."""

_BOOTSTRAP_FETCH_SECONDS = 300
"""How long the whole download of the bootstrap may take."""

_RUN_BOUNDED = """\
import subprocess, sys
try:
    sys.exit(subprocess.run(sys.argv[2:], timeout=float(sys.argv[1])).returncode)
except subprocess.TimeoutExpired as exc:
    sys.exit(str(exc))
"""
"""A ``python -c`` program: the command ``argv[2:]``, run for ``argv[1]`` seconds at most.

Its exit status is the command's.  A command that still runs at the
deadline is killed (``SIGKILL``) and reaped, and the status is 1.
"""


def _bootstrap_install_url() -> str:
    """Return the URL of the curl bootstrap installer.

    Honours ``$KISS_UPDATE_BOOTSTRAP_URL`` (forks, tests — ``curl``
    accepts ``file://`` URLs) and otherwise returns the public
    ``scripts/install.sh`` raw URL from the README.

    Returns:
        The bootstrap installer URL.
    """
    return (
        os.environ.get("KISS_UPDATE_BOOTSTRAP_URL")
        or _DEFAULT_BOOTSTRAP_INSTALL_URL
    )


_INSTALLER_SSH = (
    "#!/bin/sh\nexec ssh -o BatchMode=yes -o ConnectTimeout=15"
    ' -o ServerAliveInterval=15 -o ServerAliveCountMax=4 "$@"\n'
)
"""The ``ssh`` the installer's git runs for an SSH remote when nothing else is chosen.

Stock OpenSSH waits for a silent server forever (no ``ConnectTimeout``,
which also bounds the banner exchange, and no ``ServerAliveInterval``),
and a passphrase prompt in the detached installer waits for nobody.
It is given as ``GIT_SSH``, which git takes only when neither
``GIT_SSH_COMMAND`` nor the repository's ``core.sshCommand`` is set.
"""

_INSTALLER_GIT_ENV_VAR = "KISS_INSTALLER_GIT_ENV"
"""The names the daemon added to its installer's environment, for the daemon it starts to drop."""


def _add_installer_git_env(env: dict[str, str], ssh_dir: Path) -> None:
    """Make the installer's git give up on a stalled server, keeping every setting of the user's.

    A git fetch, pull or clone that hangs holds the update barrier,
    which refuses every new task, for good.  Over HTTP git gives up
    below 1 KiB/s for a minute, over SSH when the server does not
    answer (:data:`_INSTALLER_SSH`, written into *ssh_dir*; not on
    Windows, where ``GIT_SSH`` names a program, not a script), and no
    prompt waits for a password nobody can type.  The names added are
    listed in :data:`_INSTALLER_GIT_ENV_VAR`: the daemon the installer
    starts inherits its environment and drops them
    (:func:`_drop_installer_git_env`), so its terminals and agents
    keep the user's git.

    Args:
        env: The installer's environment, changed in place.
        ssh_dir: The folder the ``ssh`` wrapper is written into.
    """
    defaults = {
        "GIT_HTTP_LOW_SPEED_LIMIT": "1024",
        "GIT_HTTP_LOW_SPEED_TIME": "60",
        "GIT_TERMINAL_PROMPT": "0",
    }
    if sys.platform != "win32":
        # Named ``ssh`` so git passes it OpenSSH's options; atomic, so
        # a git of another installer never runs half a file.
        ssh = ssh_dir / "installer-ssh" / "ssh"
        tmp = ssh.with_name(f"ssh.{os.getpid()}.tmp")
        try:
            ssh.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(_INSTALLER_SSH)
            tmp.chmod(0o755)
            os.replace(tmp, ssh)
            defaults["GIT_SSH"] = str(ssh)
        except OSError:  # an unwritable home: SSH stays unbounded
            pass
    added = [name for name in defaults if name not in env]
    for name in added:
        env[name] = defaults[name]
    env[_INSTALLER_GIT_ENV_VAR] = " ".join(added)


def _drop_installer_git_env() -> None:
    """Take out of this process's environment what a daemon added for its installer.

    Called at the start of a daemon an update's installer started
    (:func:`_add_installer_git_env`); a no-op for any other start.
    """
    for name in os.environ.pop(_INSTALLER_GIT_ENV_VAR, "").split():
        os.environ.pop(name, None)


def _find_install_script(root: Path) -> Path | None:
    """Return ``install.sh`` inside *root* if it exists, else ``None``.

    Args:
        root: Directory expected to contain ``install.sh`` (production
            callers pass :data:`_KISS_AI_ROOT`; tests pass a temp dir).

    Returns:
        The absolute script path, or ``None`` when missing/unreadable.
    """
    candidate = root / "install.sh"
    try:
        return candidate if candidate.is_file() else None
    except OSError:
        return None


ENTERPRISE_UPDATE_REFUSED = (
    f"This machine has the enterprise version of {PRODUCT_NAME}. The public update would "
    "replace it with the free version, without the enterprise apps and the sign-in with "
    "Google or Okta, so nothing was installed. Updates come from whoever set this machine up."
)
"""What the Update button answers where :func:`_public_update_only` holds."""


def _public_update_only(script: Path | None) -> bool:
    """Whether the one update this machine can make would remove its private package.

    Without a clone to install from (*script* is None, as on every
    customer's machine) the update is the public release, which has no
    private package (:mod:`kiss.core.singularity`) and whose installer
    deletes the one that is installed.  A machine that names a bootstrap
    of its own (``$KISS_UPDATE_BOOTSTRAP_URL``) does not take that release.

    Args:
        script: What :func:`_find_install_script` found.
    """
    return (
        script is None and singularity.installed()
        and _bootstrap_install_url() == _DEFAULT_BOOTSTRAP_INSTALL_URL
    )


def _query_quicktunnel_hostname(metrics_port: int) -> str | None:
    """Ask a cloudflared metrics endpoint for its quick-tunnel URL.

    Queries ``http://127.0.0.1:{metrics_port}/quicktunnel`` and returns
    the public ``https://`` URL built from the reported hostname, or
    ``None`` when the endpoint is unreachable, the response is
    malformed, or the hostname is empty / Cloudflare's ``api.``
    endpoint (which cloudflared reports before the real tunnel URL).

    Args:
        metrics_port: Port of cloudflared's ``--metrics`` endpoint.

    Returns:
        The ``https://`` tunnel URL, or ``None`` if unavailable.
    """
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{metrics_port}/quicktunnel",
            headers={"User-Agent": "kiss-web"},
        )
        with urllib.request.urlopen(req, timeout=2) as resp:
            data = json.loads(resp.read())
            hostname = data.get("hostname", "")
            if hostname and not hostname.startswith("api."):
                return f"https://{hostname}"
    except Exception:
        return None
    return None


def _reap_proc(proc: subprocess.Popen[str], kill: bool = False) -> None:
    """Close *proc*'s stderr pipe and wait for it (killing it first if asked).

    The tunnel spawn retains a failed ``cloudflared`` child between
    attempts; releasing it here keeps its pipe from lingering until GC.

    Args:
        proc: The child process to reap.
        kill: Kill a still-running child before waiting for it.
    """
    if kill:
        proc.kill()
    if proc.stderr is not None:
        proc.stderr.close()
    proc.wait()


def _pick_free_local_port() -> int:
    """Return a currently free TCP port on 127.0.0.1.

    Used to pre-assign a fixed ``--metrics`` port to ``cloudflared``
    so the watchdog can probe the same port reliably across restarts.
    There is a small TOCTOU window between releasing the socket and
    cloudflared binding it, but the only consequence is that
    cloudflared may fail to bind, which the watchdog will detect via
    the missing metrics endpoint and recover from on the next cycle.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
    return port


_CLOUDFLARED_PIDFILE: Path | None = None


def _cloudflared_pidfile() -> Path:
    """Return the path of the persisted cloudflared PID file."""
    if _CLOUDFLARED_PIDFILE is not None:
        return _CLOUDFLARED_PIDFILE
    return machine_home() / "cloudflared.pid"


_CLOUDFLARED_PIDFILE_LOCK_TIMEOUT_S = 5.0


def _cloudflared_pidfile_lock() -> Path:
    """The lock file serialising the pidfile's publication and retirement across daemons.

    Held through :func:`kiss.core.file_lock.exclusive_file_lock` by
    :func:`_save_cloudflared_pidfile` and :func:`_unlink_cloudflared_pidfile`:
    the retirement's read, comparison and unlink are one step, so a
    successor daemon's record published meanwhile is never the one
    deleted.  Readers keep relying on the atomic replacement (the lock
    is not reentrant, and the retirement reads under it).
    """
    pidfile = _cloudflared_pidfile()
    return pidfile.with_name(f".{pidfile.name}.lock")


_SYSTEMD_RUN_SCOPE_PREFIX = (
    "systemd-run", "--user", "--scope", "--collect", "--quiet", "--",
)


def _current_cgroup() -> str:
    """Return this process's ``/proc/self/cgroup`` content ('' off-Linux).

    The read only fails where the file does not exist (macOS, BSD) or
    procfs is unmounted — environments without systemd cgroups, where
    returning ``''`` correctly reports "not in a systemd service".
    """
    try:
        return Path("/proc/self/cgroup").read_text(encoding="utf-8")
    except OSError:
        return ""


def _cloudflared_launch_prefix(cgroup: str | None = None) -> list[str]:
    """Return an argv prefix that detaches cloudflared from a service cgroup.

    When ``kiss-web`` runs as a systemd service (the ``kiss-web.service``
    user unit installed by the installer), ``systemctl restart``
    SIGTERMs **every** process in the service's control group — systemd's
    default ``KillMode=control-group`` — so the ``start_new_session=True``
    cloudflared dies together with the daemon.  ``start_new_session``
    creates a new process *session* but cannot leave the *cgroup*, which
    is why every production restart logged "cloudflared pidfile points to
    dead pid; ignoring" and minted a fresh ``*.trycloudflare.com``
    hostname, defeating :func:`_try_adopt_existing_cloudflared`.

    Launching cloudflared through ``systemd-run --user --scope`` places it
    in its own transient ``run-*.scope`` unit *outside* the service
    cgroup, out of ``systemctl restart``'s reach.  With ``--scope`` the
    systemd-run process registers the scope and then ``exec``s the payload
    in-place, so the :class:`subprocess.Popen` pid IS cloudflared's pid
    (the pidfile and adoption logic keep working unchanged) and the
    stderr pipe used to parse the tunnel URL is preserved.  ``--collect``
    garbage-collects the scope even when cloudflared exits non-zero.

    Args:
        cgroup: ``/proc/self/cgroup`` content to inspect; ``None`` reads
            the real file.  Only the *final* path component is matched
            against ``.service`` — every user process lives under
            ``user@UID.service``, and transient scopes end in ``.scope``,
            so a substring match would misfire.

    Returns:
        The ``systemd-run`` argv prefix when this process is inside a
        systemd service cgroup and ``systemd-run`` is installed,
        otherwise ``[]`` (spawn cloudflared directly).
    """
    text = _current_cgroup() if cgroup is None else cgroup
    in_service = False
    for line in text.splitlines():
        unit = line.rsplit(":", 1)[-1].rsplit("/", 1)[-1].strip()
        if unit.endswith(".service"):
            in_service = True
            break
    if not in_service:
        return []
    if shutil.which("systemd-run") is None:
        return []
    return list(_SYSTEMD_RUN_SCOPE_PREFIX)


def _save_cloudflared_pidfile(
    pid: int, metrics_port: int, url: str | None,
) -> None:
    """Persist cloudflared's pid + metrics port + URL to disk.

    Written atomically via tmp + ``Path.replace`` so concurrent readers
    (a sibling ``kiss-web`` restarted by ``launchd``) never observe a
    partially-written file.  Best-effort: write failures are logged at
    DEBUG and do not propagate, since the worst case is that the next
    ``kiss-web`` startup falls back to spawning a fresh cloudflared.
    """
    data: dict[str, Any] = {"pid": pid, "metrics_port": metrics_port}
    if url:
        data["url"] = url
    try:
        with exclusive_file_lock(
            _cloudflared_pidfile_lock(), timeout=_CLOUDFLARED_PIDFILE_LOCK_TIMEOUT_S,
        ):
            atomic_write_text(
                _cloudflared_pidfile(), json.dumps(data) + "\n", create_mode=0o666,
            )
    except OSError as exc:
        logger.debug("Failed to write cloudflared pidfile: %s", exc)


def _load_cloudflared_pidfile() -> dict[str, Any] | None:
    """Read and validate the cloudflared pidfile.

    Returns the parsed dict (with at least an integer ``pid`` key) or
    ``None`` if the file is missing, malformed, or invalid.
    """
    try:
        raw = _cloudflared_pidfile().read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("pid"), int):
        return None
    return data


def _unlink_cloudflared_pidfile(pid: int) -> None:
    """Best-effort removal of the cloudflared pidfile.

    Used once the recorded cloudflared process is known to be dead so
    a later kiss-web does not try to adopt a stale pid.  Only a record
    still naming that process goes: a successor daemon
    sharing the home may have published its own tunnel while the
    retired one was waited for, and that record is kept (A21-3).
    Failures are ignored — the worst case is a stale pidfile that the
    next adoption attempt rejects via its pid-liveness check.

    Args:
        pid: The retired process whose record is to be removed.
    """
    try:
        with exclusive_file_lock(
            _cloudflared_pidfile_lock(), timeout=_CLOUDFLARED_PIDFILE_LOCK_TIMEOUT_S,
        ):
            data = _load_cloudflared_pidfile()
            if data is not None and data["pid"] != pid:
                return
            _cloudflared_pidfile().unlink(missing_ok=True)
    except OSError:
        pass


def _looks_like_cloudflared(pid: int) -> bool:
    """Return True iff the process behind *pid* appears to be cloudflared.

    The pidfile records only a bare integer PID, so after an unclean
    kiss-web shutdown the OS may have recycled that PID for an
    UNRELATED process.  Any code about to *signal* the recorded PID
    must therefore confirm the process identity first.  Uses
    ``ps -o comm=`` (portable across macOS and Linux) or, on Windows,
    the image path from :func:`kiss.core.processes.process_identity`,
    and matches the executable basename against ``cloudflared`` — the
    name of the binary both the spawn path and the adoption path launch.

    Returns:
        True when the command basename is exactly ``cloudflared`` (or
        ``cloudflared.exe``); False for any other process, a dead PID,
        or a ``ps`` failure (fail-safe: an unverifiable process is
        never signalled).  The match is exact — a prefix match would
        also kill an unrelated ``cloudflared-helper``-style process
        that inherited a recycled PID.
    """
    if sys.platform == "win32":  # pragma: no cover — Windows only
        # "<creation-time> <image path>"; the time carries no spaces.
        identity = _process_identity(pid) or ""
        comm = identity.split(" ", 1)[1] if " " in identity else ""
    else:
        try:
            result = subprocess.run(
                ["ps", "-p", str(pid), "-o", "comm="],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=5,
            )
        except Exception:
            return False
        comm = result.stdout.strip()
    if not comm:
        return False
    return Path(comm).name.lower() in ("cloudflared", "cloudflared.exe")


def _terminate_declined_cloudflared(pid: int, grace_s: float = 2.0) -> None:
    """Terminate a pidfile-recorded cloudflared we declined to adopt.

    A declined-but-alive cloudflared would otherwise be orphaned
    forever (the caller spawns a fresh one next), leaking a process
    and a metrics port and confusing the next adoption attempt.  Only
    pids recorded in our own pidfile are ever passed here — but the
    pidfile can be STALE: after an unclean shutdown the OS may have
    recycled the recorded PID for an unrelated process, so the
    process identity is verified (:func:`_looks_like_cloudflared`)
    before every signal; a mismatch only unlinks the stale pidfile.
    Sends SIGTERM, waits up to *grace_s*, re-verifies identity (the
    PID can be recycled inside the wait window too), escalates to
    SIGKILL if still alive, then unlinks the pidfile.  Also how the
    unhealthy-tunnel watchdog retires an adopted tunnel
    (:meth:`RemoteAccessServer._terminate_tunnel_proc`).
    """
    _terminate_cloudflared_pid(pid, grace_s)
    _unlink_cloudflared_pidfile(pid)


def _terminate_cloudflared_pid(pid: int, grace_s: float = 2.0) -> None:
    """Terminate the cloudflared process *pid* without touching the pidfile.

    Verifies the process identity (:func:`_looks_like_cloudflared`)
    before EVERY signal because *pid* may come from a stale pidfile or
    a process listing and could have been recycled for an unrelated
    process.  Sends SIGTERM, waits up to *grace_s* (polling every
    0.1 s), re-verifies, escalates to SIGKILL if still alive.  Used
    both for pidfile-recorded processes (via
    :func:`_terminate_declined_cloudflared`) and for stray tunnels
    found by :func:`_find_cloudflared_forwarding_to`, where unlinking
    the pidfile would wrongly discard the daemon's OWN tunnel record.

    A check and its signal are two steps, and a tunnel that ends in
    between frees its pid for a stranger (such a tunnel is no child
    of this process: nothing keeps its pid once it exits).  Where the
    kernel has pidfds (Linux) both signals therefore go through one
    opened before the first check: it names the process that was
    checked and no later holder of its pid.  On Windows a handle
    opened the same way (:func:`kiss.core.processes.pin_process`)
    keeps the pid from being reused.  Elsewhere (macOS, a kernel or
    sandbox without ``pidfd_open``) the bare pid is signalled right
    after its check, which shortens that window and does not close it.
    """
    pidfd = -1
    pidfd_open = getattr(os, "pidfd_open", None)
    if pidfd_open is not None:
        try:
            pidfd = pidfd_open(pid)
        except ProcessLookupError:
            return
        except OSError:
            logger.debug("pidfd_open(%d) failed; signalling the pid instead", pid, exc_info=True)
    pinned = pin_process(pid)
    try:
        if not _looks_like_cloudflared(pid):
            logger.info(
                "pid %d is not a cloudflared process (pid recycled); "
                "not signalling it",
                pid,
            )
            return
        try:
            _signal_cloudflared(pidfd, pid, signal.SIGTERM)
        except OSError:
            return
        for _ in range(int(grace_s / 0.1)):
            if not _is_pid_alive(pid):
                break
            time.sleep(0.1)
        if _is_pid_alive(pid) and _looks_like_cloudflared(pid):
            try:
                # Windows has no SIGKILL; ``os.kill`` there terminates the
                # process outright for any signal number.
                _signal_cloudflared(pidfd, pid, getattr(signal, "SIGKILL", signal.SIGTERM))
            except OSError:
                pass
    finally:
        if pidfd >= 0:
            os.close(pidfd)
        if pinned is not None:  # pragma: no cover — Windows-only
            unpin_process(pinned)


def _signal_cloudflared(pidfd: int, pid: int, sig: int) -> None:
    """Send *sig* through *pidfd*, or to the bare *pid* where there is none.

    Raises:
        OSError: The process is gone, or may not be signalled.
    """
    if pidfd >= 0 and sys.platform == "linux":
        signal.pidfd_send_signal(pidfd, sig)
    else:
        os.kill(pid, sig)


_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _find_cloudflared_forwarding_to(local_port: int) -> list[tuple[int, int]]:
    """Find every cloudflared of this user that forwards to *local_port*.

    The pidfile is the daemon's only link to its tunnel, and that link
    breaks in practice: the file is lost, or the daemon's home directory
    changes (a brand switch between ``~/.kiss`` and ``~/.s10s`` keeps a
    separate pidfile per home).  The tunnel itself keeps running — it was
    detached on purpose so its public URL survives restarts — and keeps
    relaying internet visitors to ``--url http://localhost:<port>``.
    This scan rediscovers such tunnels from the process table so the
    caller can adopt one (preserving its URL) or terminate the rest
    (no unmanaged public URL may reach this server).

    Only processes that look like a tunnel THIS daemon could have spawned
    (:meth:`RemoteAccessServer._spawn_cloudflared`) count: owned by the
    current user, executable basename ``cloudflared``, quick-tunnel
    argv (``tunnel ...`` without the named-tunnel ``run`` subcommand),
    ``--metrics 127.0.0.1:<port>`` (the probes connect to 127.0.0.1, so
    a tunnel exposing metrics elsewhere could never be monitored) and a
    ``--url`` whose host is loopback and whose port is *local_port*.  A
    user's own named tunnel or a tunnel to another machine's port is
    never matched, so it is neither adopted nor killed.

    Returns:
        ``(pid, metrics_port)`` pairs, in process-table order; empty on
        Windows (no ``ps``) or when ``ps`` fails.
    """
    if sys.platform == "win32":  # pragma: no cover — Windows only
        return []
    try:
        result = subprocess.run(
            ["ps", "-ww", "-eo", "pid=,uid=,args="],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=5,
        )
    except Exception:
        return []
    uid = str(os.getuid())
    found: list[tuple[int, int]] = []
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) < 4 or parts[1] != uid:
            continue
        if Path(parts[2]).name.lower() != "cloudflared":
            continue
        args = parts[3:]
        if args[0] != "tunnel" or "run" in args:
            continue
        try:
            metrics_port = _quick_tunnel_argv_ports(args, local_port)
        except ValueError:
            # Unparsable ``--metrics``/``--url`` value (not an int, bad
            # IPv6 literal, ...): not a tunnel this daemon spawned.
            continue
        if metrics_port is not None:
            found.append((int(parts[0]), metrics_port))
    return found


def _cloudflared_mismatch(pid: int, local_port: int, tunnel_token: str | None) -> str:
    """Say why the recorded cloudflared *pid* is not the tunnel this daemon is to run.

    Reads the process's argv (``ps``), which is the one
    :meth:`RemoteAccessServer._spawn_cloudflared` gave it: ``run
    --token TOKEN`` for a named tunnel, ``--url ORIGIN`` for a quick
    one.  With a *tunnel_token* the process must be the named tunnel
    of that token; without one, a quick tunnel whose ``--url`` port
    (parsed like :func:`_quick_tunnel_argv_ports`) is *local_port*.

    Args:
        pid: The process recorded in the pidfile.
        local_port: The port this daemon listens on.
        tunnel_token: The configured named-tunnel token; empty or
            ``None`` when a quick tunnel is wanted.

    Returns:
        The reason, worded for the log, or ``""`` when the process
        matches or cannot be told — no ``ps`` (Windows), an argv that
        does not parse, no loopback ``--url`` — so the caller adopts it
        as before.
    """
    if sys.platform == "win32":  # pragma: no cover — Windows only
        return ""
    try:
        result = subprocess.run(
            ["ps", "-ww", "-p", str(pid), "-o", "args="],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=5,
        )
    except Exception:
        return ""
    args = result.stdout.split()[1:]
    if not args or args[0] != "tunnel":
        return ""
    values = dict(zip(args, args[1:]))
    named = "run" in args
    if tunnel_token:
        if named and values.get("--token") == tunnel_token:
            return ""
        return "is not the configured named tunnel"
    if named:
        return "is a named tunnel and none is configured"
    try:
        target = urlsplit(values.get("--url", ""))
        origin = target.port if target.hostname in _LOOPBACK_HOSTS else None
    except ValueError:
        return ""
    if origin in (None, local_port):
        return ""
    return f"forwards to local port {origin}, not {local_port}"


def _quick_tunnel_argv_ports(args: list[str], local_port: int) -> int | None:
    """Return the ``--metrics`` port of a quick-tunnel argv aimed at *local_port*.

    *args* are the arguments after the ``cloudflared`` executable.
    Returns ``None`` when the metrics endpoint is not on 127.0.0.1 or
    the ``--url`` host is not loopback or its port is not *local_port*.
    Raises ``ValueError`` for values that do not parse at all.
    """
    metrics_port: int | None = None
    url_port: int | None = None
    for i, arg in enumerate(args[:-1]):
        if arg == "--metrics":
            host, _, port = args[i + 1].rpartition(":")
            if host == "127.0.0.1":
                metrics_port = int(port)
        elif arg == "--url":
            target = urlsplit(args[i + 1])
            if target.hostname in _LOOPBACK_HOSTS:
                url_port = target.port
    if metrics_port is None or url_port != local_port:
        return None
    return metrics_port


def _terminate_stray_cloudflared(local_port: int, keep_pid: int | None) -> None:
    """Terminate every cloudflared forwarding to *local_port* except *keep_pid*.

    Called once the daemon's own tunnel is settled (adopted or freshly
    spawned, *keep_pid*) or when no tunnel may exist at all
    (``keep_pid=None``, empty password).  Any other cloudflared aimed at
    this port is a leftover of an earlier daemon that lost its pidfile
    or ran from another home directory: nobody monitors it, yet its
    public URL still reaches this server.
    """
    for pid, metrics_port in _find_cloudflared_forwarding_to(local_port):
        if pid == keep_pid:
            continue
        logger.warning(
            "Terminating stray cloudflared pid=%d metrics_port=%d: it "
            "forwards to local port %d but is not this server's tunnel",
            pid, metrics_port, local_port,
        )
        _terminate_cloudflared_pid(pid)


def _terminate_orphan_cloudflared(
    local_port: int | None = None, reason: str = "no remote password is set",
) -> None:
    """Kill a previous kiss-web's surviving cloudflared, if any.

    Called at startup when the ``remote_password`` is EMPTY: a tunnel
    deliberately left alive by the previous instance (so its public
    URL survives restarts) would keep forwarding internet traffic to
    this server over loopback, where the empty password authenticates.
    With no password configured there must be no public tunnel at all,
    so instead of adopting the orphan it is terminated.  Called as well
    when another provider runs the tunnel (*reason* then says so in the
    log): that provider's client takes the orphan's place.

    The signalling (identity check before EVERY signal, SIGTERM,
    bounded wait, re-verified SIGKILL escalation, pidfile unlink) is
    delegated to :func:`_terminate_declined_cloudflared`, which exists
    for exactly this "recorded pid we must not adopt" situation; a
    pidfile naming a process that is already dead is just removed.  When
    *local_port* is given, cloudflared processes forwarding to it that
    the pidfile does not know about (lost pidfile, other home directory)
    are terminated as well — they expose this server just the same.
    """
    data = _load_cloudflared_pidfile()
    if data is not None:
        pid = int(data["pid"])
        if _is_pid_alive(pid):
            logger.warning(
                "%s; terminating the cloudflared "
                "tunnel (pid=%d) left by a previous kiss-web so its "
                "public URL stops reaching this server.", reason, pid,
            )
            # No ``ps`` here: ``_terminate_cloudflared_pid`` verifies the
            # identity itself (and logs a recycled pid) before signalling.
            _terminate_declined_cloudflared(pid)
        else:
            _unlink_cloudflared_pidfile(pid)
    if local_port is not None:
        _terminate_stray_cloudflared(local_port, None)


def _try_adopt_existing_cloudflared(
    local_port: int | None = None,
    tunnel_token: str | None = None,
) -> tuple[int, int, str] | None:
    """Look for a healthy cloudflared started by a previous kiss-web.

    Reads ``$KISS_HOME/cloudflared.pid``, verifies the pid is alive and
    the metrics ``/ready`` endpoint reports ``readyConnections > 0``,
    and re-discovers the public URL via the ``/quicktunnel`` endpoint
    (falling back to the URL recorded in the pidfile when the metrics
    endpoint doesn't expose one — e.g. named tunnels).  A recorded
    tunnel that is not the one this daemon is to run
    (:func:`_cloudflared_mismatch`) is declined and terminated
    instead: a quick tunnel to another port than *local_port* (the
    daemon's port changed; its public URL reaches nothing), or a
    tunnel of another kind or token than *tunnel_token* asks for (the
    configuration changed; adopted, the configured tunnel would never
    start).

    When the pidfile yields nothing (missing, malformed, dead pid, or a
    live process that had to be declined), *local_port* is given and a
    quick tunnel is wanted, the process table is scanned for a
    cloudflared that forwards to that port anyway
    (:func:`_find_cloudflared_forwarding_to`, quick tunnels only) — the
    tunnel of a daemon that lost its pidfile or ran from another home
    directory — and the first healthy one is adopted the same way.
    Without this the public URL rotated on every such restart while the
    old tunnel lived on unmanaged.

    A live cloudflared whose reachable metrics endpoint reports zero
    ready connections (mid-reconnect after a network switch or wake
    from sleep) is still adopted — *tentatively* — as long as its
    public URL is known: the watchdog's startup grace and
    unhealthy-tick budget then decide between recovery and
    replacement, exactly as they would have for the previous owner.
    Declining (and killing) such a tunnel here would rotate a
    recoverable public URL on every kiss-web restart that happens to
    land mid-reconnect.

    This is how the daemon preserves a single quick-tunnel URL across
    its own restarts: ``cloudflared`` is spawned in its own process
    group (``start_new_session=True``) so it survives ``kiss-web``'s
    SIGTERM and the installer's ``pkill kiss-web``, and — when
    ``kiss-web`` runs as a systemd service — in its own transient
    scope unit (see :func:`_cloudflared_launch_prefix`) so it also
    survives ``systemctl restart kiss-web``'s cgroup-wide kill.  The
    next ``kiss-web`` startup then adopts it here instead of spawning
    a fresh quick-tunnel with a new hostname.

    Returns:
        ``(pid, metrics_port, url)`` if adoption succeeded, else
        ``None`` (caller spawns a fresh cloudflared).
    """
    recorded_pid: int | None = None
    data = _load_cloudflared_pidfile()
    if data is not None:
        pid = int(data["pid"])
        metrics_port = data.get("metrics_port")
        if isinstance(metrics_port, int):
            recorded_pid = pid
            if not _is_pid_alive(pid):
                logger.info(
                    "cloudflared pidfile points to dead pid %d; ignoring",
                    pid,
                )
            elif local_port is not None and (
                mismatch := _cloudflared_mismatch(pid, local_port, tunnel_token)
            ):
                # The daemon's port or tunnel configuration changed
                # since the tunnel was spawned: the watchdog (which
                # checks readiness, not what the tunnel is) would keep
                # it forever.
                logger.info("cloudflared pid %d %s; not adopting", pid, mismatch)
                _terminate_declined_cloudflared(pid)
            else:
                adopted = _adopt_cloudflared_candidate(
                    pid, metrics_port, data.get("url"),
                )
                if adopted is not None:
                    return adopted
    if local_port is None or tunnel_token:
        return None
    for pid, metrics_port in _find_cloudflared_forwarding_to(local_port):
        if pid == recorded_pid:
            continue
        logger.info(
            "Found cloudflared pid=%d metrics_port=%d forwarding to local "
            "port %d that the pidfile does not record; trying to adopt it",
            pid, metrics_port, local_port,
        )
        adopted = _adopt_cloudflared_candidate(pid, metrics_port, None)
        if adopted is not None:
            return adopted
    return None


def _adopt_cloudflared_candidate(
    pid: int, metrics_port: int, saved_url: object,
) -> tuple[int, int, str] | None:
    """Probe one live cloudflared and adopt it or terminate it.

    Shared by the pidfile path and the process-table fallback of
    :func:`_try_adopt_existing_cloudflared`; see there for the
    adoption rules.  *saved_url* is the URL recorded in the pidfile
    (``None`` for a process found in the process table), used when the
    metrics endpoint exposes no ``/quicktunnel`` hostname.

    Returns:
        ``(pid, metrics_port, url)`` on adoption; ``None`` after the
        process was declined and terminated.
    """
    if not _looks_like_cloudflared(pid):
        # A stale record whose pid the OS recycled for an unrelated
        # process: whatever answers on the recorded metrics port is
        # some other tunnel's, not this process's, so a healthy reading
        # must not adopt it (A21-4).  Nothing is signalled (the helper
        # re-checks the identity); the stale record is unlinked.
        logger.info("pid %d is not a cloudflared process (pid recycled); not adopting", pid)
        _terminate_declined_cloudflared(pid)
        return None
    ready = _probe_tunnel_ready(metrics_port)
    if ready is not True:
        # Re-probe before declining: ``None`` (endpoint unreachable —
        # e.g. metrics socket still binding after wake) and ``False``
        # (HTTP 503 — "zero ready connections *right now*", which a
        # tunnel mid-reconnect reports briefly) are both potentially
        # transient.  Terminating on the first such reading would
        # needlessly rotate a recoverable quick-tunnel URL.
        for _ in range(4):
            time.sleep(0.5)
            ready = _probe_tunnel_ready(metrics_port)
            if ready is True:
                break
    url = _query_quicktunnel_hostname(metrics_port)
    if url is None and isinstance(saved_url, str) and saved_url.startswith("https://"):
        url = saved_url
    if ready is not True:
        if ready is False and url is not None and _looks_like_cloudflared(pid):
            # The metrics endpoint is REACHABLE but reports zero ready
            # edge connections — the canonical mid-reconnect signature
            # (network switch, wake from sleep).  The watchdog tolerates
            # exactly this state for ``_TUNNEL_STARTUP_GRACE`` plus a
            # full unhealthy-tick budget (minutes) before rotating the
            # URL, so the adoption path must not be stricter: killing a
            # recovering cloudflared here is what rotated the public URL
            # on every install-triggered kiss-web restart that landed
            # mid-reconnect.  Adopt it tentatively — the caller marks it
            # freshly started, and the watchdog's existing grace/tick
            # machinery rotates it only if it never recovers.
            logger.info(
                "cloudflared pid=%d metrics_port=%d reports zero ready "
                "connections (likely mid-reconnect); adopting "
                "tentatively with url=%s — the watchdog will replace it "
                "only if it never recovers",
                pid, metrics_port, url,
            )
            return pid, metrics_port, url
        if ready is None:
            reason = f"metrics port {metrics_port} is unreachable"
        elif url is None:
            reason = (
                f"metrics port {metrics_port} reports no ready "
                "connections and no URL is known"
            )
        else:
            reason = "the process no longer looks like cloudflared"
        logger.info(
            "cloudflared pid %d alive but %s; not adopting", pid, reason,
        )
        _terminate_declined_cloudflared(pid)
        return None
    if url is None:
        _terminate_declined_cloudflared(pid)
        return None
    logger.info(
        "Adopted existing cloudflared pid=%d metrics_port=%d url=%s",
        pid, metrics_port, url,
    )
    return pid, metrics_port, url


def _probe_tunnel_ready(metrics_port: int) -> bool | None:
    """Return tunnel readiness as a 3-valued result.

    Queries the ``cloudflared`` ``/ready`` metrics endpoint and parses
    the JSON ``readyConnections`` field.  Cloudflare's edge can
    deregister a quick-tunnel while the local ``cloudflared``
    subprocess is still alive (e.g. after the laptop sleeps for a long
    time, or when Cloudflare rotates a flaky quick-tunnel).  When that
    happens the subprocess keeps retrying ``register_connection`` and
    never reaches a ready state, so the public ``*.trycloudflare.com``
    hostname stops resolving (NXDOMAIN) but the watchdog's
    ``proc.poll()`` check still reports the tunnel as alive.  A zero
    ``readyConnections`` reading is the canonical signal for this
    "process alive but tunnel deregistered" failure mode.

    The previous version of this helper returned a plain ``bool`` and
    folded every error (connection refused, timeout, parse error,
    schema change) into ``False`` — which the watchdog then counted
    as "unhealthy" and used to force-restart cloudflared.  On a slow
    CPU after wake, during a post-sleep socket-rebind window, or just
    a momentary 127.0.0.1 loopback hiccup, this conflated "endpoint
    unreachable" with "tunnel deregistered" and was the single
    biggest source of spurious quick-tunnel URL rotation.  Returning
    ``None`` for "no information" lets callers skip the tick entirely
    instead of incrementing their unhealthy-streak counter.

    Args:
        metrics_port: The port on which ``cloudflared`` is serving its
            metrics HTTP endpoint (passed via ``--metrics``).

    Returns:
        ``True`` if the endpoint reports ``readyConnections > 0``.
        ``False`` if the endpoint *successfully* reports
        ``readyConnections == 0`` (confirmed deregistration).  Real
        ``cloudflared`` sends this as **HTTP 503** with a JSON body
        (``{"status":503,"readyConnections":0,...}``) — ``urlopen``
        raises :class:`urllib.error.HTTPError` for it, so the 503
        reply is parsed from the error object; a 503 whose body
        cannot be parsed still counts as ``False`` because a 503
        from ``/ready`` is by definition "not ready".
        ``None`` if the endpoint is unreachable, replies with a
        non-503 HTTP error, the response is not valid JSON, is not an
        object carrying ``readyConnections``, or the value is
        non-numeric — callers should treat this as "no information"
        and *not* count it toward an unhealthy streak.
    """
    not_ready_status = 503
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{metrics_port}/ready",
            headers={"User-Agent": "kiss-web"},
        )
        with urllib.request.urlopen(req, timeout=2) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        # cloudflared's /ready replies 503 (with a JSON body) while
        # the tunnel has zero ready edge connections — the canonical
        # "deregistered, public hostname is NXDOMAIN" signal.
        if exc.code != not_ready_status:
            return None
        try:
            data = json.loads(exc.read())
            return int(data.get("readyConnections", 0)) > 0
        except Exception:
            return False
    except Exception:
        return None
    try:
        # A 200 body without the field (or not an object) is no
        # confirmed zero: it must not count toward an unhealthy streak.
        return int(data["readyConnections"]) > 0
    except (KeyError, TypeError, ValueError):
        return None


def _stderr_reader_loop(
    stderr: Any,
    parse: Callable[[str], str | None],
    result: list[str | None],
    rate_limit_flag: list[bool] | None,
    url_found_event: threading.Event,
) -> None:
    """Read *stderr* lines, parse for a URL, and keep draining until EOF.

    Stores the discovered URL in ``result[0]``.  Top-level helper so
    :func:`_read_url_from_stderr` does not need a closure.

    The loop relies on ``iter(stderr.readline, "")`` so it terminates
    naturally when the subprocess closes its stderr (which happens on
    exit).  ``proc.poll()`` is intentionally **not** checked between
    reads: doing so introduces a race where the subprocess can finish
    writing all its output and exit before the reader has drained the
    pipe, causing the reader to bail out with stderr buffered data
    unread (and the URL therefore missed).

    **Critically**, the loop never returns while the subprocess is
    alive — neither after finding the URL nor after the caller's URL
    wait timed out.  It is the ONLY reader of the pipe for the whole
    life of the ``cloudflared`` process (the callers keep the process
    when the URL is discovered later through the metrics endpoint, or
    unconditionally for a named tunnel).  If the pipe buffer were to
    fill (~64 KiB), ``cloudflared`` would block on its next stderr
    write, which in Go deadlocks the whole process (the logging mutex
    prevents any goroutine from making progress); its metrics endpoint
    then stops answering too, so the watchdog can no longer even tell
    that the tunnel is unhealthy.  A stop-on-timeout early exit used
    to exist here and produced exactly that hang.

    The pipe is closed here, when the loop ends: at EOF, which a stop
    of the process brings about
    (:meth:`RemoteAccessServer._terminate_tunnel_proc`), or on an error
    of the loop, which then ends the process at its next write instead
    of leaving it to block on a pipe nobody reads.  No other thread
    could close it: a close waits for the read under way, for as long
    as anything holds the pipe's write end.

    Args:
        stderr: A line-buffered text-mode file-like object.
        parse: Callback invoked on each line; returns a URL string when
            recognised, otherwise ``None``.
        result: Single-element list used to communicate the URL back
            to the caller across the thread boundary.
        rate_limit_flag: Optional single-element list set to ``True``
            on the first stderr line matching
            :func:`_is_rate_limit_line`.  Lets callers distinguish a
            rate-limited tunnel start (HTTP 429 / Cloudflare error
            1015) from a generic failure so the watchdog can apply a
            much longer backoff.
        url_found_event: Event set when a URL is first
            discovered and again at EOF.  Signals
            :func:`_read_url_from_stderr` to return the URL
            immediately while this thread keeps draining, or to
            report the failure as soon as the process has exited
            instead of sitting out the whole URL timeout.
    """
    found = False
    with stderr:
        for line in iter(stderr.readline, ""):
            if (
                rate_limit_flag is not None
                and not rate_limit_flag[0]
                and _is_rate_limit_line(line)
            ):
                rate_limit_flag[0] = True
            if not found:
                url = parse(line)
                if url is not None:
                    result[0] = url
                    found = True
                    url_found_event.set()
    # EOF: the process closed its stderr, i.e. it exited.  Every line
    # has been consumed, so ``result`` and ``rate_limit_flag`` are final.
    url_found_event.set()


def _read_url_from_stderr(
    proc: subprocess.Popen[str],
    parse: Callable[[str], str | None],
    timeout: float = 30.0,
    rate_limit_flag: list[bool] | None = None,
) -> str | None:
    """Read *proc*'s stderr until *parse* finds a URL or *timeout* elapses.

    The reader runs in a daemon thread so this call is bounded even
    when ``cloudflared`` keeps streaming non-matching log lines after
    startup.  The thread itself is NOT bounded by *timeout*: it keeps
    draining the pipe until EOF, i.e. until *proc* exits (see
    :func:`_stderr_reader_loop` for why a live ``cloudflared`` must
    never be left without a stderr reader).  One drain thread per live
    tunnel process is therefore expected; it ends with the process.

    Args:
        proc: A subprocess started with ``stderr=subprocess.PIPE`` and
            ``text=True``.
        parse: Per-line URL extractor; returns the URL string or
            ``None``.
        timeout: Maximum seconds to wait before giving up.
        rate_limit_flag: Optional single-element list forwarded to
            :func:`_stderr_reader_loop`; set to ``True`` if any
            consumed stderr line matches a Cloudflare rate-limit
            indicator (HTTP 429 / error 1015).  Lets the caller
            apply a different backoff for rate-limited failures.

    Returns:
        The first URL returned by *parse*, or ``None`` if *proc* exits
        or the timeout elapses without a match.
    """
    stderr = proc.stderr
    assert stderr is not None
    result: list[str | None] = [None]
    url_found_event = threading.Event()
    reader = threading.Thread(
        target=_stderr_reader_loop,
        args=(stderr, parse, result, rate_limit_flag, url_found_event),
        name=f"cloudflared-stderr-drain-{proc.pid}",
        daemon=True,
    )
    try:
        reader.start()
    except Exception:
        # No drain thread (``RuntimeError: can't start new thread``
        # under thread exhaustion): a live *proc* would block on its
        # first full stderr pipe — for cloudflared a whole-process
        # deadlock.  Kill and reap it before reporting the failure so
        # the caller never keeps a reader-less process.
        proc.kill()
        proc.wait()
        stderr.close()
        raise
    url_found_event.wait(timeout=timeout)
    return result[0]


def _parse_quick_tunnel_url(line: str) -> str | None:
    """Return the ``*.trycloudflare.com`` URL from a quick-tunnel log line.

    Skips ``api.trycloudflare.com`` (Cloudflare's API endpoint, which
    cloudflared logs before the real tunnel URL).
    """
    match = re.search(
        r"(https://(?!api\.)[^\s]+\.trycloudflare\.com)", line,
    )
    return match.group(1) if match else None


_NON_TUNNEL_LOG_HOSTS = frozenset({
    "developers.cloudflare.com",
    "github.com",
    "www.cloudflare.com",
    "cloudflare.com",
})


def _parse_named_tunnel_url(line: str, configured_url: str | None) -> str | None:
    """Return the public URL of a named tunnel from a log *line*.

    Returns any non-local ``https?://…`` hostname directly, except
    known documentation/banner hosts (:data:`_NON_TUNNEL_LOG_HOSTS`)
    that cloudflared prints in update notices and doc links — those
    must never be published as the tunnel URL.  When a
    "Registered tunnel connection"/"Connection registered" line
    appears, returns *configured_url* (or a sentinel string when no
    URL was pre-configured).  Returns ``None`` on lines that do not
    match either pattern.
    """
    match = re.search(r"https?://([^\s/]+)", line)
    if match:
        host = match.group(1)
        if (
            "localhost" not in host
            and "127.0.0.1" not in host
            and host not in _NON_TUNNEL_LOG_HOSTS
        ):
            return f"https://{host}"
    if (
        "Registered tunnel connection" in line
        or "Connection registered" in line
    ):
        return configured_url or (
            "(named tunnel running — URL configured in Cloudflare "
            "dashboard)"
        )
    return None


async def _wait_for_remote_password(timeout: float = 30.0) -> str:
    """Wait up to *timeout* seconds for ``remote_password`` to appear.

    Polls ``$KISS_HOME/config.json`` every 500 ms.  This eliminates the
    boot-time race where ``kiss-web`` is (re)started *before* the
    installer or the settings page has written the password to disk:
    instead of refusing to start the tunnel and exiting (which causes
    ``launchd`` to respawn the daemon and mint a brand-new
    ``*.trycloudflare.com`` URL), the daemon waits patiently for the
    password to arrive.

    The wait runs on the event loop (each config read in a worker
    thread), so cancelling the caller -- a SIGTERM or Ctrl-C during
    startup -- ends it at once.  A wait inside one worker thread kept
    the daemon alive for the rest of the timeout, because
    ``asyncio.run`` joins its executor threads before it returns.

    Args:
        timeout: Maximum seconds to wait for a non-empty password.

    Returns:
        The non-empty ``remote_password`` value, or ``""`` if the
        timeout elapses without one appearing.
    """
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        config = await asyncio.to_thread(load_config)
        pw = str(config.get("remote_password", "") or "")
        if pw:
            return pw
        if time.monotonic() >= deadline:
            return ""
        await asyncio.sleep(0.5)


def _save_url_file(
    url_file: Path, local_url: str, tunnel_url: str | None = None,
    loopback_url: str | None = None, lan_urls: list[str] | None = None,
    local_ca: bool = False, direct_url: str | None = None,
) -> None:
    """Write the active server URLs to ``url_file``.

    Creates the parent directory if needed.  The default file location
    is ``$KISS_HOME/remote-url.json``, which is read by ``kiss-web --url``
    so users can discover the remote URL without digging through log
    files.  Tests inject a temporary path to avoid touching the live
    file the ``kiss-web`` daemon maintains.

    Args:
        url_file: Path to the JSON file to write.
        local_url: The local ``http://localhost:PORT`` URL.
        tunnel_url: The tunnel's public URL, or None.
        loopback_url: The ``http://127.0.0.1:PORT`` URL, or None.
        lan_urls: ``https://<lan-ip>:PORT`` URLs for the host's
            routable LAN addresses, or None.
        local_ca: True when the daemon serves the auto-generated,
            locally-signed certificate, so the ``/ca.crt`` download and
            ``kiss-web --trust-ca`` apply (the chat page shows the
            trust hint only then).
        direct_url: The ``https://<address>:PORT`` URL another
            machine's link dials this daemon at when it has no tunnel
            (:func:`kiss.agents.sorcar.machines.own_address`), or None.
    """
    data: dict[str, object] = {"local": local_url}
    if tunnel_url:
        data["tunnel"] = tunnel_url
    if loopback_url:
        data["loopback"] = loopback_url
    if lan_urls:
        data["lan"] = list(lan_urls)
    if local_ca:
        data["localCa"] = True
    if direct_url:
        data["direct"] = direct_url
    atomic_write_text(url_file, json.dumps(data, indent=2) + "\n", create_mode=0o666)


def _remove_url_file(url_file: Path) -> None:
    """Delete ``url_file`` if it exists."""
    try:
        url_file.unlink(missing_ok=True)
    except OSError:
        pass


def _url_file_lock_path(url_file: Path) -> Path:
    """The lock file serialising publication and removal of *url_file* across daemons."""
    return url_file.with_name(f".{url_file.name}.lock")


def _read_url_from_file(url_file: Path) -> str | None:
    """Read the active remote URL from ``url_file``: the tunnel's, else the local one.

    Synchronous helper invoked from
    :meth:`RemoteAccessServer._send_welcome_info` via
    ``run_in_executor`` so the disk read does not block the asyncio
    event loop.  Returns ``None`` on missing file, parse error, or
    empty content.
    """
    urls = read_remote_urls(url_file)
    return urls.get("tunnel") or urls.get("local") or None


def _get_machine_topic() -> str:
    """Return a deterministic ntfy.sh topic derived from machine identity.

    Combines the hostname and MAC address into a SHA-256 hash so the
    topic stays the same across process restarts on the same machine
    but is not guessable by outsiders.  When ``KISS_HOME`` is not the
    default ``~/.kiss``, the home path is mixed into the hash as well:
    processes running against an isolated home (tests, secondary smoke
    servers) can then never compute — and thus never pollute — the
    production daemon's discovery topic, while every existing
    default-home install keeps its topic byte-identical.

    The stored topic is read directly (an ``OSError`` — e.g. the file
    vanishing between an existence check and the read — falls through
    to recomputation instead of propagating) and persisted atomically
    via a pid-unique temp file + ``Path.replace`` so a concurrent
    reader in a sibling process can never observe a torn write.
    Persistence failures are non-fatal: the topic is deterministic,
    so the freshly computed value is returned regardless.

    Returns:
        A hex string suitable for use as an ntfy.sh topic name.
    """
    kiss_home_path = machine_home()
    topic_file = kiss_home_path / "ntfy_topic"
    try:
        stored = topic_file.read_text(encoding="utf-8").strip()
    except OSError:
        stored = ""
    if stored:
        return stored
    # Only the literal stock ``~/.kiss`` keeps the historical unsalted topic
    # (phones subscribed before this code existed); any other home — a
    # custom KISS_HOME or a white-label brand's directory — is salted with
    # its path, so two installs on one machine never share a topic.
    default_home = Path.home() / ".kiss"
    if kiss_home_path.expanduser().resolve() == default_home.resolve():
        identity = f"{platform.node()}:{uuid.getnode()}"
    else:
        identity = f"{platform.node()}:{uuid.getnode()}:{kiss_home_path}"
    topic = "kiss-" + hashlib.sha256(identity.encode()).hexdigest()[:32]
    try:
        atomic_write_text(topic_file, topic + "\n", create_mode=0o666)
    except OSError:
        logger.debug("Failed to persist ntfy topic", exc_info=True)
    return topic


_NTFY_BASE_URL = "https://ntfy.sh"


def _get_ntfy_url(base_url: str = _NTFY_BASE_URL) -> str:
    """Return the ``{base_url}/{topic}`` URL for this machine.

    Returns an empty string if the topic cannot be determined.
    """
    try:
        topic = _get_machine_topic()
        if topic:
            return f"{base_url}/{topic}"
    except Exception:
        logger.debug("Failed to build ntfy URL", exc_info=True)
    return ""

# A same-URL ntfy message younger than this many seconds suppresses a
# repost (anti-spam for watchdog restarts and named-tunnel
# re-registrations).  An *older* same-URL message is reposted anyway so
# a daemon restart bumps the URL back to the top of the subscriber's
# feed and restarts ntfy.sh's 12h message-cache clock.
_NTFY_REPOST_MAX_AGE = 3600.0


def _fetch_last_ntfy_message(
    topic: str, base_url: str = _NTFY_BASE_URL,
) -> tuple[str, float] | None:
    """Return the most recent message posted to ``{base_url}/{topic}``.

    Queries ntfy.sh's poll endpoint (``/{topic}/json?poll=1``) which
    returns cached messages (default retention 12h) as newline-
    delimited JSON.  Only entries with ``event == "message"`` are
    considered; the last one wins because the server returns events
    in chronological order.

    Args:
        topic: ntfy.sh topic name (without leading slash).
        base_url: Override the ntfy server URL (used by tests).

    Returns:
        A ``(message, time)`` tuple for the most recent cached
        message, where ``time`` is the message's publish time in epoch
        seconds (``0.0`` when the server omits or mangles the field),
        or ``None`` if the topic has no cached messages or the request
        fails.
    """
    try:
        req = urllib.request.Request(
            f"{base_url}/{topic}/json?poll=1",
            headers={"User-Agent": "kiss-web"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except Exception:
        logger.debug("Failed to fetch last ntfy message", exc_info=True)
        return None
    last: tuple[str, float] | None = None
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("event") != "message":
            continue
        msg = obj.get("message")
        if isinstance(msg, str):
            raw_time = obj.get("time")
            posted_at = (
                float(raw_time)
                if isinstance(raw_time, (int, float)) else 0.0
            )
            last = (msg, posted_at)
    return last


def _ntfy_message(url: str) -> str:
    """Return the ntfy.sh message body for *url*: ``<url> (<machine name>)``.

    The machine name is ``platform.node()``, the same host name the
    remote page title and the task settings report, so a user who
    subscribes to several KISS machines can tell the posts apart.
    The bare URL is returned when the host name is unknown.
    """
    node = platform.node().strip()
    return f"{url} ({node})" if node else url


def _post_url_to_message_board(
    url: str, base_url: str = _NTFY_BASE_URL, withdrawn: Callable[[], bool] | None = None,
) -> bool:
    """Post the active Cloudflare URL to ntfy.sh as a private message.

    Uses the machine-stable topic from :func:`_get_machine_topic` so
    the URL can be retrieved by subscribing to the same topic.  The
    message body is :func:`_ntfy_message` (the URL followed by the
    machine name) and the title indicates it is a KISS Sorcar remote
    URL update.  Before posting, the most recent cached message on
    the topic is fetched via :func:`_fetch_last_ntfy_message`; if it
    already matches the new body *and* is younger than
    :data:`_NTFY_REPOST_MAX_AGE`, the post is skipped so subscribers
    are not woken up by duplicate notifications when a watchdog
    restart or named-tunnel re-registration produces the same public
    hostname.  An older same-URL message no longer suppresses the
    post: reposting bumps the URL back to the top of the subscriber's
    ntfy feed after a daemon restart and restarts ntfy.sh's 12h
    message-cache clock.  Failures are logged but never raised.

    Args:
        url: The ``https://`` URL to publish.
        base_url: Override the ntfy server URL (used by tests).
        withdrawn: Asked once the topic's last message is known, in
            the step that posts: whether *url* is to be told no more
            (its tunnel is being replaced).  It is not posted then.

    Returns:
        False when the publication failed (worth another try); True
        when the topic has the URL or the URL is one never posted.
    """
    if not url or url.startswith(("https://localhost", "http://localhost")):
        return True
    try:
        topic = _get_machine_topic()
        message = _ntfy_message(url)
        last = _fetch_last_ntfy_message(topic, base_url=base_url)
        if last is not None and last[0].strip() == message:
            age = time.time() - last[1]
            if age < _NTFY_REPOST_MAX_AGE:
                logger.info(
                    "Skipping ntfy.sh post for %s; last message on "
                    "topic %s already has the same URL "
                    "(posted %.0fs ago)", url, topic, age,
                )
                return True
            logger.info(
                "Reposting %s to ntfy.sh topic %s; last same-URL "
                "message is stale (posted %.0fs ago)", url, topic, age,
            )
        if withdrawn is not None and withdrawn():
            return True
        req = urllib.request.Request(
            f"{base_url}/{topic}",
            data=message.encode("utf-8"),
            method="POST",
            headers={
                "Title": f"{PRODUCT_NAME} Remote URL",
                "Tags": "link,kiss-sorcar",
                "Click": url,
                "User-Agent": "kiss-web",
            },
        )
        with urllib.request.urlopen(req, timeout=10):
            pass
        logger.info("Posted remote URL to ntfy.sh/%s", topic)
        return True
    except Exception:
        logger.debug("Failed to post URL to ntfy.sh", exc_info=True)
        return False


def _post_login_to_message_board(
    notice: str, base_url: str = _NTFY_BASE_URL,
) -> None:
    """Post *notice*: the tunnel waits for its user to log in.

    The ntfy topic is a notification channel, not an authenticated one:
    whoever reads it could act on a login code or an approval link
    before the user does.  So *notice* carries neither and says where
    on this machine to find them (:attr:`TunnelBackend.notify`).
    Failures are logged but never raised.

    Args:
        notice: What the subscribers of this machine's topic are told.
        base_url: Override the ntfy server URL (used by tests).
    """
    try:
        topic = _get_machine_topic()
        req = urllib.request.Request(
            f"{base_url}/{topic}",
            data=_ntfy_message(notice).encode("utf-8"),
            method="POST",
            headers={
                "Title": f"{PRODUCT_NAME} tunnel login",
                "Tags": "key,kiss-sorcar",
                "User-Agent": "kiss-web",
            },
        )
        with urllib.request.urlopen(req, timeout=10):
            pass
        logger.info("Posted the tunnel login notice to ntfy.sh/%s", topic)
    except Exception:
        logger.debug("Failed to post the tunnel login notice to ntfy.sh", exc_info=True)


def _describe_port_listeners(port: int) -> str:
    """Name the other processes listening on TCP *port*, via ``lsof``.

    Returns e.g. ``"Code Helper (Plugin)[90174]"`` (several are
    comma-separated); the calling process is left out.  Empty when
    ``lsof`` is unavailable or reports nothing.
    """
    try:
        proc = subprocess.run(
            ["lsof", "-nP", "+c", "0", "-Fpc", f"-iTCP:{port}", "-sTCP:LISTEN"],
            capture_output=True, text=True, timeout=5, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    names: list[str] = []
    pid = ""
    for line in proc.stdout.splitlines():
        if line.startswith("p"):
            pid = line[1:]
        elif line.startswith("c") and pid != str(os.getpid()):
            names.append(f"{line[1:]}[{pid}]")
    return ", ".join(names)


# The longest :func:`_get_local_ips` waits for the lookup of the host's
# own name; see :class:`_HostnameLookup`.
_HOSTNAME_LOOKUP_SECONDS = 2.0


class _HostnameLookup:
    """Resolve the host's own name on a thread of its own, one lookup at a time.

    ``getaddrinfo`` takes no timeout and cannot be interrupted: called
    inline, a resolver that never answers kept the daemon's start
    (before any listener was bound) and every watchdog tick for good.
    So the lookup runs in a daemon thread and a caller waits for it
    :data:`_HOSTNAME_LOOKUP_SECONDS` at most, then takes the addresses
    of the latest lookup that finished: a slow answer is used by the
    next caller instead of being lost, and a resolver that stalls for
    a while does not look like an address change to the watchdog.  A
    lookup still running is waited for rather than doubled, so a dead
    resolver holds one thread, not one per tick.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._ips: frozenset[str] = frozenset()

    def _resolve(self) -> None:
        """Thread body: record the IPv4 addresses of the host's name (none on failure)."""
        try:
            self._ips = frozenset(
                str(info[4][0])
                for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
            )
        except Exception:
            self._ips = frozenset()

    def ips(self) -> frozenset[str]:
        """Return the host name's IPv4 addresses, as of the latest finished lookup."""
        with self._lock:
            lookup = self._thread
            if lookup is None or not lookup.is_alive():
                lookup = threading.Thread(
                    target=self._resolve, name="hostname-lookup", daemon=True,
                )
                try:
                    # Its answer is everybody's: started for nobody, whoever asks.
                    with user_context.use(None):
                        lookup.start()
                except RuntimeError:
                    # No thread to be had: as with a resolver that stalls, the
                    # latest answer stands and the next caller tries again.
                    logger.debug("Could not start the host name lookup", exc_info=True)
                    return self._ips
                self._thread = lookup
        lookup.join(_HOSTNAME_LOOKUP_SECONDS)
        return self._ips


_HOSTNAME_LOOKUP = _HostnameLookup()


def _get_local_ips() -> frozenset[str]:
    """Return the current routable IPv4 addresses of the host machine.

    Uses :func:`~kiss.core.utils.default_route_ip` (a UDP connect to
    ``8.8.8.8``; no packet is actually sent) to discover the
    default-route IP, plus the addresses the hostname resolves to
    (:class:`_HostnameLookup`, a bounded wait).  The raw discovery is
    then filtered to drop addresses that should never trigger a
    server restart:

    *   ``127.0.0.0/8`` loopback — never a useful LAN address.
    *   ``169.254.0.0/16`` link-local — auto-assigned when DHCP fails
        or while an interface is still negotiating.  These addresses
        come and go during boot, sleep/wake, captive portals and
        VPN flaps, which used to surface as spurious "IP changed"
        events from :meth:`RemoteAccessServer._watchdog`.

    Returns:
        A frozen set of routable IPv4 address strings (e.g.
        ``frozenset({"192.168.1.42"})``).  Returns an empty set when
        discovery failed or all discovered addresses were filtered.
    """
    ips = set(_HOSTNAME_LOOKUP.ips())
    route_ip = default_route_ip()
    if route_ip is not None:
        ips.add(route_ip)
    return frozenset(
        addr for addr in ips
        if not addr.startswith(("127.", "169.254."))
    )


def _trust_local_ca() -> None:
    """``kiss-web --trust-ca``: trust the local CA in this user's browsers.

    Creates the CA first when no daemon has run yet, then installs
    ``$KISS_HOME/tls/ca.pem`` into every trust store found
    (:func:`kiss.server.tls_trust.trust_local_ca`) and prints one line
    per store plus the phone instructions.
    """
    from kiss.server.tls_trust import trust_local_ca

    _refresh_local_tls_pair(_get_local_ips())
    for line in trust_local_ca(_tls_dir() / tls_certs.CA_CERT_FILE):
        print(line)


def _print_url() -> None:
    """Print the active remote URL from ``$KISS_HOME/remote-url.json``.

    Prints the tunnel URL if available, otherwise the local URL.
    Exits with code 1 if the server is not running or the file is
    missing.
    """
    url = _read_url_from_file(remote_url_file())
    if url:
        print(url)
    else:
        print(f"{PRODUCT_NAME} web server is not running.", file=sys.stderr)
        sys.exit(1)


def _snapshot_active_tabs() -> list[str]:
    """Return ``"<tabId>(task=<task_id>)"`` strings for active tasks.

    Snapshots the agent-state registry under its lock before iterating
    so a concurrent worker thread mutating it cannot race the iterator.
    Never call it from a signal handler: the handler's thread may hold
    a lock the registry-lock holder is waiting for (see
    :meth:`RemoteAccessServer._handle_shutdown_signal`).  Falls back to
    a best-effort unlocked snapshot if the lock itself is unusable
    (e.g. during interpreter shutdown), and skips malformed entries
    rather than propagating, so callers — the update barrier and the
    ``activeTasksQuery`` handler — always get a usable (possibly
    partial) report.

    Liveness is :meth:`AgentState.busy`, not ``is_task_active`` alone:
    a worker that ``_cmd_run`` has started but that has not yet raised
    the flag owns a real task, and answering ``count: 0`` for it lets
    the installer (``scripts/check-kiss-web-active-tasks.py``) SIGTERM
    the daemon on top of a just-launched run (F08-2).
    """
    try:
        states = agent_state.snapshot()
    except Exception:
        try:
            states = list(agent_state.agent_states.values())
        except Exception:
            logger.debug(
                "unlocked registry snapshot failed", exc_info=True,
            )
            states = []
    active_tabs: list[str] = []
    for state in states:
        try:
            if state.busy():
                active_tabs.append(f"{state.tab_id}(task={state.task_id})")
        except Exception:
            logger.debug(
                "skipping malformed entry in active-task snapshot",
                exc_info=True,
            )
    return active_tabs


def _persist_shutdown_results(task_ids: set[str]) -> None:
    """Mark the history rows of the swept tasks as interrupted (best effort).

    Body of the thread :func:`_start_shutdown_persistence` starts.
    """
    try:
        _shutdown_persist_in_flight_results(task_ids)
    except Exception:  # noqa: BLE001 — best-effort, must not block shutdown
        logger.debug("Pre-emptive shutdown persistence failed", exc_info=True)


def _start_shutdown_persistence(task_ids: set[str]) -> threading.Thread | None:
    """Start the thread that marks the swept tasks' history rows as interrupted.

    The rewrite waits for the history write lock (no bound) and, behind
    another writer, for SQLite's busy timeout.  On a thread of its own,
    which :meth:`RemoteAccessServer._stop_active_agent_tasks` joins
    within its deadline, it cannot keep the shutdown behind a stuck
    history writer; the sweep therefore never makes the rewrite itself.

    Args:
        task_ids: Row ids of the swept tasks.

    Returns:
        The started thread, or ``None`` when no thread can start.
    """
    persist = threading.Thread(
        target=_persist_shutdown_results,
        args=(task_ids,),
        name="shutdown-persist",
        daemon=True,
    )
    try:
        persist.start()
    except RuntimeError:
        logger.exception("Shutdown: could not start the persistence thread")
        return None
    return persist


def _shutdown_worker_unstarted(
    swept: tuple[str, Any, threading.Event | None, threading.Thread],
) -> bool:
    """Sort key of the graceful-shutdown sweep: the workers already running go first.

    Evaluated under ``agent_state.STATE_LOCK``, which ``_cmd_run``
    holds across ``thread.start()``: there ``ident`` is ``None``
    exactly for a worker that has not started, and one the sweep
    flagged never starts afterwards.

    Args:
        swept: A task of the sweep: its id, state, stop event and
            worker thread.

    Returns:
        ``True`` for a worker ``_cmd_run`` registered and has not started.
    """
    return swept[3].ident is None


def _admitted_by_locked(state: agent_state.AgentState) -> object | None:
    """Under ``agent_state.STATE_LOCK``: the label of the agent server whose run *state* is.

    The ``_admission`` of the server that admitted it or, for a
    sub-agent's run (the run of no command, registered by its
    printer), of the one that admitted the nearest ancestor a server
    did.

    Returns:
        That label, or ``None`` for a run no server admitted.
    """
    while state.admitted_by is None:
        parent = agent_state.agent_states.get(state.parent_task_id or "")
        if parent is None:
            break
        state = parent
    return state.admitted_by


def _merge_claimed_by_locked(state: agent_state.AgentState) -> object | None:
    """Under ``agent_state.STATE_LOCK``: the label of the agent server that holds *state*'s merge.

    The server that was asked for the merge, the discard or the tab
    disposal (``AgentState.merge_server``), which need not be the one
    that admitted the run: a page's action goes to the server the page
    is connected to.  The claim of a run's own thread, its merge at the
    end of the run, is that of the server that admitted the run
    (:func:`_admitted_by_locked`).

    Returns:
        That label, or ``None`` for the claim of a run no server admitted.
    """
    claim = state.merge_server
    if claim is not None and claim[0] is state.merge_thread:
        return claim[1]
    return _admitted_by_locked(state)


def _shutdown_state_owns_thread(state: Any, thread: threading.Thread) -> bool:
    """True while the swept *state* still owns its unstarted *thread*.

    Ownership guard for the graceful-shutdown sweep's pre-start wait
    (:func:`kiss.server.task_runner.wait_for_thread_start`), evaluated
    under ``agent_state.STATE_LOCK``.  Unlike the Stop watchdog's
    :func:`~kiss.server.task_runner._state_owns_thread` it must NOT
    treat an acknowledged stop as lost ownership: ``_cmd_run``'s
    pre-cancel path acknowledges the stop first and only then clears
    ``state.task_thread``, and the sweep may only stop waiting once
    the thread can no longer be started (audit0903 F1).

    Args:
        state: The :class:`~kiss.server.agent_state.AgentState`
            selected by the sweep.
        thread: The worker thread captured with it.

    Returns:
        ``True`` while ``state.task_thread`` is still *thread*.
    """
    return state.task_thread is thread


def _rss_mb() -> float:
    """Return this process's peak RSS in megabytes, or ``-1.0`` on failure.

    ``ru_maxrss`` is reported in bytes on macOS and in kilobytes on
    Linux; both are normalised to MB.
    """
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024
    except Exception:
        return -1.0


def _raise_open_file_limit() -> None:
    """Raise the soft ``RLIMIT_NOFILE`` toward the hard limit.

    macOS defaults the soft limit to 256 open files, which a
    long-running kiss-web daemon (websocket connections, agent
    subprocesses, log and trajectory files) exhausts under load,
    surfacing as ``OSError: [Errno 24] Too many open files`` when e.g.
    saving a trajectory YAML.  Raising the soft limit up to the hard
    limit needs no privileges.  macOS rejects soft values above
    ``kern.maxfilesperproc`` (and ``RLIM_INFINITY``) with
    ``ValueError``, so descending candidates are tried until one
    sticks.  Child agent subprocesses inherit the raised limit.
    """
    try:
        import resource
    except ImportError:  # pragma: no cover — non-POSIX platform
        return
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (ValueError, OSError):  # pragma: no cover
        return
    for target in (1048576, 262144, 65536, 10240, 4096, 1024):
        if target <= soft:
            break
        if hard != resource.RLIM_INFINITY and target > hard:
            continue
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
            logger.info(
                "Raised RLIMIT_NOFILE soft limit from %d to %d", soft, target
            )
            break
        except (ValueError, OSError):
            continue


_SWITCH_INTERVAL = 0.001 if sys.platform == "win32" else 0.0005
"""The interpreter's thread switch interval while the daemon serves, in seconds.

CPython's own is 5 ms.  The event loop's thread gives the GIL up at
every system call (each ``send`` to a socket) and may get it back only
after the agent threads that want it have had turns of this length:
with twenty busy agent threads that is 100 ms for one ``send`` when
each has one turn, and nothing limits a thread to one.  The loop
then falls minutes behind what it has to send, the keepalive
pings of its sockets and the pings of other machines time out, and
this machine is shown there as unreachable although it is up (demo2
and ksen-vm-80 on 2026-12-21).

Measured on 2026-12-22 with 18 busy agent threads on idle machines of
4, 10 and 80 cores: at 5 ms the median ping took 10.7 s, 0.27 s and
1.2 s; at 0.5 ms 0.15 s, 0.07 s and 0.06 s, with as many model calls
a second on 10 and 80 cores and a sixth fewer on 4.  Shorter is not
better: every thread that waits for the GIL wakes once an interval,
which at 0.1 ms cost a whole core of system time and, on 4 cores,
brought pings of 17 s back.  Windows waits for the GIL in whole
milliseconds, and an interval below one makes every waiting thread
spin: 1 ms is the least there.

The transport benchmark (``scripts/transport_bench``) measured the
same from a page's side: beside one computing thread a frame is
written up to 5 ms late at the interpreter's own interval and a
request sent during a flood of events is answered seconds later, and
at half a millisecond the computing thread loses nothing measurable.
"""


def _shorten_switch_interval() -> None:
    """Let a waiting thread have the interpreter after :data:`_SWITCH_INTERVAL`.

    For a server that is awaited (:meth:`RemoteAccessServer.start_async`:
    a test's, the transport benchmark's), whose process keeps the
    interval.  The blocking :meth:`RemoteAccessServer.start` sets the
    interval itself and gives back the one it found when it ends.  An
    interval somebody already set shorter is left as it is.
    """
    if sys.getswitchinterval() > _SWITCH_INTERVAL:
        sys.setswitchinterval(_SWITCH_INTERVAL)


def _tls_lock_path() -> Path:
    """Return the lock file serialising sibling daemons' access to :func:`_tls_dir`.

    Held through :func:`kiss.core.file_lock.exclusive_file_lock` with
    :data:`kiss.core.tls_certs.TLS_LOCK_TIMEOUT_S`: the bounded wait
    polls the non-blocking lock, since a blocking ``flock`` offloaded to
    the executor cannot be interrupted by cancelling its coroutine, and
    a sibling that wedged while holding the lock would otherwise stall
    startup forever.
    """
    return _tls_dir() / tls_certs.TLS_LOCK_FILE


def _load_local_tls_pair(ctx: ssl.SSLContext, lan_ips: Iterable[str]) -> None:
    """Under the TLS lock, (re)issue the auto-generated pair for *lan_ips* and load it into *ctx*.

    Serialises sibling daemons with an exclusive file lock held from the
    check through ``load_cert_chain``: the check-then-generate sequence
    and the pair publication are not atomic, so two concurrent processes
    could otherwise publish (or load) a mismatched cert/key pair (F4-10).
    The lock is bounded like every other sidecar lock in this module: a
    blocking ``LOCK_EX`` behind a wedged sibling would stall startup
    forever, and cancelling the ``to_thread`` caller cannot interrupt
    the executor syscall.

    Self-heals a pair that OpenSSL rejects (a daemon that died between
    writing the key and the certificate leaves a mismatched pair every
    future load would refuse, F4-10 residual): the server certificate
    is re-issued under the same lock and loaded again.

    Args:
        ctx: The server context to load; must not be serving yet (see
            :meth:`RemoteAccessServer._refresh_tls_cert` for a live one).
        lan_ips: The host's current LAN IP addresses; each must be in
            the certificate's SAN or the ``https://<lan-ip>:PORT`` URL
            fails hostname verification even on a browser that trusts
            the local CA.
    """
    tls_dir = _tls_dir()
    with _tls_pair_locked(lan_ips) as (cert_path, key_path):
        try:
            ctx.load_cert_chain(str(cert_path), str(key_path))
        except ssl.SSLError:
            logger.warning(
                "Auto-generated TLS cert/key pair in %s is mismatched or "
                "corrupt; re-issuing", tls_dir,
            )
            key_path.unlink(missing_ok=True)
            cert_path, key_path = tls_certs.ensure_local_tls_pair(tls_dir, lan_ips)
            ctx.load_cert_chain(str(cert_path), str(key_path))


@contextlib.contextmanager
def _tls_pair_locked(lan_ips: Iterable[str]) -> Iterator[tuple[Path, Path]]:
    """Hold the TLS lock and yield the ``(cert_path, key_path)`` of the (re)issued pair.

    The lock stays held for the body so a sibling daemon cannot replace
    the pair between its issue and the caller's read or load of it.

    Args:
        lan_ips: See :func:`_load_local_tls_pair`.
    """
    with exclusive_file_lock(_tls_lock_path(), timeout=tls_certs.TLS_LOCK_TIMEOUT_S):
        yield tls_certs.ensure_local_tls_pair(_tls_dir(), lan_ips)


def _refresh_local_tls_pair(lan_ips: Iterable[str]) -> bytes:
    """Under the TLS lock, (re)issue the auto-generated pair for *lan_ips* and return its cert PEM.

    Executor half of :meth:`RemoteAccessServer._refresh_tls_cert`: the
    generation (key, signing, file writes) runs off the event loop, and the
    returned bytes tell the caller whether the certificate on disk
    differs from the one its live context is serving.

    Args:
        lan_ips: See :func:`_load_local_tls_pair`.
    """
    with _tls_pair_locked(lan_ips) as (cert_path, _key_path):
        return cert_path.read_bytes()


def _reload_local_tls_pair_if_unlocked(ctx: ssl.SSLContext, cert_pem: bytes) -> bool:
    """Load the on-disk pair into the live *ctx* if it is still *cert_pem* and the lock is free.

    Event-loop half of :meth:`RemoteAccessServer._refresh_tls_cert`.
    ``load_cert_chain`` must run on the event-loop thread, where every
    ``SSL_new`` for accepted connections also runs, so the context is
    never mutated concurrently with a handshake setup.  The lock is
    therefore only tried, never waited for: a busy sibling or a pair a
    sibling has meanwhile replaced makes this a no-op and the next
    watchdog tick retries.

    Args:
        ctx: The live server context.
        cert_pem: The certificate bytes the caller observed under the
            lock in :func:`_refresh_local_tls_pair`.

    Returns:
        True when the pair was loaded into *ctx*.
    """
    tls_dir = _tls_dir()
    cert_path = tls_dir / tls_certs.SERVER_CERT_FILE
    key_path = tls_dir / tls_certs.SERVER_KEY_FILE
    with exclusive_file_lock(_tls_lock_path(), blocking=False) as locked:
        if not locked or cert_path.read_bytes() != cert_pem:
            return False
        ctx.load_cert_chain(str(cert_path), str(key_path))
        return True


def _create_ssl_context(
    certfile: str | None = None,
    keyfile: str | None = None,
    lan_ips: Iterable[str] | None = None,
) -> ssl.SSLContext:
    """Create an SSL context for the HTTPS/WSS server.

    If *certfile* and *keyfile* are provided, loads them directly.
    Otherwise uses the machine-local CA in ``$KISS_HOME/tls/`` to issue a
    server certificate covering ``localhost``, the hostname, the
    loopback addresses and *lan_ips*, re-issuing it when it is missing,
    expiring, signed by a different CA or lacking one of the IPs.
    The context speaks TLS 1.3 only and prefers the post-quantum
    key-exchange groups (:func:`tls_certs.apply_tls_policy
    <kiss.core.tls_certs.apply_tls_policy>`).

    Args:
        certfile: Path to PEM certificate file, or None for auto-gen.
        keyfile: Path to PEM private key file, or None for auto-gen.
        lan_ips: LAN IP addresses the auto-generated certificate must
            cover; probed with :func:`_get_local_ips` when ``None``.

    Returns:
        A configured ``ssl.SSLContext`` ready for ``websockets.serve()``.
    """
    ctx = tls_certs.apply_tls_policy(ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER))
    # No TLS 1.3 session tickets: the synchronous ``websockets`` client
    # (daemon_client, cron, run_agent dispatch) reads post-handshake
    # NewSessionTicket records on its receive thread while its main thread
    # writes the HTTP upgrade on the same SSL object, which intermittently
    # loses the upgrade request and stalls the connection.  Local clients
    # never resume sessions, so the tickets buy nothing.
    ctx.num_tickets = 0
    if certfile and keyfile:
        ctx.load_cert_chain(certfile, keyfile)
        return ctx
    _load_local_tls_pair(ctx, _get_local_ips() if lan_ips is None else lan_ips)
    return ctx


def _local_ca_cert_bytes() -> bytes | None:
    """Return the PEM bytes of the auto-generated CA, or None when absent."""
    ca_path = _tls_dir() / tls_certs.CA_CERT_FILE
    try:
        return ca_path.read_bytes()
    except OSError:
        return None


def _webclip_profile(url: str) -> bytes:
    """Return the signed Web Clip profile that opens *url* full screen (blocking).

    Built per request by :func:`kiss.scripts.webclip.brand_profile`
    with the signing certificate under :func:`_tls_dir`.  The module
    is imported here, not at load time: it needs Pillow for the icon,
    which only this route uses.
    """
    from kiss.scripts import webclip

    return webclip.brand_profile(url, _tls_dir())


URGENT_REPLY_TYPES = frozenset({
    "history", "machines", "cronJobs", "appsStatus", "spendReport", "recommendations",
    "skills", "skillSearch", "skillInstall", "skillDelete",
    "packages", "packageSearch", "packageInstall", "packageDelete",
})
"""Replies that go ahead of the frames queued for their connection.

The sidebar panels' lists (the CHATS rows a page opens on, the machines
of the bottom strip, the Schedule, Apps, Skills, Spend and
Recommendations panels): a few
kilobytes each, asked for by the user and waited for on screen, with
no ordering relation to a task's stream.  Sent in queue order they
waited behind whatever was queued first -- the transcripts a ``ready``
replays, megabytes that take a slow link half a minute -- so
:meth:`WebPrinter.broadcast` sends them ahead of the queue
(:meth:`FifoSendLock.acquire` with ``ahead``), and a big frame under
way lets them through between its parts (:meth:`WebPrinter._locked_send`).
"""

OWN_PAGES_EVENT_TYPES = frozenset({"projects"})
"""Global events that go to this daemon's pages and never to a daemon-link peer.

``projects`` lists every project with its settings, API keys included.
Projects are this daemon's own, so like ``configData``, the other event
that carries keys, the list reaches another daemon only as the reply to
its own request (``getProjects``), never as a broadcast.
"""

OWNER_EVENT_TYPES = frozenset(
    {"remotePasswordChanged", "recentWorkDirs", "remote_url", "update_available"},
)
"""Events that say what is the owner's and are sent to no guest, whatever emits them.

``remotePasswordChanged`` is the remote password a save found changed.
``recentWorkDirs`` is the list of the folders used on this machine, kept
in the machine's settings, which a guest's ``pickWorkDir`` broadcasts as
the owner's does (the settings a guest is sent, ``configData``, hold an
empty list).  ``remote_url`` is how the machine is reached: the address
of its tunnel, its addresses on the local network with its port, and
the page of its ntfy topic, which anybody who knows it can post to in
the machine's name.  ``update_available`` offers a newer release, which
only the owner installs or puts off.
"""

EVERYBODY_EVENT_TYPES = frozenset({"tasks_updated"})
"""Events that name no tab and reach more peers than their sender's.

An event addressed to no tab and no connection is its sender's: it goes
to the peers of the user the calling code runs for, a guest's when a
guest's command or task emits it and the owner's otherwise
(:meth:`WebPrinter._send_global`).  What the owner's settings, folders,
machines, Browser tab or updates say therefore never reaches a guest,
and a guest's never the owner.  The types listed here carry nothing of
anybody (``tasks_updated`` makes each page ask for its own list again).
On a machine of one user they go to every peer.  Where the machine has
guests, when one comes still tells that its sender is at work: it goes
to the sender's peers and to the peers of the users the sender shares
with (:func:`kiss.server.access.nudged`), and to nobody else.  Anything
else that several users must hear is sent to each of them
(:meth:`WebPrinter.broadcast_to_user`).
"""


class FifoSendLock:
    """Per-endpoint FIFO lock whose waiters cost O(1) each.

    Every outbound payload is its own event-loop task queued on the
    endpoint's send lock (:meth:`WebPrinter._locked_send`).  With many
    concurrent streaming tasks that queue grows to thousands of
    waiters, and :class:`asyncio.Lock` removes each woken waiter from
    its deque with ``deque.remove`` (O(n)), so a backlog of *n* sends
    costs O(n^2) loop time and starves the event loop (observed with
    60 daemon tasks: clients dropped by the drain timeout, results
    never delivered).  This lock hands ownership to the leftmost live
    waiter on :meth:`release` and never scans the queue.

    A waiter may ask to go *ahead* of the queue (an urgent reply, see
    :data:`URGENT_REPLY_TYPES`): the ahead waiters are served before
    the others, in the order they asked, and counted in
    :attr:`ahead_waiting` until they own the lock, so the owner can
    see that one is waiting and let it through (:meth:`let_ahead`).
    """

    def __init__(self) -> None:
        self._locked = False
        self._waiters: collections.deque[asyncio.Future[None]] = collections.deque()
        self._ahead: collections.deque[asyncio.Future[None]] = collections.deque()

    @property
    def locked(self) -> bool:
        """Whether the lock is owned; nobody waits for one that is not."""
        return self._locked

    @property
    def ahead_waiting(self) -> int:
        """How many waiters asked to go ahead and do not own the lock yet."""
        return sum(not fut.done() for fut in self._ahead)

    async def acquire(self, ahead: bool = False) -> None:
        """Wait until the lock is owned by the caller.

        Args:
            ahead: Wait in the ahead lane, served before the waiters
                in turn.
        """
        if not self._locked:
            self._locked = True
            return
        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        (self._ahead if ahead else self._waiters).append(fut)
        await self._wait(fut)

    async def let_ahead(self) -> None:
        """Let the ahead waiters through, then own the lock again.

        For the owner: the lock goes to the ahead waiters in turn,
        including any that ask meanwhile, and comes back to the caller
        before the waiters in turn get it.
        """
        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._waiters.appendleft(fut)
        self.release()
        await self._wait(fut)

    async def _wait(self, fut: asyncio.Future[None]) -> None:
        """Wait for *fut*, the hand-over of the lock; pass it on if cancelled meanwhile."""
        try:
            await fut
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():
                # release() already handed the lock to us; pass it on.
                self.release()
            raise

    def release(self) -> None:
        """Hand the lock to the next live waiter (an ahead one first), or unlock."""
        for lane in (self._ahead, self._waiters):
            while lane:
                fut = lane.popleft()
                if not fut.done():
                    fut.set_result(None)  # ownership transfers; stays locked
                    return
        self._locked = False


# How many tabs' logs ``WebPrinter._tab_runs`` keeps: as many tabs as
# the tab registry holds.
_TAB_RUNS_MAX = 512


@dataclass(frozen=True)
class _TabRun:
    """What one tab was told of task worktrees since its last run started.

    The entries of ``WebPrinter._tab_runs``, which
    :meth:`WebPrinter.worktree_merged` answers a report request from.
    An entry is replaced as a whole, never changed in place, so a
    reader needs no lock.

    Attributes:
        began: When the last ``clear`` (a run starts) reached the tab, in
            milliseconds since the epoch (the clock of an event's ``ts``).
        merged: Every worktree directory (an event's ``worktreeDir``)
            the tab was told of since, and whether a successful merge
            of it was announced.
        presented: The directories of the tab's last ``worktree_done``,
            which the user's Merge merges; none once the user's Discard
            or Do nothing acted on them.
    """

    began: int
    merged: dict[str, bool] = field(default_factory=dict)
    presented: tuple[str, ...] = ()


def _run_worktree_dir(work_dir: object) -> str:
    """Return the task worktree a run that starts in *work_dir* works in.

    The directory is named as a ``worktreeDir`` names it (the resolved
    ``<repo>/.kiss-worktrees/kiss_wt-*``, the innermost one of nested
    worktrees), so the events that tell of that worktree later meet
    the entry this name makes in a tab's log.  It is the directory a
    ``Write`` of a checkout path is redirected into
    (``useful_tools._active_worktree_remap`` goes by the same resolved
    folder).

    Args:
        work_dir: The ``workDir`` of a ``clear`` event: the folder the
            run starts in, when the event names one.

    Returns:
        The worktree directory, or ``""`` when *work_dir* is not a
        folder inside a task worktree (or names none).
    """
    if not isinstance(work_dir, str) or not work_dir:
        return ""
    try:
        parts = Path(work_dir).resolve().parts
    except (OSError, ValueError):
        # ValueError: a path with an embedded NUL byte.
        return ""
    marker = _worktree_index(parts)
    return "" if marker is None else str(Path(*parts[: marker + 2]))


def _settle_send(fut: ConcurrentFuture[None], task: asyncio.Task[None]) -> None:
    """Give *fut*, the future of a queued send, the outcome of *task*, which ran the send.

    As ``asyncio.run_coroutine_threadsafe`` does for the future it
    returns: a cancelled task cancels *fut*, a *fut* that was
    cancelled meanwhile (its client left,
    :meth:`WebPrinter.remove_client`) stays as it is, and any other
    takes the task's exception or its completion.  The callbacks of
    *fut* then take the send off its client's pending sends and
    backlog.
    """
    if task.cancelled():
        fut.cancel()
    if not fut.set_running_or_notify_cancel():
        return
    exc = task.exception()
    if exc is None:
        fut.set_result(None)
    else:
        fut.set_exception(exc)


def _cancel_send(task: asyncio.Task[None], fut: ConcurrentFuture[None]) -> None:
    """Completion callback of *fut*: when it was cancelled, cancel *task*, its send.

    A client that leaves has the futures of its pending sends
    cancelled by whatever thread removes it
    (:meth:`WebPrinter.remove_client`); a send that has started and
    waits is a task of the event loop.  Removed on that loop, the
    client's sends are cancelled before the removal returns, so none
    whose turn had just come writes after it (a client that is told
    it is no longer admitted is sent nothing else); removed from
    another thread, they are cancelled on the loop, as
    ``asyncio.run_coroutine_threadsafe`` has it for its future.
    """
    if fut.cancelled():
        loop = task.get_loop()
        if loop is asyncio._get_running_loop():
            task.cancel()
        else:
            loop.call_soon_threadsafe(task.cancel)


class WebPrinter(JsonPrinter):
    """Printer that broadcasts JSON events to connected WebSocket clients.

    Thread-safe: ``broadcast()`` is called from agent task-runner threads
    and the asyncio event loop.  A lock protects the client set, and
    a send is queued for the event loop, which is woken to start what
    is queued (:meth:`_queue_send`), from non-async threads.
    """

    def __init__(self) -> None:
        super().__init__()
        # Remote peers: password-authenticated browsers on other devices.
        self._remote_clients: set[ServerConnection] = set()
        # The guest of each peer a guest's session token admitted
        # (kiss.server.users); a peer without an entry is the owner's.
        # What is sent for a chat tab goes to the remote peers of the
        # tab's user only (``_queue_sends``), and a user's
        # ``tabs_state`` to that user's peers (``broadcast_to_user``).
        self._guests: dict[ServerConnection, str] = {}
        # The peers that a registered machine's key admitted: that
        # machine's daemon, over its streams (each relaying one chat
        # tab of that daemon, ``RemoteTab``, or the pages and shells of
        # this machine), its request links, or a connection that says
        # nothing of what it is for.  Such a peer is no user's by its
        # admission: that daemon names whose each command is, and may
        # be another person's.  Kept with each are the users it stands
        # for: those whose tab a command of it that this machine
        # admitted named (``register_local_tab``; that daemon's guests
        # have tabs here under users of their own, see
        # ``tab_registry.peer_user``), and the owner once it was
        # answered what only the owner is (``_stands_for_locked``).  It
        # is sent what is a user's, a tab's events and what names no
        # tab alike, only when it stands for that user
        # (``_is_sent_locked``).
        self._peer_users: dict[ServerConnection, set[str]] = {}
        # The peers that show no chat tab (another daemon's stream of
        # this machine's terminals and browser pages, ``"views": true``
        # in its role): what is sent for a chat tab is not sent to them.
        self._view_clients: set[ServerConnection] = set()
        # Local peers (token-authenticated loopback connections:
        # ``daemon_client`` runs) are kept apart from
        # ``_remote_clients`` because task-event copies reach only
        # the local peers interested in the stamped tab (see
        # ``_local_clients_for_tab``).
        self._local_clients: set[ServerConnection] = set()
        # Daemon-link peers: another daemon's ``MachineLink`` request
        # socket (``"link": true`` in its ``auth`` frame).  Such a peer
        # only ever wants the replies to its own requests, so it is
        # kept out of both sets above: it gets connection-scoped
        # replies and the global events of its user (the guest's whose
        # session token admitted it, else the owner's; a machine's
        # link: of the users it stands for, ``_peer_users``), never
        # the tab-stamped task copies
        # (streamed tokens, status, a whole ``task_events`` transcript
        # replayed by someone's history click) that ``broadcast`` fans
        # out to every other peer.
        self._link_clients: set[ServerConnection] = set()
        # The peers (of any set above) that join the parts of a big
        # frame; see ``add_client`` and ``_timed_send``.
        self._parts_clients: set[ServerConnection] = set()
        # The pages of this machine (see ``add_client``): like a local
        # peer, none is held for room between the parts of a big frame.
        self._near_clients: set[ServerConnection] = set()
        # The clients that take several frames in one (``"bundle": true``
        # in their ``auth`` frame) and, for each, the queued send a
        # frame may still join (:meth:`_queue_send`).  Under ``_ws_lock``.
        self._bundle_clients: set[ServerConnection] = set()
        self._open_bundles: dict[ServerConnection, _Bundle] = {}
        # Those of ``_parts_clients`` that gather the slices of a
        # transcript (``"slices": true`` in their ``auth`` frame); see
        # ``add_client`` and ``_locked_send``.
        self._slice_clients: set[ServerConnection] = set()
        # The connections of the chat pages, and whether each loads
        # transcripts in pieces (:meth:`note_page`).
        self._pages: dict[str, bool] = {}
        # Which local connection addressed which tab ids (keyed by
        # connection id); see ``register_local_tab``.
        self._local_tab_sets: dict[str, set[str]] = {}
        # The headless tabs kept subscribed to a run they do not show,
        # each with that run's task; see ``keep_unshown``.
        self._unshown_runs: dict[str, str] = {}
        self._conn_endpoints: dict[str, ServerConnection] = {}
        self._ws_lock = threading.RLock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self.work_dir: str = ""
        self._pending_sends: dict[Any, set[ConcurrentFuture[None]]] = {}
        # The characters those sends hold for each endpoint, and the
        # most there may be; see :data:`_SEND_BACKLOG_MAX_CHARS`.
        self._send_backlog: dict[Any, int] = {}
        self._max_send_backlog: int = _SEND_BACKLOG_MAX_CHARS
        self._send_locks: dict[Any, FifoSendLock] = {}
        # The sends queued since the event loop was last woken, which
        # that wake-up starts (:meth:`_queue_send`), and the loop it
        # woke; None once the loop has taken them (:meth:`_start_sends`).
        # Under ``_ws_lock``.
        self._outbox: list[_QueuedSend] | None = None
        self._outbox_loop: asyncio.AbstractEventLoop | None = None
        # The sends the event loop has taken and not started yet, the
        # loop that took them, and whether a turn of that loop is
        # booked to go on with them (:meth:`_start_some_sends`).  The
        # event loop's alone.
        self._unstarted: collections.deque[_QueuedSend] = collections.deque()
        self._unstarted_loop: asyncio.AbstractEventLoop | None = None
        self._starting_later = False
        # The turns of the sends that write the parts of long frames
        # (:meth:`_turn_for_parts`): the loop they are turns of, the
        # lock the sends whose slice is over queue on, and until when
        # parts are written before that loop gets a turn.  The event
        # loop's alone.
        self._parts_loop: asyncio.AbstractEventLoop | None = None
        self._parts_turn = asyncio.Lock()
        self._parts_until = 0.0
        self._send_timeout: float = _SEND_TIMEOUT
        # Asked on the event loop before each frame is written to an
        # endpoint (:meth:`_locked_send`): True for one that must be
        # sent nothing more.  The server sets it to its check of the
        # password sessions.
        self.revoked: Callable[[Any], bool] | None = None
        # Connection ids of the guests: clients admitted with the session
        # token of an allowed user (kiss.server.users), who are never
        # sent the remote password (:meth:`broadcast`).  Kept by the
        # server's connection handler, on the event loop.
        self.guest_conns: set[str] = set()
        # Connection ids of the clients that a session admitted, whoever
        # its user is: their browser holds that session and no remote
        # password, and is sent none (:meth:`broadcast`).  Kept as
        # ``guest_conns`` is.
        self.session_conns: set[str] = set()
        # tabId -> pending worktree dir of that tab's finished (or
        # running) worktree task; see _track_worktree_event().
        self._tab_worktree_dirs: dict[str, str] = {}
        # tabId -> the worktrees the tab was told of since its last run
        # started, the least recently started first; see worktree_merged().
        self._tab_runs: dict[str, _TabRun] = {}

    def _track_worktree_event(
        self, event: dict[str, Any], tab_id: Any, task_id: Any = None,
    ) -> None:
        """Track *tab_id*'s pending worktree directory from *event*.

        A worktree task's committed artifacts live only in its worktree
        until the branch is merged, so ``checkPaths``/``openFile``
        requests from remote clients need the tab's worktree dir as a
        resolution fallback (:meth:`RemoteAccessServer._resolve_tab_file`).
        ``worktree_created`` / ``worktree_done`` record the directory
        (preferring ``worktreeWorkDir`` — the task's cwd inside the
        worktree — over the worktree root, so relative paths from tasks
        launched in a repo subdirectory resolve correctly); a
        successful ``worktree_result`` (merge or discard finished)
        drops it, so the main checkout wins again.

        The same events are logged for the tab from the ``clear`` that
        starts its run on (:meth:`_begin_tab_run`,
        :meth:`_log_tab_worktrees`, :meth:`_log_worktree_result`), so a
        report is shown only once the worktrees it may have been
        written in are merged (:meth:`worktree_merged`).

        Args:
            event: The event being broadcast.
            tab_id: The tab the event copy is addressed to.
            task_id: For a fan-out copy, the task whose subscriber
                list named *tab_id*; the directory is recorded only if
                the tab is STILL subscribed to it (see
                :meth:`_store_tab_worktree_dir`).  ``None`` for an
                event addressed to the tab directly.
        """
        if not isinstance(tab_id, str) or not tab_id:
            return
        etype = event.get("type")
        if etype in ("worktree_created", "worktree_done"):
            wt_work_dir = event.get("worktreeWorkDir")
            wt_dir = (
                wt_work_dir
                if isinstance(wt_work_dir, str) and wt_work_dir
                else event.get("worktreeDir")
            )
            # A worktree of another repository (no ``worktreeWorkDir``:
            # the task's work dir did not move into it) never replaces
            # the work dir's worktree, which relative file links need.
            keep_existing = not (isinstance(wt_work_dir, str) and wt_work_dir)
            if isinstance(wt_dir, str) and wt_dir:
                locked_call(
                    self._lock, self._store_tab_worktree_dir,
                    tab_id, wt_dir, task_id, keep_existing,
                )
            locked_call(self._lock, self._log_tab_worktrees, tab_id, event, task_id)
        elif etype == "worktree_result":
            if event.get("success") and not event.get("kept"):
                # A "Do nothing" result (kept: true) leaves the worktree
                # on disk, so the remote client's openFile/checkPaths
                # fallback must survive for transcript file links to
                # keep resolving into it.  A result naming another
                # repository's worktree (one per repository from
                # commit_and_merge) leaves the recorded one, still
                # pending, alone.
                locked_call(
                    self._lock, self._forget_tab_worktree_dir, tab_id, event.get("worktreeDir"),
                )
            locked_call(self._lock, self._log_worktree_result, tab_id, event, task_id)
        elif etype == "clear":
            locked_call(
                self._lock, self._begin_tab_run, tab_id, _run_worktree_dir(event.get("workDir")),
            )

    def _forget_tab_worktree_dir(self, tab_id: str, result_dir: Any) -> None:
        """Under ``_lock``: drop *tab_id*'s worktree entry once *result_dir* merged it."""
        recorded = self._tab_worktree_dirs.get(tab_id, "")
        if (
            recorded and isinstance(result_dir, str) and result_dir
            and not Path(recorded).is_relative_to(result_dir)
        ):
            return
        self._tab_worktree_dirs.pop(tab_id, None)

    def _store_tab_worktree_dir(
        self, tab_id: str, wt_dir: str, task_id: Any, keep_existing: bool,
    ) -> None:
        """Under ``_lock``: record *wt_dir* as *tab_id*'s worktree, unless the copy is stale.

        A fan-out copy is addressed from a subscriber snapshot taken
        before this call; a concurrent rebind (``cleanup_tab`` then a
        subscription to another task) can land in between, and
        recording the OLD task's worktree for the rebound tab would
        make its ``openFile``/``checkPaths`` resolve into the wrong
        repository.  The subscription is therefore re-checked and the
        entry written in one ``_lock`` critical section — the same
        lock :meth:`cleanup_tab` unsubscribes and drops the entry
        under — so every interleaving converges on the serial outcome.

        Args:
            tab_id: The tab the event copy is addressed to.
            wt_dir: The worktree directory to record.
            task_id: The task the fan-out copy belongs to, or ``None``
                for an event addressed to the tab directly (always
                recorded).
            keep_existing: Record *wt_dir* only when the tab has no
                worktree directory yet (a second repository's worktree
                must not displace the work dir's).
        """
        if self._is_stale_copy(tab_id, task_id):
            return
        if keep_existing and self._tab_worktree_dirs.get(tab_id):
            return
        self._tab_worktree_dirs[tab_id] = wt_dir

    def _is_stale_copy(self, tab_id: str, task_id: Any) -> bool:
        """Under ``_lock``: whether a fan-out copy of task *task_id* no longer concerns *tab_id*.

        True when *tab_id* is not subscribed to the task any more (see
        :meth:`_store_tab_worktree_dir`); never for an event addressed
        to the tab directly (*task_id* ``None``).
        """
        if task_id is None:
            return False
        key = self._coerce_task_id(task_id)
        viewers = self._subscribers.get(key) if key else None
        return not viewers or tab_id not in viewers

    def _begin_tab_run(self, tab_id: str, wt_dir: str) -> None:
        """Under ``_lock``: start *tab_id*'s log anew: a ``clear`` announced a run to it.

        What the tab was told before goes: the page drops the earlier
        run's reports on the same event.  So does the log of the tab
        whose run started longest ago once :data:`_TAB_RUNS_MAX` tabs
        have one.

        Args:
            tab_id: The tab the ``clear`` is addressed to.
            wt_dir: The worktree directory the run starts in
                (:func:`_run_worktree_dir`), ``""`` for a run that
                starts in a checkout.  No ``worktree_created`` tells the
                tab of it, and the run's ``Write`` calls land in it, so
                it is logged here, not merged.
        """
        self._tab_runs.pop(tab_id, None)
        if len(self._tab_runs) >= _TAB_RUNS_MAX:
            del self._tab_runs[next(iter(self._tab_runs))]
        self._tab_runs[tab_id] = _TabRun(
            int(time.time() * 1000), {wt_dir: False} if wt_dir else {},
        )

    def _log_tab_worktrees(self, tab_id: str, event: dict[str, Any], task_id: Any) -> None:
        """Under ``_lock``: add the worktrees *event* names to *tab_id*'s log.

        A ``worktree_done`` lists every pending worktree of the tab's
        task: the ones the user's Merge will merge.  A tab without a log
        (it was sent no ``clear`` yet) gets none here, and a stale
        fan-out copy (:meth:`_is_stale_copy`) logs nothing.

        Args:
            tab_id: The tab the event copy is addressed to.
            event: A ``worktree_created`` or ``worktree_done`` event.
            task_id: See :meth:`_track_worktree_event`.
        """
        run = self._tab_runs.get(tab_id)
        if run is None or self._is_stale_copy(tab_id, task_id):
            return
        listed = event.get("worktrees")
        named = listed if isinstance(listed, list) else [event]
        named_dirs = [wt.get("worktreeDir") for wt in named if isinstance(wt, dict)]
        dirs = tuple(wt_dir for wt_dir in named_dirs if isinstance(wt_dir, str) and wt_dir)
        self._tab_runs[tab_id] = _TabRun(
            run.began,
            {**dict.fromkeys(dirs, False), **run.merged},
            dirs if event.get("type") == "worktree_done" else run.presented,
        )

    def _log_worktree_result(self, tab_id: str, event: dict[str, Any], task_id: Any) -> None:
        """Under ``_lock``: log what a ``worktree_result`` sent to *tab_id* says was merged.

        A successful merge that names its worktree (the task's own
        ``commit_and_merge`` sends one result per worktree) merged that
        one.  The user's actions name none and act on every pending
        worktree of the tab's task, the ones its last ``worktree_done``
        listed.  A successful Merge merged them all; a failed one may
        have merged some and is retried.  A Discard or a Do nothing may
        have removed or detached some of them even when it failed, and
        nothing says which: the list is emptied, and a Merge that
        follows marks nothing.  A merge is marked in every tab's log.
        A stale fan-out copy (:meth:`_is_stale_copy`) says nothing.

        Args:
            tab_id: The tab the result copy is addressed to.
            event: The ``worktree_result`` event.
            task_id: See :meth:`_track_worktree_event`.
        """
        if self._is_stale_copy(tab_id, task_id):
            return
        own = self._tab_runs.get(tab_id)
        if event.get("action") != "merge":
            if own is not None:
                self._tab_runs[tab_id] = replace(own, presented=())
            return
        if not event.get("success"):
            return
        result_dir = event.get("worktreeDir")
        dirs: tuple[str, ...] = () if own is None else own.presented
        if isinstance(result_dir, str) and result_dir:
            dirs = (result_dir,)
        for tab, run in self._tab_runs.items():
            known = [wt_dir for wt_dir in dirs if wt_dir in run.merged]
            if known:
                self._tab_runs[tab] = replace(
                    run, merged={**run.merged, **dict.fromkeys(known, True)},
                )

    def worktree_merged(self, tab_id: str, path: Path, since: float) -> bool | None:
        """Tell whether what a task wrote at *path* at *since*, as *tab_id* saw it, is merged.

        The answer comes from the tab's log alone.  That is enough: a
        tab sees a task's ``Write`` only while it watches the task, and
        a tab that watches a task is told the worktree the task works
        in (the task's ``worktree_created``, or
        ``AgentServer._emit_running_worktree`` when the tab comes
        later), which is where a ``Write`` of a checkout path lands.

        A path inside a worktree directory is answered by that
        worktree alone.  Any other path may have been written in any
        worktree of its repository the tab was told of (of the
        innermost repository, when they are nested).

        Args:
            tab_id: The tab that saw the ``Write``.
            path: The file's resolved path.
            since: When the task wrote it, in milliseconds since the epoch.

        Returns:
            ``False`` when the log does not reach back to *since* (the
            tab was sent no ``clear`` since this daemon started, or one
            after *since*), and when a worktree the file may have been
            written in is not known to be merged; ``True`` when every
            one is merged; ``None`` when the tab was told of no worktree
            of the path's repository: the task wrote into the checkout
            itself.
        """
        run = self._tab_runs.get(tab_id)
        if run is None or not since >= run.began:
            return False
        in_worktree = inside_kiss_worktree(path)
        # (depth of the directory, merged) of every worktree around *path*
        # (*path* is in a worktree) or of every worktree of a repository
        # around it (it is not).
        around: list[tuple[int, bool]] = []
        for wt_dir, merged in run.merged.items():
            scope = Path(wt_dir if in_worktree else strip_worktree_suffix(wt_dir)).resolve()
            if path.is_relative_to(scope):
                around.append((len(scope.parts), merged))
        if not around:
            return False if in_worktree else None
        innermost = max(around)[0]
        return all(merged for depth, merged in around if depth == innermost)

    def worktree_dir_for_tab(self, tab_id: str) -> str:
        """Return the pending worktree dir recorded for *tab_id*.

        Args:
            tab_id: The requesting client's tab id.

        Returns:
            The worktree directory path, or ``""`` when the tab has no
            pending worktree.
        """
        return self._tab_worktree_dirs.get(tab_id, "")

    def cleanup_tab(
        self, tab_id: str, keep_task_id: Any = None, headless: bool = False,
    ) -> None:
        """Drop *tab_id*'s per-tab state, including its worktree dir.

        A tab closed without merging (no successful ``worktree_result``
        ever arrives for it) would otherwise leave its
        ``_tab_worktree_dirs`` entry behind for the daemon lifetime —
        one dead key per closed pending-worktree tab, and a stale
        resolution fallback should a later client reuse the tab id.

        Also runs when a live tab merely re-subscribes (session
        replay, new chat).  That is safe: after rebinding a chat the
        server re-presents a finished pending worktree
        (``_emit_pending_worktree`` broadcasts ``worktree_done``),
        and attaching the tab to a still-running task re-sends the
        task's current ``worktree_created``
        (``AgentServer._emit_running_worktree``) — either way
        :meth:`_track_worktree_event` re-records the entry before the
        replayed transcript's file links are checked.

        The subscriptions go first, then the entry is dropped under the
        same ``_lock`` :meth:`_store_tab_worktree_dir` writes under.
        The unsubscribe waits for every delivery already resolved for
        the tab (it takes ``delivery_lock``): a fan-out or transient
        copy that targeted the tab has written its entry by the time
        this pop runs (so the pop removes it); one resolved afterwards
        no longer targets the tab.  Either way the entry is gone.

        Args:
            tab_id: The frontend tab identifier to drop.
            keep_task_id: See :meth:`JsonPrinter.cleanup_tab`.
            headless: See :meth:`JsonPrinter.cleanup_tab`.
        """
        super().cleanup_tab(tab_id, keep_task_id, headless)
        if tab_id:
            locked_call(self._lock, self._tab_worktree_dirs.pop, tab_id, None)

    def broadcast(self, event: dict[str, Any]) -> None:
        """Send *event* to every connected WebSocket client.

        Two code paths:

        * Events that already carry an explicit ``tabId`` (status,
          askUser, gitStatus, etc.) are treated as
          targeted "system" events: sent verbatim to all connected
          clients (which filter by ``tabId``), but **not** recorded
          or persisted — except the ``TAB_STAMPED_TASK_EVENT_TYPES``
          (``prompt`` echoes and ``result`` events) that
          ALSO carry a ``taskId``, whose tabId-stripped copy is
          recorded and persisted under that task (see the tabId branch
          below).
        * Events with no ``tabId`` but a thread-local ``task_id`` are
          task events: ``taskId`` is injected, the event is recorded
          under the task and queued for persistence, and one stamped
          copy per subscribed tab is sent to clients.  When no tab is
          currently subscribed the event is recorded / persisted but
          no copy is sent over the wire.
        * Events with neither ``tabId`` nor a resolvable ``taskId``
          are global system events (``tasks_updated``, ``remote_url``,
          ``update_available``, etc.) and are broadcast verbatim to
          every connected client.
        * Events stamped with a non-empty ``connId`` are request/reply
          events (``models``, ``history``, ``inputHistory``,
          ``files``, ``ghost``, ``configData``,
          unknown-command ``error``): the stamp is stripped and the
          event is sent ONLY to the connection (= browser tab) that
          issued the request, so one tab's activity can never change
          another tab's UI.  Such an event may name the user it is
          meant for as well (``connUser``, an address, stripped too):
          it is written only while the connection is that user's,
          asked when its turn to be written comes
          (:meth:`_locked_send`).  The replay of a task's events
          (``task_events`` inside :meth:`replay_snapshot`) names no
          user: its sends are reserved before its payload exists, to
          the viewers of its tab.
        * Events stamped ``recordOnly`` (the drain hook's durable copy
          of a prompt echo that was already rendered live at queueing
          time — see ``SorcarAgent._drain_pending_user_messages``) are
          recorded and persisted under the thread-local task id but
          never sent to clients; with no resolvable task id they are
          dropped.

        Args:
            event: The event dictionary to emit.
        """
        stamp_event_ts(event)
        self._mark_status(event)
        conn_id = event.pop("connId", "")
        conn_user = event.pop("connUser", "")
        record_only = bool(event.pop("recordOnly", False))
        # The remote password is the owner's.  What a guest gets (its
        # own reply, or an event addressed to nobody that a guest's
        # command emits, which goes to that guest's pages) never holds
        # it: a ``configData`` goes out without it, and the
        # announcement of a new one, which a save that found another
        # password stored than before sends its page
        # (``remotePasswordChanged``), not at all, like the other
        # events that say what is the owner's (``OWNER_EVENT_TYPES``).
        # The connection of a registered machine's daemon is no user's:
        # what answers a command on it is for the user whose command
        # the calling code runs, a guest here when that daemon
        # forwarded it for one.
        # Nor does the browser of a session hold the password, the
        # owner's own included (``session_conns``): a sign-out ends the
        # session, and nothing but another password ends the password.
        # Its ``configData`` goes out without it too, and it is told of
        # no new one, which it may store all the same.  That of the
        # owner's session says that its page holds one (``signOut``,
        # as the tunnel's status says it): the settings are the first
        # answer the Settings sheet is painted from, and a password box
        # typed in and emptied before the page knew would be saved as
        # an empty password, which lets nobody in from outside.
        sender_is_guest = user_context.current() is not None
        if conn_id:
            for_guest = conn_id in self.guest_conns or (
                sender_is_guest
                and locked_call(self._ws_lock, self._of_a_machine_locked, conn_id)
            )
        else:
            for_guest = sender_is_guest
        of_session = conn_id in self.session_conns
        if for_guest and event.get("type") in OWNER_EVENT_TYPES:
            return
        if of_session and event.get("type") == "remotePasswordChanged":
            return
        if event.get("type") == "configData":
            cfg = event.get("config")
            if isinstance(cfg, dict) and not cfg.get("work_dir"):
                cfg["work_dir"] = (
                    self.work_dir
                    or os.environ.get("KISS_WORKDIR", "")
                    or os.getcwd()
                )
            if isinstance(cfg, dict) and (for_guest or of_session):
                cfg["remote_password"] = ""
            if of_session and not for_guest:
                event["signOut"] = True

        slot = self._take_replay_slot(event)
        if slot is not None or conn_id:
            # A replay: either a running task's, whose sends were
            # reserved under ``delivery_lock`` by ``replay_snapshot``
            # (supply the payload), or a ``ready``-driven one delivered
            # to one connection.  The text of a long transcript can
            # travel in slices (``local_endpoint.Transcript``).
            data = local_endpoint.frame_text(self._shown_in_tab(event))
            if slot is not None:
                slot.set_result(data)
            else:
                if event.get("type") == "browserTabs":
                    # The pages of the owner's browser, which only the
                    # owner is answered (a ``browserList``, a ``ready``):
                    # a machine's peer that is, stands for the owner.
                    # First, so that it misses no page that opens
                    # while the answer is on its way.
                    locked_call(self._ws_lock, self._stands_for_locked, conn_id, "")
                self._send_to_conn(
                    conn_id, data, ahead=event.get("type") in URGENT_REPLY_TYPES,
                    user=conn_user,
                )
            return

        if "tabId" in event:
            # Recording and sending under ``delivery_lock``: a replay
            # snapshot of the task either has this event and precedes
            # it, or lacks it and follows it (see ``delivery_lock``).
            # Encoded first: a transcript payload can be large, and the
            # lock serializes every task's deliveries.
            kept = self._tab_stamped_task_record(event)
            data = "" if record_only else local_endpoint.frame_text(self._shown_in_tab(event))
            locked_call(self.delivery_lock, self._deliver_tab_stamped, event, kept, data)
            return

        event = self._inject_task_id(event)

        if not event.get("taskId"):
            if record_only:
                return
            self._send_global(event, json.dumps(event))
            return

        # A ``talk`` event is never replayed (not a display event), and
        # deciding whether this machine plays it takes the agent-state
        # lock and may start a local player, so it fans out after the lock.
        talk = event.get("type") == "talk"
        # Resolved before ``delivery_lock`` (it takes ``STATE_LOCK`` and
        # the agent's lock); queued under it so the events table keeps
        # the order the clients saw.
        persist_id = self._persistence_task_id(event)
        # Encoded once, before the lock (a tool result can embed
        # images): persisted as is, and spliced per subscribed tab.
        # The tabId branch above returned, so ``event`` has no tabId.
        data = "" if talk else json.dumps(event)
        locked_call(
            self.delivery_lock, self._deliver_task_event, event, data, persist_id,
            record_only or talk,
        )
        if talk and not record_only:
            self._fanout_talk(event)

    def _shown_in_tab(self, event: dict[str, Any]) -> dict[str, Any]:
        """Return *event*, which is sent for the tab it names, as that tab's user is sent it.

        A transcript is recorded once, for all its readers: a prompt
        in it names its sender to those of them who see that user
        (:func:`~kiss.server.json_printer.shown_to`).  Whose the tab
        is, is asked only for an event that names a sender.
        """
        if not named_senders(event):
            return event
        return shown_to(self.tab_user(str(event.get("tabId") or "")), event)

    def _fanout_talk(self, event: dict[str, Any]) -> None:
        """Fan out a ``talk`` event, playing its clip here for headless clients.

        A browser plays the synthesized clip itself.  A local client that
        addressed the event's tab (a ``sorcar`` CLI or ``daemon_client``
        run on this machine) has no player of its own, so the daemon
        plays the clip once on this machine's speakers
        (:mod:`kiss.server.talk_player`) before every client receives
        the event as usual.  A task of the owner's only: the machine
        and its speakers are the owner's, and what the task of a guest
        says (a sub-agent's or a scheduled task's, which a local client
        runs: the calling code then runs for that guest,
        :mod:`kiss.core.user_context`) is for the pages that show it.

        The copies are resolved and sent under ``delivery_lock``, as every
        other fan-out is: a tab whose subscription is retired meanwhile
        (:meth:`~kiss.server.json_printer.JsonPrinter.cleanup_tab`, e.g.
        on a bind to a machine) gets its copy before that, never after.

        Args:
            event: The ``talk`` event (no ``tabId`` stamp).
        """
        targets = set(self._fanout_plan(event.get("taskId"))[0])
        if (
            targets
            and user_context.current() is None
            and self._local_client_addressed(targets)
        ):
            self._play_talk_clip_locally(event)
        locked_call(self.delivery_lock, self._fanout_stamped, event)

    def _local_client_addressed(self, tab_ids: set[str], streams: bool = False) -> bool:
        """Return True when a local client addressed one of *tab_ids*.

        Another daemon's stream records the tabs it addresses as a
        local client does (:meth:`register_local_tab`) and is sent what
        the remote clients are (:meth:`add_client`).  It counts as one
        with *streams* only: the pages it relays a talk to play the
        clip themselves.

        Runs on the task thread of the ``talk`` tool, so the lock goes
        through ``locked_call`` like every other printer lock a Stop
        injection can reach.
        """
        return locked_call(
            self._ws_lock, self._local_client_addressed_locked, tab_ids, streams,
        )

    def local_client_addressed(self, tab_id: str) -> bool:
        """Return True when a connected local client addressed *tab_id*.

        A ``daemon_client`` run addresses its own ``api-…`` tab on the
        connection it waits on; the server keeps such a tab's
        subscription when a web app closes it (see
        :meth:`JsonPrinter.cleanup_tab`).  Another daemon's stream
        counts as one: its closed tab stays a target of what is sent
        for a watching tab by name, which the stream is sent
        (:meth:`JsonPrinter.broadcast_transient`: an ``askUserDone``,
        a model pick, the suggested next task).

        Args:
            tab_id: The frontend tab id.
        """
        return self._local_client_addressed({tab_id}, streams=True)

    def _local_client_addressed_locked(self, tab_ids: set[str], streams: bool) -> bool:
        """``_local_client_addressed`` under ``_ws_lock``."""
        return any(
            tabs & tab_ids
            and (streams or self._conn_endpoints.get(conn_id) in self._local_clients)
            for conn_id, tabs in self._local_tab_sets.items()
        )

    def only_local_clients_addressed(self, tab_id: str) -> bool:
        """Return True when the clients that addressed *tab_id* are local clients, one at least.

        Such a tab can be headless: its copies then go to the local
        clients only (:meth:`_fanout_stamped`).  A registered machine's
        stream addresses its tab as a local client does
        (:meth:`register_local_tab`) but is sent what the remote
        clients are (:meth:`add_client`): the tab it addressed must
        stay a viewer, or that machine relays nothing of the run.

        Args:
            tab_id: The frontend tab id.
        """
        return locked_call(self._ws_lock, self._only_local_clients_addressed_locked, tab_id)

    def _only_local_clients_addressed_locked(self, tab_id: str) -> bool:
        """``only_local_clients_addressed`` under ``_ws_lock``."""
        addressed = self._addressed_by_locked(tab_id)
        return bool(addressed) and addressed <= self._local_clients

    @staticmethod
    def _play_talk_clip_locally(event: dict[str, Any]) -> bool:
        """Play a talk event's synthesized clip on this machine's speakers.

        Uses the :class:`~kiss.server.talk_player.TalkPlayer` singleton,
        a real audio-player child process fed from a serialising queue
        with ``talkId`` dedupe, so playback never blocks the event loop.

        Args:
            event: The ``talk`` broadcast event.

        Returns:
            ``True`` when the machine has an audio player and the event
            carries a clip, so playback was enqueued; ``False`` otherwise.
        """
        try:
            from kiss.server import talk_player

            return talk_player.shared_player().play(event)
        except Exception:
            logger.exception("daemon-side talk clip playback failed")
            return False

    def _deliver_tab_stamped(
        self, event: dict[str, Any], kept: tuple[dict[str, Any], str] | None, data: str,
    ) -> None:
        """Under ``delivery_lock``: record and send a ``tabId``-stamped event."""
        self._track_worktree_event(event, event.get("tabId"))
        if kept is not None:
            self._keep_tab_stamped_task_event(*kept)
        if data:
            # The stamp narrows local delivery to the peers that can
            # show the tab, as for fan-out copies.  An explicit empty
            # stamp is a global event sent verbatim (``tasks_updated``,
            # a ``subagentDone``), so daemon-link peers get it too; a
            # tab's event is a task copy they never want.
            if event["tabId"]:
                self._send_to_ws_clients(data, event["tabId"])
            else:
                self._send_global(event, data)

    def _deliver_task_event(
        self, event: dict[str, Any], data: str, persist_id: str, record_only: bool,
    ) -> None:
        """Under ``delivery_lock``: record, persist and fan out a task event."""
        if self._record_task_event(event):
            data = json.dumps(event)  # a step's usage, brought up to date as it was recorded
        if persist_id:
            _queue_chat_event(data, task_id=persist_id)
        if not record_only:
            self._fanout_stamped(event, data)

    def _fanout_stamped(self, event: dict[str, Any], encoded: str = "") -> None:
        """Send one ``tabId``-stamped copy of *event* per subscribed tab.

        The frontend filters incoming events by ``tabId``; an event
        with no subscriber is silently swallowed.  The event is
        serialised ONCE and the per-tab stamp spliced into the JSON
        string — this path runs once per streamed token, so avoiding
        redundant ``json.dumps`` calls keeps multi-viewer streaming
        cheap.  ``event`` always carries at least ``type`` and
        ``taskId``, so the splice below produces exactly
        ``json.dumps({**event, "tabId": tab_id})`` (sans ordering).

        Any ``tabId`` already present on *event* is stripped first:
        events can reach this fan-out still carrying a stale stamp
        (e.g. a ``subagentDone`` broadcast with its ``tabId: ""``
        marker), and splicing a second ``"tabId"`` member would
        produce ambiguous JSON with duplicate keys — routed correctly
        today only because parsers happen to keep the last member.

        A headless tab's copy (a tab no surface shows, subscribed for
        the local client that addressed it, see
        :meth:`JsonPrinter.subscribe_tab`) goes to local peers only: no
        web app has the tab, and a browser must not learn of a tab
        the user closed.  The streams that addressed the tab get it
        too, unless the tab shows another chat there (:meth:`keep_unshown`).

        Args:
            event: The task event (carrying ``taskId``).
            encoded: ``json.dumps(event)`` from a caller that encodes
                before taking ``delivery_lock``, or ``""``.  Ignored
                when *event* carries a ``tabId``.
        """
        targets, headless = self._fanout_plan(event.get("taskId"))
        if not targets:
            return
        if "tabId" in event:
            event = {k: v for k, v in event.items() if k != "tabId"}
            encoded = ""
        base = (encoded or json.dumps(event))[:-1]
        # A message typed into the task names who typed it to the tabs
        # of the users who see that user (``shown_to``); no other event
        # of a task differs from tab to tab, and none is looked into
        # (this runs once per streamed token).
        named = event.get("type") == "prompt" and bool(named_senders(event))
        for tab_id in targets:
            self._track_worktree_event(event, tab_id, event.get("taskId"))
            shown = shown_to(self.tab_user(tab_id), event) if named else event
            stem = base if shown is event else json.dumps(shown)[:-1]
            copy = f'{stem}, "tabId": {json.dumps(tab_id)}}}'
            if tab_id in headless:
                self._send_to_local_clients(copy, tab_id)
                # Whose tab is asked before ``_ws_lock`` is taken, never
                # under it: see ``_send_to_ws_clients``.
                user = self.tab_user(tab_id)
                for endpoint in locked_call(self._ws_lock, self._followers_locked, tab_id, user):
                    self._schedule_send(endpoint, copy)
            else:
                self._send_to_ws_clients(copy, tab_id)

    def keep_unshown(self, tab_id: str, task_id: str) -> None:
        """Note that headless *tab_id* is kept subscribed to *task_id*, a run it does not show.

        A headless tab's copies go to the local peers and to the
        streams that addressed the tab (:meth:`_fanout_stamped`).  Such
        a stream is another daemon's: a page of this machine closed the
        tab while its task ran (the server's ``_headless_client_task``
        keeps the subscription), but that machine still shows the tab,
        and its pages get the run through the tab's copies alone.  Sent
        to local peers only, the copies stopped at the close: the
        transcript there ended in the middle and no result came.

        Not so when the tab shows another chat than the kept run's (a
        chat was opened in it while its own run went on, then the tab
        was closed here, or the run's client came back for it): that
        machine's pages show the other chat in the tab, so the copies
        go to the local peers alone.  Nor is the tab sent by name what
        the tabs watching the run are (a model pick, an ``askUserDone``,
        the run's end, :meth:`JsonPrinter._fanout_targets`): they would
        change the other chat's tab.  Nor does a subscription to
        another task that makes the tab a viewer again make it a
        viewer of this run (:meth:`JsonPrinter._fanout_plan`).

        The server notes the run before the cleanup that leaves the
        tab headless, and ends the note after any other cleanup of the
        tab (``_printer_cleanup_tab``): no copy of the kept
        subscription finds a headless tab without it.

        Args:
            tab_id: The frontend tab id.
            task_id: The kept run's task, or ``""`` once the tab is kept
                for no such run.
        """
        if task_id:
            locked_call(self._ws_lock, self._unshown_runs.__setitem__, tab_id, task_id)
        else:
            locked_call(self._ws_lock, self._unshown_runs.pop, tab_id, None)

    def _unshown(self, tab_id: str, key: str) -> bool:
        """Return whether *tab_id* is kept subscribed to the task *key* while it shows another chat.

        Args:
            tab_id: The frontend tab id.
            key: The task's key.
        """
        return locked_call(self._ws_lock, self._unshown_runs.get, tab_id) == key

    def _followers_locked(self, tab_id: str, user: str) -> list[ServerConnection]:
        """Under ``_ws_lock``: the streams that get the copies of the headless *tab_id*.

        Those of the remote peers that are sent what is sent for a tab
        of *user* (:meth:`_clients_of_locked`) which addressed the tab:
        a stream does, as a local client does, and no browser
        (:meth:`register_local_tab`).

        Args:
            tab_id: The frontend tab id.
            user: Whose tab that is, asked before the lock was taken: a
                guest's address, ``""`` for the owner.
        """
        if tab_id in self._unshown_runs:
            return []
        addressed = self._addressed_by_locked(tab_id)
        return [
            endpoint
            for endpoint in self._clients_of_locked(user, self._remote_clients, tab=True)
            if endpoint in addressed
        ]

    def _addressed_by_locked(self, tab_id: str) -> set[ServerConnection | None]:
        """Under ``_ws_lock``: the peers whose connection addressed *tab_id*.

        Local clients and streams (:meth:`register_local_tab`); ``None``
        stands for a connection that is bound to no peer any more.
        """
        return {
            self._conn_endpoints.get(conn_id)
            for conn_id, tabs in self._local_tab_sets.items()
            if tab_id in tabs
        }

    def _local_clients_for_tab(self, tab_id: str) -> list[ServerConnection]:
        """Local clients that receive a task event copy stamped *tab_id*.

        Peers that never addressed a tab keep receiving every copy of
        the owner's tabs.  A
        headless peer that addressed only OTHER tabs (a ``run_agent``
        or benchmark client driving its own ``api-…`` tab) is skipped:
        sending every streamed token of every task to dozens of such
        clients multiplied the event loop's work by the number of
        clients and starved it (drain timeouts dropped clients).

        A tab that is not the owner's goes to the peers that addressed
        it and to no other: a program that named no tab is the owner's,
        and what a guest's task writes is not the owner's to read.  The
        program that runs a guest's scheduled task or sub-agent named
        the tab it runs in.

        Args:
            tab_id: The frontend tab id the copy is stamped with.

        Returns:
            The connections to schedule the copy on.
        """
        # Whose tab is asked before ``_ws_lock`` is taken, never under
        # it: see ``_send_to_ws_clients``.
        user = self.tab_user(tab_id)
        return locked_call(self._ws_lock, self._local_clients_for_tab_locked, tab_id, user)

    def _local_clients_for_tab_locked(self, tab_id: str, user: str) -> list[ServerConnection]:
        """``_local_clients_for_tab`` under ``_ws_lock``.

        Args:
            tab_id: The frontend tab id the copy is stamped with.
            user: Whose tab that is, asked before the lock was taken: a
                guest's address, ``""`` for the owner.
        """
        addressed: set[Any] = set()
        skip: set[Any] = set()
        for conn_id, tabs in self._local_tab_sets.items():
            endpoint = self._conn_endpoints.get(conn_id)
            if endpoint is None:
                continue
            if tab_id in tabs:
                addressed.add(endpoint)
            elif tabs:
                skip.add(endpoint)
        if user:
            return [w for w in self._local_clients if w in addressed]
        return [w for w in self._local_clients if w not in skip]

    def replay_conn_ids(self, tab_id: str) -> list[str]:
        """Return the ids of the connections a broadcast replay of *tab_id* reaches.

        Every remote browser and stream of the tab's user
        (:meth:`_is_sent_locked`: a machine's stream, when it stands
        for that user) that shows chat tabs, plus the local peers a
        task-event copy stamped *tab_id* goes to
        (:meth:`_local_clients_for_tab`: of a guest's tab, the ones
        that addressed it); a daemon-link peer is never
        one.  A ``ready`` that seeded the
        empty registry replays the seeded tabs to each of them
        separately, connection-scoped, so every replay refreshes the
        tab against the registry as it is when the replay runs
        instead of publishing the ready's stale snapshot (V8-F1).

        Args:
            tab_id: The frontend tab the replay is stamped with.
        """
        user = self.tab_user(tab_id)  # before ``_ws_lock``: see ``_send_to_ws_clients``
        with self._ws_lock:
            recipients = {
                *self._clients_of_locked(user, self._remote_clients, tab=True),
                *self._local_clients_for_tab_locked(tab_id, user),
            }
            return [
                conn_id for conn_id, endpoint in self._conn_endpoints.items()
                if endpoint in recipients
            ]

    def register_local_tab(self, conn_id: str, tab_id: str) -> None:
        """Record the local connection *conn_id*'s interest in *tab_id*.

        Interest is what a local command's ``tabId`` proves: this peer
        addressed the tab.  Task-event copies stamped with other tabs
        are then withheld from the peer (see
        :meth:`_local_clients_for_tab`).  The per-connection set lives
        only here, in ``_local_tab_sets``, under the printer lock.

        The peer of a registered machine's daemon (its stream) stands
        for the tab's user from then on (:meth:`_is_sent_locked`): the
        command that named the tab was admitted as that user's, and
        the tab was made that user's before it was (``ServerApi.dispatch``).

        Args:
            conn_id: The local connection's id.
            tab_id: The frontend tab id seen on a local command.
        """
        user = self.tab_user(tab_id)  # before ``_ws_lock``: see ``_send_to_ws_clients``
        with self._ws_lock:
            self._local_tab_sets.setdefault(conn_id, set()).add(tab_id)
            self._stands_for_locked(conn_id, user)

    def _stands_for_locked(self, conn_id: str, user: str) -> None:
        """Under ``_ws_lock``: note that the connection *conn_id* stands for *user*.

        Only the peer of a registered machine's daemon stands for
        users (``_peer_users``): any other connection is its own
        user's for as long as it lives, and nothing is noted for it.
        Nor for that daemon's link, which stands for nobody whatever
        it asked: it shows no tab and no page, and is sent the answers
        to its requests alone.

        Args:
            conn_id: The connection a command of *user* was admitted
                on, or an answer that is *user*'s alone is sent to.
            user: A guest's address or the user of a tab kept for
                another daemon's guest, ``""`` for the owner.
        """
        endpoint = self._conn_endpoints.get(conn_id)
        if endpoint in self._peer_users and endpoint not in self._link_clients:
            self._peer_users[endpoint].add(user)

    def _of_a_machine_locked(self, conn_id: str) -> bool:
        """Under ``_ws_lock``: whether a registered machine's key admitted the connection *conn_id*.

        Such a connection is that machine's daemon's and no user's
        (:meth:`add_client`).

        Args:
            conn_id: A connection's id.
        """
        return self._conn_endpoints.get(conn_id) in self._peer_users

    def unregister_local_tabs(self, conn_id: str) -> set[str]:
        """Drop a disconnected local connection's local-tab registrations.

        Args:
            conn_id: The local connection's id.

        Returns:
            The tabs the connection had addressed.
        """
        with self._ws_lock:
            return self._local_tab_sets.pop(conn_id, set())

    def _clients_of_locked(
        self, user: str | None, clients: Iterable[ServerConnection], tab: bool = False,
    ) -> list[ServerConnection]:
        """Under ``_ws_lock``: those of *clients* that are sent what is *user*'s.

        Args:
            user: A guest's address, ``""`` for the owner, ``None`` for
                everybody.
            clients: Remote or daemon-link peers.
            tab: Whether the payload is sent for a chat tab: a peer
                that shows none (``_view_clients``) is left out,
                whoever it stands for.
        """
        return [
            ws for ws in clients
            if not (tab and ws in self._view_clients) and self._is_sent_locked(ws, user)
        ]

    def _is_sent_locked(self, ws: ServerConnection, user: str | None) -> bool:
        """Under ``_ws_lock``: whether the peer *ws* is sent what is *user*'s.

        The one rule of who is sent a tab's events and the events that
        name no tab, for every remote and daemon-link peer.  A peer is
        the user's whose credential admitted it: the guest's of a
        session token, else the owner's (the remote password, this
        machine's token).  The peer of a registered machine's daemon
        is nobody's by its admission (:meth:`add_client`): it is sent
        what is *user*'s only once it stands for *user*
        (``_peer_users``), so the daemon of another person, who is a
        guest here, is told nothing of this machine's owner or of
        another guest.  What is everybody's is the owner's to such a
        peer: it is said so on a machine of one user only
        (:meth:`_send_global`).

        Args:
            ws: A remote or daemon-link peer.
            user: A guest's address, ``""`` for the owner, ``None`` for
                everybody.
        """
        stands_for = self._peer_users.get(ws)
        if stands_for is not None:
            return (user or "") in stands_for
        return user is None or self._guests.get(ws, "") == user

    def connected_users(self) -> list[str]:
        """Return the owner (``""``) and then every guest with a peer connected."""
        return ["", *sorted(set(locked_call(self._ws_lock, self._guests.copy).values()))]

    def broadcast_to_user(self, user: str, event: dict[str, Any]) -> None:
        """Send *event*, which names no tab, to the clients of *user* only.

        The owner's clients are the browsers and daemon-link peers no
        guest's session token admitted and every local peer; a guest's
        are the peers that guest's tokens admitted.  The peer of a
        registered machine's daemon is a client of the users it stands
        for (:meth:`_is_sent_locked`).  Sent under ``delivery_lock``,
        as an event stamped with an empty tab is (:meth:`broadcast`).

        Args:
            user: A guest's address, or ``""`` for the owner.
            event: The event dictionary (a ``tabs_state``).
        """
        stamp_event_ts(event)
        locked_call(
            self.delivery_lock, self._send_to_user, user, json.dumps(event),
            event.get("type") not in OWN_PAGES_EVENT_TYPES,
        )

    def _send_to_user(self, user: str, data: str, links: bool = True) -> None:
        """Send a payload that names no tab to the peers of *user* only.

        Args:
            user: A guest's address, or ``""`` for the owner.
            data: The JSON payload (already encoded with ``json.dumps``).
            links: Whether the daemon-link peers of *user* get it too
                (not one of :data:`OWN_PAGES_EVENT_TYPES`).
        """
        for endpoint in locked_call(
            self._ws_lock, self._clients_of_locked, user, self._remote_clients,
        ):
            self._schedule_send(endpoint, data)
        if links:
            self._send_to_link_clients(data, user)
        if not user:
            self._send_to_local_clients(data)

    def _send_global(self, event: dict[str, Any], data: str) -> None:
        """Send an event that is stamped with no tab to those it is for.

        An event that names a chat tab (a ``subagentDone``, see
        :func:`~kiss.server.json_printer.named_tab`) goes to the
        browsers, the streams and the daemon-link peers of that tab's
        user and to the local peers (every
        one for a tab of the
        owner's, those that addressed it for another user's): it tells
        of the tab and of the
        task of a sub-agent of it (``openSubagentTab``), which no other
        user's link is to learn.  One of :data:`EVERYBODY_EVENT_TYPES`
        goes to every peer on a machine of one user; where the machine
        has guests, to the peers of the user the calling code runs for
        and of the users that one shares with
        (:func:`~kiss.server.access.nudged`).  Any other is its
        sender's: it goes to the
        peers of the guest whose
        command or task the calling code runs, and to the owner's (the
        browsers no guest's token admitted, the local and the
        daemon-link peers) when it runs for no guest.  Whatever is not
        a guest's own leaves through :meth:`_send_to_ws_clients`.
        The stream or link of a registered machine's daemon is a peer
        of the users it stands for, and of no other
        (:meth:`_is_sent_locked`): what this machine's browser opens,
        shows and closes (``openBrowserTab``, ``browserState``,
        ``closeBrowserTab``, ``browserError``), the owner's like any
        event that runs for no guest, reaches such a stream only once
        it stands for the owner, and such a link never.

        Args:
            event: The event, for its type and the tab it names.
            data: The event encoded with ``json.dumps``.
        """
        kind = event.get("type")
        links = kind not in OWN_PAGES_EVENT_TYPES
        about = named_tab(event)
        everybody = kind in EVERYBODY_EVENT_TYPES
        ctx = user_context.current()
        if everybody and not about:
            # Where the machine has more users than its owner, whoever the
            # sender shares with is told, and nobody else (``access.nudged``).
            audience = access.nudged(ctx.user if ctx is not None else "")
            if audience is not None:
                for user in audience:
                    self._send_to_user(user, data, links)
                return
        if ctx is not None and not about and not everybody:
            self._send_to_user(ctx.user, data, links)
            return
        self._send_to_ws_clients(data, about=about)
        if everybody and not about:
            for guest_user in self.connected_users()[1:]:
                self._send_to_user(guest_user, data, links=False)
        if links:
            # Whose tab is asked outside ``_ws_lock``, as in ``_send_to_ws_clients``.
            whose = self.tab_user(about) if about else None if everybody else ""
            self._send_to_link_clients(data, whose)

    def _send_to_local_clients(self, data: Payload, tab_id: str = "", about: str = "") -> None:
        """Send a pre-serialised JSON payload to local peers only.

        Local peers are Python clients that authenticated with the
        local token (``daemon_client`` runs).

        Args:
            data: The JSON payload (already encoded with ``json.dumps``)
                or a reserved replay slot that resolves to it.
            tab_id: The tab the payload is stamped with, when it is a
                task-event copy; only the peers that can show that tab
                receive it (see :meth:`_local_clients_for_tab`).  Empty
                for global events, which reach every peer.
            about: The chat tab a global event names
                (:func:`~kiss.server.json_printer.named_tab`).  What
                names a tab of the owner's reaches every peer; what
                names another user's tab (the tab of a sub-agent that
                opened or ended under it, with the task it runs)
                reaches the peers that addressed that tab, as the
                tab's own events do.
        """
        endpoints: Iterable[ServerConnection]
        # Whose tab is asked before ``_ws_lock`` is taken, never under
        # it: see ``_send_to_ws_clients``.
        guest = self.tab_user(about) if about and not tab_id else ""
        if tab_id:
            endpoints = self._local_clients_for_tab(tab_id)
        elif guest:
            endpoints = locked_call(
                self._ws_lock, self._local_clients_for_tab_locked, about, guest,
            )
        else:
            endpoints = locked_call(self._ws_lock, self._local_clients.copy)
        for endpoint in endpoints:
            self._schedule_send(endpoint, data)

    def _send_to_ws_clients(self, data: Payload, tab_id: str = "", about: str = "") -> None:
        """Send a pre-serialised JSON payload to the connected clients it is for.

        Factored out of :meth:`broadcast` so fan-out copies for
        subscribed viewer tab ids reuse the same dispatch and pending-
        future tracking as the primary broadcast.  Fans out to BOTH
        remote and local clients (:meth:`_queue_sends`;
        per-endpoint FIFO order is preserved by each endpoint's
        ``send_lock``).  Daemon-link peers
        are not clients in this sense: :meth:`broadcast` sends them
        global events through :meth:`_send_to_link_clients` and
        nothing else.  A payload that names no tab reaches no guest's
        browser from here: :meth:`_send_global` sends the guests their
        share of it.

        The clients are picked and their sends queued in one step
        (:meth:`_queue_sends`), under one hold of ``_ws_lock`` and
        one mark against an injected Stop (:meth:`_schedule_send`):
        this runs once per streamed token and viewer tab, and a hold
        to pick the remote peers, one to pick the local ones, and a
        hold and a mark per send kept the task thread busy after it
        had woken the event loop, which waits for the interpreter
        meanwhile (with four viewers of a tab the loop began to
        write some 7 us later).  A Stop injected into the calling
        task thread meanwhile is therefore raised once the payload
        is queued for all of its clients, not between two of them:
        microseconds later, and the clients of a tab have been sent
        the same events.

        Args:
            data: The JSON payload (already encoded with ``json.dumps``)
                or a reserved replay slot that resolves to it.
            tab_id: The stamped tab of a task-event copy (empty for
                global events); local delivery is narrowed to the
                peers that can show it, remote delivery to the
                browsers of its user.
            about: The chat tab a payload stamped with none names
                (:func:`~kiss.server.json_printer.named_tab`, a
                ``tabMachine``): remote
                delivery is narrowed to the browsers of its user, and
                local delivery to every peer for a tab of the owner's,
                to the peers that addressed it for another user's tab.
        """
        tab = tab_id or about
        # Whose tab is asked before ``_ws_lock`` is taken, never under
        # it: the tab registry's lock is held around a send by
        # ``RemoteTabs._end_stream``.
        user = self.tab_user(tab) if tab else ""
        tool_interrupt.call_without_injection(self._hand_off_sends, data, tab_id, about, user)

    def _hand_off_sends(self, data: Payload, tab_id: str, about: str, user: str) -> None:
        """:meth:`_send_to_ws_clients`, on a thread that raises no injected Stop meanwhile."""
        loop = self._loop
        if loop is None or not loop.is_running():
            return
        for endpoint, backlog in locked_call(
            self._ws_lock, self._queue_sends, loop, data, tab_id, about, user,
        ):
            self._drop_backlogged(loop, endpoint, backlog)

    def _queue_sends(
        self, loop: asyncio.AbstractEventLoop, data: Payload, tab_id: str, about: str, user: str,
    ) -> list[tuple[ServerConnection, int]]:
        """Under ``_ws_lock``: queue *data* for each client it is for, the remote peers first.

        Remote peers are browsers, the owner's (password-authenticated,
        or on this machine) and the guests' (admitted with a session
        token), and the streams of the daemons that have this machine
        registered.  A browser mirrors the chat tabs of its user: what
        is sent for a tab reaches the browsers of the tab's user and
        the machines' streams that stand for that user
        (:meth:`_is_sent_locked`; the daemon of each relays the frames
        of its own tab) and show chat tabs (a stream of this machine's
        terminals and browser pages said that it shows none, see
        :meth:`add_client`).  Any other payload reaches the owner's
        browsers and the machines' streams that stand for the owner,
        and no guest: what a guest is sent that names no tab is sent
        to that guest (:meth:`_send_to_user`).  Who is sent it is
        asked of every peer for every payload: no answer is kept.

        Then the local peers: those that can show the tab of a
        task-event copy (:meth:`_local_clients_for_tab`); those that
        addressed the tab that any other payload names, when that tab
        is not the owner's; every one for a payload that names a tab
        of the owner's or none.  They are picked once the sends of the
        remote peers are queued: the first of those wakes the event
        loop, and what the task thread does before the wake-up delays
        the frame more than what it does while the loop thread wakes.

        Args:
            loop: The event loop the sends run on.
            data: The payload (:meth:`_send_to_ws_clients`).
            tab_id: The tab a task-event copy is stamped with; empty
                for any other payload.
            about: The chat tab a payload stamped with none names;
                empty when it names none.
            user: Whose chat tab the payload is sent for; ``""`` for
                the owner's and for a payload sent for no tab.

        Returns:
            The clients that had too much queued for them already
            (:attr:`_max_send_backlog`), each with that backlog.
        """
        tab = tab_id or about
        remote = self._clients_of_locked(user, self._remote_clients, bool(tab))
        backlogged = self._queue_for(loop, data, remote)
        local: Iterable[ServerConnection] = self._local_clients
        if tab_id or user:
            local = self._local_clients_for_tab_locked(tab, user)
        return backlogged + self._queue_for(loop, data, local)

    def _queue_for(
        self, loop: asyncio.AbstractEventLoop, data: Payload, clients: Iterable[ServerConnection],
    ) -> list[tuple[ServerConnection, int]]:
        """Under ``_ws_lock``: queue *data* for each of *clients*; return the backlogged ones."""
        backlogged = []
        for endpoint in clients:
            backlog = self._queue_send(loop, endpoint, data, False, "")
            if backlog is not None and backlog > self._max_send_backlog:
                backlogged.append((endpoint, backlog))
        return backlogged

    def _send_to_link_clients(self, data: str, user: str | None = None) -> None:
        """Send a global event to the daemon-link peers of *user*.

        Called by :meth:`broadcast` for an event with no task id or
        with an explicit empty ``tabId`` stamp only; a task-event copy
        never reaches a link peer, which wants just the replies to its
        own requests.  A link is its user's: the guest's whose session
        token admitted it, else the owner's.  The link of a registered
        machine's daemon is a peer of the users it stands for
        (:meth:`_is_sent_locked`): as a rule of nobody, since no tab
        that a link names is noted for it, so it is sent the replies
        to its requests and no more.

        Args:
            data: The JSON payload (already encoded with ``json.dumps``).
            user: A guest's address, ``""`` for the owner, ``None`` for
                everybody.
        """
        for endpoint in locked_call(
            self._ws_lock, self._clients_of_locked, user, self._link_clients,
        ):
            self._schedule_send(endpoint, data)

    def _reserve_replay_send(
        self, slot: ConcurrentFuture[str], conn_id: str, tab_id: str,
    ) -> None:
        """Schedule a replay's sends now, with the payload supplied later.

        Each recipient's send takes its FIFO place at once and waits
        for *slot* (see :meth:`_locked_send`), so sends scheduled
        afterwards follow the replay while the payload is built
        outside ``delivery_lock``.  Recipients are the requesting
        connection, or (:meth:`replay_conn_ids`) every remote browser
        of the tab's user and the local peers that can show *tab_id*:
        a ``daemon_client``
        run driving another tab gets no transcript, which with dozens
        of such runs and a fan-out's sub-agent transcripts kept the
        event loop busy for most of a minute.  The caller owns *slot*
        and cancels it if the payload never comes.

        Args:
            slot: The future the serialised replay is set on.
            conn_id: Connection the replay is scoped to, or ``""``.
            tab_id: The tab the replay is stamped with.
        """
        if conn_id:
            self._send_to_conn(conn_id, slot)
        else:
            self._send_to_ws_clients(slot, tab_id)

    def _send_to_conn(
        self, conn_id: str, data: Payload, ahead: bool = False, user: str = "",
    ) -> None:
        """Send a pre-serialised JSON payload to ONE connection.

        Used by :meth:`broadcast` for request/reply events stamped
        with the requesting connection's ``connId``: the reply must
        reach only the browser tab that issued the request, never its
        sibling tabs.

        Args:
            conn_id: The connection id registered via :meth:`bind_conn`.
            data: The JSON payload (already encoded with ``json.dumps``)
                or a reserved replay slot that resolves to it.
            ahead: Send it ahead of the payloads queued for the
                connection (:data:`URGENT_REPLY_TYPES`).
            user: The user the payload is meant for (the event's
                ``connUser``), empty when it names none: it is not
                written once the connection is another user's
                (:meth:`_locked_send`).
        """
        endpoint = locked_call(self._ws_lock, self._conn_endpoints.get, conn_id)
        if endpoint is None:
            return
        self._schedule_send(endpoint, data, ahead, user)

    def send_lock(self, endpoint: Any) -> FifoSendLock:
        """Return the per-endpoint lock serialising outbound sends.

        Every code path that writes to *endpoint* — the broadcast
        fan-out in :meth:`_schedule_send` and the direct replies
        (:meth:`_locked_send`) — must acquire this lock so payloads
        reach the wire in send-start order even when an earlier
        ``send()`` is suspended on write backpressure.

        Args:
            endpoint: The client connection the payload targets.

        Returns:
            The (lazily created) :class:`FifoSendLock` for *endpoint*.
        """
        return locked_call(self._ws_lock, self._send_lock_locked, endpoint)

    def _send_lock_locked(self, endpoint: Any) -> FifoSendLock:
        """``send_lock`` under ``_ws_lock``: the lock is kept only for a registered endpoint."""
        lock = self._send_locks.get(endpoint)
        if lock is None:
            lock = FifoSendLock()
            if endpoint in self._pending_sends:
                self._send_locks[endpoint] = lock
        return lock

    def queued_sends(self, endpoint: Any) -> list[ConcurrentFuture[None]]:
        """Return the sends queued for *endpoint* that are not done yet.

        A send queued for a client (:meth:`_schedule_send`: what a
        command's handler says from its thread) takes its turn at the
        client's send lock when the loop starts it, one wake-up of the
        loop later (:meth:`_start_sends`), or several behind a queue
        of thousands; a send made on the loop (:meth:`_locked_send`: a
        direct reply) takes its turn at once.  A handler whose thread
        is done before the loop looks at it again never lets the loop
        run in between, so the direct reply to the client's next
        command was written ahead of what the handler had said.  The
        connection keeps what this returns when a command of its
        client has been handled (:meth:`RemoteAccessServer._ws_handler`),
        and the reply that tells the client that all before it has
        been said (the ``pong`` of
        :meth:`ServerApi.ping <kiss.server.sorcar.ServerApi.ping>`)
        waits for those sends (:meth:`sends_done`).  What is queued for
        the client later is nothing its earlier commands said, and is
        not waited for: the loop answers a ``ping`` between two slices
        of a queue of thousands (:meth:`_start_some_sends`).

        Args:
            endpoint: The client connection.
        """
        with self._ws_lock:
            return list(self._pending_sends.get(endpoint, ()))

    @staticmethod
    async def sends_done(sends: list[ConcurrentFuture[None]]) -> None:
        """On the event loop: wait until each of *sends* is done (:meth:`queued_sends`).

        A send that failed, or was dropped with its client, is done too.

        Args:
            sends: Sends queued for one client.
        """
        unfinished = [asyncio.wrap_future(send) for send in sends if not send.done()]
        if unfinished:
            await asyncio.wait(unfinished)

    async def _locked_send(
        self, endpoint: ServerConnection, data: Payload | _Bundle, ahead: bool = False,
        user: str = "",
    ) -> None:
        """Send one payload to one endpoint under its FIFO send lock.

        A frame bigger than
        :data:`~kiss.agents.sorcar.local_endpoint.PART_CHARS` (a
        replayed transcript) goes out as separate ``part`` frames
        (:func:`~kiss.agents.sorcar.local_endpoint.frame_parts`) to a
        peer that joins them (``parts`` in :meth:`add_client`): a
        browser on a slow network sees each part land (its stale
        check would take a single big frame's minutes of silence for
        a dead socket).  Any other peer gets the frame whole, as
        before.  A transcript
        (:class:`~kiss.agents.sorcar.local_endpoint.Transcript`) goes
        to a peer that gathers slices (``slices`` in
        :meth:`add_client`) as its slices, one frame after the other,
        each in parts when it is bigger than one.  Between two parts
        or slices an urgent reply that is waiting
        for the lock (:data:`URGENT_REPLY_TYPES`, queued *ahead*) is
        let through (:meth:`FifoSendLock.let_ahead`).  An urgent reply
        bigger than a part (a ``history`` page of fifty long rows runs
        past one) takes the ordinary lane instead, in parts: the parts
        of two frames must never interleave, nor the slices of two
        transcripts (the joiners drop what
        they had gathered of one frame at another's part), and sent
        whole it was one frame of silence to the slow peer's stale
        check for the minutes it took (A21-2).

        Nothing is written to an endpoint that is :attr:`revoked` by
        the time its turn comes, a later part of a frame included; a
        part that waited for room is asked about again once it has it
        (:func:`_send_when_room`).

        Nor is anything written of a payload that names its *user* to
        an endpoint that is not that user's by the time its turn
        comes, a later part included.  An endpoint is the guest's
        whose session admitted it (:meth:`add_client`) and any other
        the owner's: whoever the machine is signed in as at that
        moment (:func:`users.owner <kiss.server.users.owner>`), who
        may be somebody else than when the payload was queued.  Each
        part is asked about right before it is written
        (:meth:`_closed_to`), a part that waited for room once it has
        it: a download or a long history of the user chat is such a
        payload, and is held for room like any other.

        Args:
            endpoint: The client connection to write to.
            data: The JSON payload (already encoded with ``json.dumps``),
                a reserved replay slot that resolves to it, or the
                bundle of frames this send was queued for
                (:meth:`_queue_send`), which frames join until its
                turn to write comes.
            ahead: Take the lock ahead of the waiters queued for it.
            user: The user the payload is meant for; empty when it
                names none, and then it is written whoever the
                endpoint's user is.
        """
        if (
            ahead and isinstance(data, str) and len(data) > local_endpoint.PART_CHARS
            and endpoint in self._parts_clients
        ):
            ahead = False
        lock = self.send_lock(endpoint)
        if not isinstance(data, _Bundle):
            # A frame queued from now on comes after this send: it must
            # not join a bundle that is ahead of it (_queue_send).
            locked_call(self._ws_lock, self._open_bundles.pop, endpoint, None)
        await lock.acquire(ahead)
        owned = True
        try:
            if isinstance(data, _Bundle):
                text = locked_call(self._ws_lock, self._take_bundle, endpoint, data)
            elif isinstance(data, ConcurrentFuture):
                # A reserved replay slot (``replay_snapshot``): hold this
                # endpoint's FIFO place until the payload is set (or the
                # slot is cancelled, which raises ``CancelledError``).
                # Shielded so a disconnect cancelling this send cannot
                # cancel the slot shared with the other recipients.
                text = await asyncio.shield(asyncio.wrap_future(data))
            else:
                text = data
            frames = (
                text.slices
                if isinstance(text, local_endpoint.Transcript) and endpoint in self._slice_clients
                else [text]
            )
            parts = (
                [part for frame in frames for part in local_endpoint.frame_parts(frame)]
                if endpoint in self._parts_clients and not ahead else [text]
            )
            # A later part waits for the peer to take the earlier ones
            # (``_PART_ROOM_BYTES``): an urgent reply then lands behind
            # about two parts, not behind megabytes the transport and
            # the kernel buffered.  A peer on this machine (a
            # ``daemon_client`` run, a page opened at the loopback
            # address; both uncompressed) has no slow link and is not
            # held: a part is more than the room on its own, so every
            # one waited for a look, at several times the transfer.
            paced = endpoint not in self._local_clients and endpoint not in self._near_clients
            for index, part in enumerate(parts):
                if index:
                    await self._turn_for_parts()
                if index and lock.ahead_waiting:
                    owned = False
                    # A cancel while waiting (the peer went away) leaves
                    # the lock to its owner: ``let_ahead`` passes a lock
                    # handed back meanwhile on, and ``owned`` stays False.
                    await lock.let_ahead()
                    owned = True
                if self._closed_to(endpoint, user) or not await self._timed_send(
                    endpoint, part, when_room=paced and index > 0, user=user,
                ):
                    return
        finally:
            if owned:
                lock.release()

    async def _turn_for_parts(self) -> None:
        """On the event loop: wait until a later part of a long frame may be written.

        A part the socket takes at once is written within the step of
        its send's task, and so is the next: the parts of a transcript,
        each compressed and encrypted as it is written (2 to 3 ms for
        one to a remote page, a sealing for one to a machine), kept
        the event loop for a quarter of a second, and with it every
        other client's frames and every timer.  So the parts of all
        long frames together are written for :data:`_SEND_SLICE_S`,
        and then the loop gets a turn (no timer: its sockets and
        whatever is ready, then the next part).  The sends whose slice
        is over take the next ones in the order they asked: several
        viewers of one transcript share the loop, and one slice, not
        one for each, lies between two looks at the sockets.  A long
        frame that starts while no slice is open has its first part
        written at once and the turn of the loop before its second.
        """
        loop = asyncio.get_running_loop()
        if self._parts_loop is not loop:
            # The turns of a loop that is gone are nobody's.
            self._parts_loop, self._parts_turn, self._parts_until = loop, asyncio.Lock(), 0.0
        if loop.time() < self._parts_until:
            return
        async with self._parts_turn:
            # The send that held the lock before may have opened a
            # slice it did not use up.
            if loop.time() >= self._parts_until:
                await asyncio.sleep(0)
                self._parts_until = loop.time() + _SEND_SLICE_S

    def _closed_to(self, endpoint: ServerConnection, user: str) -> bool:
        """Return whether *endpoint* is to be sent nothing of a payload meant for *user* right now.

        An endpoint that is :attr:`revoked` is sent nothing at all, and
        one that is another user's nothing that names *user*
        (:meth:`_locked_send` says whose an endpoint is).  The owner
        of a machine that is signed in nowhere has a name here as
        well (:data:`users.NOBODY <kiss.server.users.NOBODY>`): what
        was meant for that owner is not written once the machine is
        signed in as somebody.

        Args:
            endpoint: The client connection.
            user: The user the payload is meant for; empty when it names none.
        """
        if self.revoked and self.revoked(endpoint):
            return True
        return bool(user) and user != (
            self._guests.get(endpoint) or users.owner() or users.NOBODY
        )

    def _schedule_send(
        self, endpoint: ServerConnection, data: Payload, ahead: bool = False, user: str = "",
    ) -> None:
        """Schedule one payload send to one endpoint on the event loop.

        Shared by the sends to one kind of client
        (:meth:`_send_to_local_clients`, :meth:`_send_to_link_clients`,
        :meth:`_send_to_user`) and :meth:`_send_to_conn` (targeted
        reply); :meth:`_send_to_ws_clients` queues a payload for all
        of its clients in one such step.  ``endpoint`` is the
        client's :class:`ServerConnection`.  The resulting future is
        tracked in ``_pending_sends`` (M8) so a stuck/slow peer's
        pending sends can be cancelled when the client disconnects.
        A peer with more than :attr:`_max_send_backlog` characters
        already queued (:data:`_SEND_BACKLOG_MAX_CHARS`) is dropped.

        A Stop injected into the calling task thread is raised once the
        send is handed over
        (:func:`~kiss.core.tool_interrupt.call_without_injection`): the
        send's future is the standard library's, whose lock the event
        loop takes as well, to complete the send and to hear of its
        cancelling.  A Stop raised where the sender had just taken
        that lock (to register the send's completion) kept it held by
        a thread that unwound, and the loop then waited for it for
        good, with every connection of the daemon.  Nor does a Stop
        come between the steps of the queueing: the wake-up of the
        loop for a send, the send put into the outbox and counted
        for its client (:meth:`_queue_send`).

        Args:
            endpoint: The client connection to write to.
            data: The JSON payload (already encoded with ``json.dumps``)
                or a reserved replay slot that resolves to it.
            ahead: Send it ahead of the payloads queued for the
                endpoint (:meth:`_locked_send`).
            user: The user the payload is meant for, empty when it
                names none (:meth:`_locked_send`).
        """
        tool_interrupt.call_without_injection(self._hand_off_send, endpoint, data, ahead, user)

    def _hand_off_send(
        self, endpoint: ServerConnection, data: Payload, ahead: bool, user: str,
    ) -> None:
        """:meth:`_schedule_send`, on a thread that raises no injected Stop meanwhile."""
        loop = self._loop
        if loop is None or not loop.is_running():
            return
        backlog = locked_call(self._ws_lock, self._queue_send, loop, endpoint, data, ahead, user)
        if backlog is not None and backlog > self._max_send_backlog:
            self._drop_backlogged(loop, endpoint, backlog)

    def _drop_backlogged(
        self, loop: asyncio.AbstractEventLoop, endpoint: ServerConnection, backlog: int,
    ) -> None:
        """Drop *endpoint*, which had too much queued for it when one more send was queued.

        Args:
            loop: The event loop the sends run on.
            endpoint: The client connection the send was queued for.
            backlog: The characters that were queued for it already.
        """
        logger.warning("Dropping a client that has %d characters queued for it", backlog)
        # On the loop, like every other removal: this may be a task
        # thread, where the removal's plain ``with`` on the lock
        # could leak it to an injected Stop.
        with contextlib.suppress(RuntimeError):  # the loop closed meanwhile
            loop.call_soon_threadsafe(self._drop_client, endpoint)

    def _queue_send(
        self, loop: asyncio.AbstractEventLoop, endpoint: ServerConnection, data: Payload,
        ahead: bool, user: str,
    ) -> int | None:
        """Under ``_ws_lock``: queue *data* for *endpoint*, as a send of its own or in a bundle.

        A frame for a client that takes bundles (:meth:`add_client`)
        joins the send queued last for that client while that send has
        not begun to write and has room
        (:data:`~kiss.agents.sorcar.local_endpoint.BUNDLE_CHARS`): no
        wake-up of the event loop, no task, no frame of its own.  The
        order of what the client receives is the order of the queueing,
        as before: a bundle is in the place of its first frame, and a
        frame joins it only while nothing else was queued for the
        client since.  So whatever cannot join ends the bundle: a
        replay slot, an urgent reply (*ahead*), a payload meant for a
        *user* (it is asked about on its own right before it is
        written), a frame with a line break in it, one too big, and
        every send that enters the client's queue on the event loop
        (:meth:`_locked_send`).  The send is queued under the lock a
        joining frame takes, so no frame joins a bundle that another
        producer's send was queued ahead of.  A sender that is not
        busy queues one frame at a time: a bundle of one, written as
        the frame it is, not a moment later than before.

        A send of its own goes to the event loop in the outbox: the
        list of the sends queued since the loop was last woken, which
        that wake-up starts in the order of the queueing
        (:meth:`_start_sends`).  The first send of an outbox wakes the
        loop, at once: before the send itself is made and put into
        the outbox.  The loop thread takes tens of microseconds to
        wake up, so what the producer does meanwhile delays the frame
        less than the same work done before the wake-up, and the loop
        takes the outbox under the lock this method is called under,
        so it finds the send in it.  One queued before the loop has
        taken the outbox (for the next viewer of the same event, by another
        producer) joins the list and wakes nothing: a wake-up is a
        write to the loop's self-pipe, and once the loop thread is up
        and waits for the interpreter, each further write of the
        producer hands the interpreter over and back.  An outbox is
        the loop's that was woken for it: a printer that is given
        another loop opens a new one.

        Returns:
            The backlog that was ahead of *data*, or None when it was
            dropped: the endpoint unregistered or the loop closed.
        """
        payload: Payload | _Bundle
        if (
            isinstance(data, str) and not ahead and not user
            and endpoint in self._bundle_clients
            and len(data) <= local_endpoint.BUNDLE_CHARS and "\n" not in data
        ):
            bundle = self._open_bundles.get(endpoint)
            if (
                bundle is not None
                and bundle.chars + 1 + len(data) <= local_endpoint.BUNDLE_CHARS
            ):
                waiting = self._send_backlog.get(endpoint, 0)
                bundle.frames.append(data)
                bundle.chars += 1 + len(data)
                bundle.joined += len(data)
                self._send_backlog[endpoint] = waiting + len(data)
                return waiting
            payload = _Bundle(data)
        else:
            self._open_bundles.pop(endpoint, None)
            payload = data
        outbox = self._outbox
        if outbox is None or self._outbox_loop is not loop:
            outbox = []
            try:
                loop.call_soon_threadsafe(self._start_sends, outbox)
            except RuntimeError:
                # The loop closed under the hand-off: the send is dropped.
                logger.debug("Failed to send to client", exc_info=True)
                return None
            self._outbox, self._outbox_loop = outbox, loop
        # A replay's text is not counted; see _SEND_BACKLOG_MAX_CHARS.
        charge = _SEND_OVERHEAD_CHARS + (len(data) if isinstance(data, str) else 0)
        fut: ConcurrentFuture[None] = ConcurrentFuture()
        outbox.append((fut, contextvars.copy_context(), endpoint, payload, ahead, user))
        backlog = self._track_pending_send(endpoint, fut, charge)
        if backlog is None:
            fut.cancel()
        elif isinstance(payload, _Bundle):
            self._open_bundles[endpoint] = payload
            fut.add_done_callback(partial(self._discard_bundle, endpoint, payload))
        return backlog

    def _start_sends(self, outbox: list[_QueuedSend]) -> None:
        """On the event loop, woken for *outbox*: start its sends, in the order of the queueing.

        Each send runs at once, in the context of the thread that
        queued it, up to its first wait: a frame the socket takes at
        once, which is nearly every one, is written within this one
        callback, and its future is done before the next send starts.
        A send that waits for nothing is made in plain calls
        (:meth:`_sent_at_once`); any other is an eager task.
        ``asyncio.run_coroutine_threadsafe``, which
        handed each send over before, made the task in such a callback
        and ran its first step one turn of the loop later.  A send that
        has to wait (for its client's send lock, for its socket) goes
        on as a task of the loop, tied to its future as that function
        ties the two.  A send whose future was cancelled meanwhile
        (its client left, :meth:`remove_client`) is not started.

        Args:
            outbox: The sends the wake-up was for; closed here, so a
                send queued from now on wakes the loop again.
        """
        # Under the producers' lock: the send that woke the loop is put
        # into the outbox after the wake-up, in the same hold of the
        # lock (``_queue_send``), so it is in the outbox by now.
        with self._ws_lock:
            self._outbox = None
        loop = asyncio.get_running_loop()
        if self._unstarted_loop is not loop:
            # What a loop that is gone had not started is dropped, as
            # an outbox that loop never took is.
            self._unstarted = collections.deque()
            self._unstarted_loop = loop
            self._starting_later = False
        self._unstarted.extend(outbox)
        if not self._starting_later:
            self._start_some_sends()

    def _start_some_sends(self) -> None:
        """On the event loop: start the sends it has taken, oldest first, for one slice of time.

        A producer that outruns the loop (a flood of events to a TLS
        client: the loop compresses and encrypts what the producer
        only queues) leaves it outboxes of thousands of sends, and
        starting one of those in a single callback kept the loop from
        everything else for half a second: no other client's frame was
        read, no timer ran.  After :data:`_SEND_SLICE_S` the rest is
        left for the loop's next turn, behind what became ready
        meanwhile; the sends that arrive until then queue behind it,
        so the order of the queueing holds.
        """
        self._starting_later = False
        loop = asyncio.get_running_loop()
        unstarted = self._unstarted
        until = loop.time() + _SEND_SLICE_S
        while unstarted:
            fut, context, endpoint, payload, ahead, user = unstarted.popleft()
            if fut.cancelled():
                continue
            if isinstance(endpoint, _HeadAwareServerConnection) and context.run(
                self._sent_at_once, endpoint, payload, user,
            ):
                if fut.set_running_or_notify_cancel():
                    fut.set_result(None)
            else:
                task = asyncio.Task(
                    self._locked_send(endpoint, payload, ahead, user),
                    loop=loop, context=context, eager_start=True,
                )
                if task.done():
                    _settle_send(fut, task)
                else:
                    task.add_done_callback(partial(_settle_send, fut))
                    fut.add_done_callback(partial(_cancel_send, task))
            if unstarted and loop.time() >= until:
                self._starting_later = True
                loop.call_soon(self._start_some_sends)
                return

    def _sent_at_once(
        self, endpoint: _HeadAwareServerConnection, payload: Payload | _Bundle, user: str,
    ) -> bool:
        """On the event loop: make the send of *payload* where it waits for nothing.

        :meth:`_locked_send` waits for the endpoint's send lock, for a
        replay slot, between the parts of a long frame and for the
        socket.  The send of a short frame to an endpoint whose send
        lock is free and whose connection has nothing unsent waits for
        none of them: it is what that method does between two waits,
        done here in the same order in plain calls, with no task, no
        coroutine of the four a send runs through and no lock taken
        that nothing can ask for meanwhile.  At 200 events a second
        those were a good part of what the event loop did for a frame.

        Args:
            endpoint: The client connection to write to.
            payload: What the send was queued with (:meth:`_queue_send`).
            user: The user the payload is meant for, empty when it
                names none (:meth:`_locked_send`).

        Returns:
            True when the send is over: the frame was written, or the
            endpoint is closed to it (:meth:`_closed_to`), or the
            endpoint was dropped because the frame could not be
            written (:meth:`_timed_send`) or the endpoint not be
            asked about.  False when :meth:`_locked_send` has to
            make it.
        """
        text = locked_call(self._ws_lock, self._frame_at_once, endpoint, payload)
        if text is None:
            return False
        try:
            return self._closed_to(endpoint, user) or endpoint.write_at_once(text)
        except Exception:
            logger.debug("Failed to write to client", exc_info=True)
            self._drop_client(endpoint)
            return True

    def _frame_at_once(
        self, endpoint: ServerConnection, payload: Payload | _Bundle,
    ) -> str | None:
        """Under ``_ws_lock``: the frame of a send that is *endpoint*'s turn now, if it is short.

        The frame is taken as :meth:`_locked_send` takes it once it
        owns the send lock: a bundle is closed, and any other payload
        closes the bundle that is open for the endpoint.

        Returns:
            The frame; None when the send has to wait for the
            endpoint's send lock or for a replay slot, or its frame
            is not a short one (:data:`_AT_ONCE_CHARS`: far less than
            what goes in parts or slices).
        """
        lock = self._send_locks.get(endpoint)
        if lock is not None and lock.locked:
            return None
        if isinstance(payload, _Bundle):
            if payload.chars > _AT_ONCE_CHARS:
                return None
            return self._take_bundle(endpoint, payload)
        if not isinstance(payload, str) or len(payload) > _AT_ONCE_CHARS:
            return None
        self._open_bundles.pop(endpoint, None)
        return payload

    def _discard_bundle(
        self, endpoint: ServerConnection, bundle: _Bundle, fut: ConcurrentFuture[None],
    ) -> None:
        """Completion callback of a bundle's send: the frames that joined are no backlog now."""
        locked_call(self._ws_lock, self._untrack_bundle, endpoint, bundle)

    def _untrack_bundle(self, endpoint: ServerConnection, bundle: _Bundle) -> None:
        """Under ``_ws_lock``: uncharge the frames that joined *bundle*, whose send ended.

        Nothing can join it by now: the send closed it when its turn
        to write came (:meth:`_take_bundle`), and a send that ended
        before that was cancelled by :meth:`remove_client`, which
        closed it first.
        """
        if endpoint in self._pending_sends:
            self._send_backlog[endpoint] = self._send_backlog.get(endpoint, 0) - bundle.joined

    def _take_bundle(self, endpoint: ServerConnection, bundle: _Bundle) -> str:
        """Under ``_ws_lock``: close *bundle*, whose send writes now, and return its frame."""
        if self._open_bundles.get(endpoint) is bundle:
            del self._open_bundles[endpoint]
        frames = bundle.frames
        return frames[0] if len(frames) == 1 else local_endpoint.bundle_frame(frames)

    def _drop_client(self, endpoint: ServerConnection) -> None:
        """On the event loop: unregister *endpoint* and abort its transport, ending its handler."""
        self.remove_client(endpoint)
        endpoint.transport.abort()

    async def _timed_send(
        self, endpoint: ServerConnection, data: str, when_room: bool = False, user: str = "",
    ) -> bool:
        """Send *data* to *endpoint*, dropping a peer that stops reading.

        ``ServerConnection.send`` waits for the transport's write
        buffer to drain, so a peer that stops reading would otherwise
        hold its send lock forever while every later broadcast queued
        one more pending send for it without bound (the watchdog's
        15 s ping only detects a dead peer, not one that merely stops
        reading).  A peer whose socket takes nothing for
        :attr:`_send_timeout` seconds (:meth:`_send_while_draining`)
        is removed from both client sets and its transport aborted,
        which also ends its handler.

        Args:
            endpoint: The client connection to write to.
            data: One frame (already encoded with ``json.dumps``), or
                one part of a big one (:meth:`_locked_send`).
            when_room: Send it once the peer took the earlier parts
                (:func:`_send_when_room`): a later part of a big frame.
            user: The user the frame is meant for, empty when it names
                none; asked about once there is room (*when_room*).

        Returns:
            True when the peer took it; False when it was dropped, or
            closed to the frame (:meth:`_closed_to`) by the time there
            was room (*when_room*).
        """
        try:
            return await self._send_while_draining(endpoint, data, when_room, user)
        except Exception:
            logger.debug("Failed to write to client", exc_info=True)
            self._drop_client(endpoint)
            return False

    async def _send_while_draining(
        self, endpoint: ServerConnection, text: str, when_room: bool = False, user: str = "",
    ) -> bool:
        """Send *text* to *endpoint*; give up once its socket took nothing for a whole deadline.

        ``ServerConnection.send`` hands the frame to the transport at
        once and then waits for the write buffer to drain, so a
        deadline on the send as a whole measured the frame's delivery,
        not the peer's reading: a part of 64 KiB outlasted the 30 s on
        a link slower than 2 KB/s though every byte of it was being
        read.  Here a :class:`_DrainWatch` timer looks at the peer's
        unsent bytes while the send is pending, a second apart (a
        quarter of the deadline when that is shorter), and aborts the
        transport once they did not shrink for the whole deadline, so
        a peer is given up on only when it read nothing for that long,
        however slow its link.

        A short frame for a connection of the daemon's with nothing
        unsent is written in a plain call
        (:meth:`_HeadAwareServerConnection.write_at_once`).  Any other
        send is started at once, as an eager task: a frame the
        socket takes at once, which is nearly every one, is written by
        the time the task is made, in no turn of the event loop of
        its own (a task and a waiter per frame that each took one
        made a stream of small deltas several times slower on Windows,
        where each turn is milliseconds) and under no watch (the
        timer that one arms and cancels was about a quarter of what
        the event loop did for a small frame before it wrote it).
        Only a send that has to wait for the write buffer is watched:
        it goes on as that task, and returns one turn of the loop
        later than a send awaited in place.

        Args:
            endpoint: The client connection to write to.
            text: One frame, or one part of a big one.
            when_room: Send *text* once the peer's unsent bytes are
                down to about one part (:func:`_send_when_room`).
            user: The user the frame is meant for, empty when it names
                none; asked about once there is room (*when_room*).

        Returns:
            True when *text* was sent; False when the endpoint was
            closed to the frame (:meth:`_closed_to`) by the time there
            was room (*when_room*).

        Raises:
            TimeoutError: When the peer's write buffer did not shrink
                for :attr:`_send_timeout` seconds.
        """
        transport = endpoint.transport
        if when_room:
            return await _await_while_draining(
                transport, _send_when_room(transport, endpoint, text, self._closed_to, user),
                self._send_timeout,
            )
        if isinstance(endpoint, _HeadAwareServerConnection) and endpoint.write_at_once(text):
            return True
        send = asyncio.Task(endpoint.send(text), eager_start=True)
        if send.done():
            send.result()
        else:
            await _await_while_draining(transport, send, self._send_timeout)
        return True

    def add_client(
        self, ws: ServerConnection, local: bool = False, link: bool = False,
        parts: bool = False, user: str = "", stream: bool = False, bundle: bool = False,
        near: bool = False, views: bool = False, slices: bool = False,
    ) -> None:
        """Register a WebSocket client for event broadcasting.

        A peer is the user's whose credential admitted it: the guest's
        of a session token (*user*), else the owner's (the remote
        password, this machine's token).  One that a registered
        machine's key admitted is that machine's daemon, and no user's:
        it speaks through the machine's sealed channel
        (:attr:`_HeadAwareServerConnection.channel`), names the user
        of each command it sends, and may be another person's.
        Whatever it says it is for, a link, a stream or nothing, it is
        sent only what is the users' it stands for
        (:meth:`_is_sent_locked`), and is no local peer.

        Args:
            ws: The WebSocket server connection to add.
            local: ``True`` for a token-authenticated local peer (a
                ``daemon_client`` run), which joins
                ``_local_clients``, and for a registered machine's
                connection; ``False`` for a remote,
                password-authenticated browser.
            link: ``True`` for another daemon's ``MachineLink`` request
                socket, whatever *local* says: it joins
                ``_link_clients`` instead and receives only the replies
                to its own requests and the global events of its user
                (:meth:`_is_sent_locked`), never a
                task-event copy (a transcript replayed by a history
                click on this daemon used to close such a socket with
                1009 and show this machine as unreachable).
            parts: ``True`` for a peer that joins the parts of a big
                frame (``"parts": true`` in its ``auth`` frame), which
                :meth:`_timed_send` then sends as separate ``part``
                frames; any other peer gets every frame whole.
            user: The guest whose session token admitted the peer;
                ``""`` for a peer of the owner.  Recorded in the step
                that makes the peer a recipient, so a guest is never
                sent a frame as the owner.
            stream: ``True`` for another daemon's stream of a chat tab
                (``"userBrowser"`` in its ``auth`` frame), which is sent
                what is sent for the tabs of its user and what names
                no tab and is that user's (:meth:`_is_sent_locked`; a
                machine's: of the users it stands for, so nothing
                until a command of it is admitted).  It joins
                ``_remote_clients`` whatever *local* says: a local
                peer that addressed a tab is sent no other tab's
                frames (:meth:`_local_clients_for_tab`), and a stream
                relays the tabs this daemon makes for its task as
                well (a sub-agent's, whose transcript was never
                offered to the page of a registered machine).
            bundle: ``True`` for a peer that takes several frames in one
                (``"bundle": true`` in its ``auth`` frame): the frames
                that queue for it while an earlier send has not begun
                go out as one bundle
                (:func:`~kiss.agents.sorcar.local_endpoint.bundle_frame`);
                any other peer gets every frame on its own.
            near: ``True`` for a page of this machine (a direct
                loopback peer admitted without a password): no link
                between it and the daemon is slow, so the parts of a
                big frame are written to it without waiting for room
                (:meth:`_locked_send`), as to a local peer.
            views: ``True`` for a peer that shows no chat tab
                (``"views": true`` in its ``auth`` frame: another
                daemon's stream of this machine's terminals and browser
                pages): nothing that is sent for a chat tab is sent to
                it (:meth:`_queue_sends`); a peer that does
                not say so is sent all that its kind is sent.
            slices: ``True`` for a peer that gathers the slices of a
                transcript (``"slices": true`` in its ``auth`` frame),
                which :meth:`_locked_send` then sends as such
                (:class:`~kiss.agents.sorcar.local_endpoint.Transcript`).
                Only a peer that joins *parts* as well is one: a slice
                can be bigger than a part.  Any other peer gets a
                transcript as it gets every big frame.
        """
        machine = isinstance(ws, _HeadAwareServerConnection) and ws.channel is not None
        with self._ws_lock:
            if user:
                self._guests[ws] = user
            elif machine:
                self._peer_users[ws] = set()
            if link:
                self._link_clients.add(ws)
            elif local and not stream and not machine:
                self._local_clients.add(ws)
            else:
                self._remote_clients.add(ws)
            if parts:
                self._parts_clients.add(ws)
            if bundle:
                self._bundle_clients.add(ws)
            if slices and parts:
                self._slice_clients.add(ws)
            if near:
                self._near_clients.add(ws)
            if views:
                self._view_clients.add(ws)
            self._pending_sends.setdefault(ws, set())

    def remove_client(self, ws: ServerConnection) -> None:
        """Remove a client (local or remote) and cancel its pending sends.

        Cancelling the futures of the pending sends (M8) ensures a
        permanently stuck send queue cannot keep the underlying
        coroutine alive after the peer is gone: a send that has not
        started is never started, one that waits is cancelled
        (:meth:`_start_sends`).  Safe to call for an already removed
        connection.

        Args:
            ws: The WebSocket server connection to remove.
        """
        with self._ws_lock:
            self._remote_clients.discard(ws)
            self._local_clients.discard(ws)
            self._link_clients.discard(ws)
            self._parts_clients.discard(ws)
            self._near_clients.discard(ws)
            self._view_clients.discard(ws)
            self._bundle_clients.discard(ws)
            self._slice_clients.discard(ws)
            self._open_bundles.pop(ws, None)
            self._guests.pop(ws, None)
            self._peer_users.pop(ws, None)
            pending = self._pending_sends.pop(ws, set())
            self._send_backlog.pop(ws, None)
            self._send_locks.pop(ws, None)
        for fut in pending:
            try:
                fut.cancel()
            except Exception:
                logger.debug("Failed to cancel pending send", exc_info=True)

    def is_connected(self, endpoint: ServerConnection) -> bool:
        """Return whether *endpoint* is a client that is still written what is sent to it.

        For the one answer that must reach whoever asked before the
        daemon acts on it (a machine says that it restarts, and then
        does): a write that fails takes the client out at once
        (:meth:`_timed_send`) while its connection may still read as
        open, a peer that hung up closes the connection at once while
        its handler still has to tidy up before it takes the client
        out (:meth:`remove_client`), and a session whose password is
        no longer in force is written nothing (:meth:`_closed_to`)
        until its watch closes it.  From any thread.

        Args:
            endpoint: The client connection.
        """
        with self._ws_lock:
            listed = endpoint in self._pending_sends and endpoint.state is State.OPEN
        return listed and not self._closed_to(endpoint, "")

    def bind_conn(self, conn_id: str, endpoint: ServerConnection) -> None:
        """Associate a connection id with its transport endpoint.

        Called by the connection handler when a client connects, so
        :meth:`broadcast` can route request/reply events (stamped
        with ``connId``) back to ONLY the requesting connection.

        Args:
            conn_id: The unique id stamped (as ``connId``) on every
                command from this connection.
            endpoint: The connection's :class:`ServerConnection`.
        """
        with self._ws_lock:
            self._conn_endpoints[conn_id] = endpoint

    def unbind_conn(self, conn_id: str) -> None:
        """Drop the connection-id → endpoint binding for a closed peer.

        Args:
            conn_id: The connection id registered via :meth:`bind_conn`.
        """
        with self._ws_lock:
            self._conn_endpoints.pop(conn_id, None)
            self._pages.pop(conn_id, None)

    def note_page(self, conn_id: str, lazy: bool) -> None:
        """Record how the chat page on *conn_id* loads transcripts.

        A page says so with its ``ready``, and stays that page for as
        long as it is connected.

        Args:
            conn_id: The connection the ``ready`` came on.
            lazy: The page loads transcripts in pieces (the ``ready``'s
                ``lazy``).
        """
        with self._ws_lock:
            self._pages[conn_id] = lazy

    def others_load_lazily(self, conn_id: str) -> bool:
        """Whether every chat page connected but *conn_id*'s loads transcripts in pieces.

        A replay that is broadcast is one frame for every page showing
        the tab, so it can only leave out what each of them knows to
        ask for (:mod:`kiss.server.lazy_replay`): a page of an older
        version would show a task without its panels.  Only pages
        count (the connections that sent a ``ready``): a
        ``daemon_client`` run reads the replays it asked for and no
        other, and a daemon relaying a tab to its own pages settles
        what they are sent itself (``ServerApi._settle_lazy`` there).

        Args:
            conn_id: The connection that asks for the replay.
        """
        with self._ws_lock:
            return all(lazy for other, lazy in self._pages.items() if other != conn_id)

    def _discard_pending_send(
        self, client: ServerConnection, charge: int, fut: ConcurrentFuture[None],
    ) -> None:
        """Remove a completed send future from the per-client pending set.

        Called via :meth:`concurrent.futures.Future.add_done_callback`
        once the wrapped coroutine finishes (or errors).  Keeps the
        :attr:`_pending_sends` set bounded so it does not grow without
        limit on a long-running healthy connection, and takes the
        send's *charge* off the client's backlog.

        """
        locked_call(self._ws_lock, self._untrack_pending_send, client, charge, fut)

    def _track_pending_send(
        self, endpoint: Any, fut: ConcurrentFuture[None], charge: int,
    ) -> int | None:
        """Under ``_ws_lock``: add *fut* to *endpoint*'s pending sends, *charge* to its backlog.

        The completion callback is registered here, under the lock: a
        sender held up between the two used to leave a send that had
        long finished counted against the next ones.  A send that
        finished already runs the callback at once (the lock is
        reentrant), so the charge is added after it.

        Returns the backlog that was ahead of this send, or None once
        the endpoint unregistered.
        """
        pending = self._pending_sends.get(endpoint)
        if pending is None:
            return None
        ahead = self._send_backlog.get(endpoint, 0)
        pending.add(fut)
        fut.add_done_callback(partial(self._discard_pending_send, endpoint, charge))
        self._send_backlog[endpoint] = self._send_backlog.get(endpoint, 0) + charge
        return ahead

    def _untrack_pending_send(
        self, client: Any, charge: int, fut: ConcurrentFuture[None],
    ) -> None:
        """Under ``_ws_lock``: forget *client*'s completed send *fut* and its *charge*."""
        pending = self._pending_sends.get(client)
        if pending is not None and fut in pending:
            pending.remove(fut)
            self._send_backlog[client] = self._send_backlog.get(client, 0) - charge


def _media_url(name: str) -> str:
    """Return a cache-busted URL for a packaged web media asset.

    The ``?v=`` value is a prefix of the sha256 of the file's CURRENT
    bytes: the file is stat'ed on every call and re-hashed whenever its
    :func:`_media_fingerprint` differs from the one last hashed.  A
    daemon keeps running across an in-place upgrade of the media files
    (the installer replaces them under the same paths), and
    ``chat.html`` is re-read on every request; a hash frozen at first
    use would pair the new page with the OLD ``main.css`` / ``main.js``
    on every browser whose service worker (media/sw.js, cache first
    for ``/media``) still holds the old URL — on a phone that showed up
    as the unstyled "Working directory" sheet stuck below the chat.

    Raises:
        FileNotFoundError: No media folder has the file, and none is
            away for the renames of an update
            (:func:`~kiss.server.helpers.media_looks`); or the file
            was replaced during every read of it
            (:func:`~kiss.server.helpers.read_media`).
    """
    for _ in media_looks():
        # The file as this module serves it (_read_media_file), then the
        # file of its private parts, where it has any.
        sources = [_media_path(name), *media_sources(name)[1:]]
        try:
            fingerprint = [_media_fingerprint(sources[0]), *map(_parts_fingerprint, sources[1:])]
        except FileNotFoundError:
            continue
        cached = _MEDIA_VERSION_CACHE.get(name)
        if cached is None or cached[0] != fingerprint:
            ver = hashlib.sha256(read_media(name, sources[0])).hexdigest()[:16]
            cached = (fingerprint, ver)
            _MEDIA_VERSION_CACHE[name] = cached
        return f"/media/{name}?v={cached[1]}"
    raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(MEDIA_DIR / name))


def _media_folders() -> list[Path]:
    """Return the folders this module serves media files from: the released one first.

    They are those of :func:`~kiss.server.helpers.media_dirs`, with
    this module's ``MEDIA_DIR`` as the released one.
    """
    return [MEDIA_DIR, *media_dirs()[1:]]


def _media_path(name: str) -> Path:
    """Return where the media file *name* is.

    Args:
        name: The file's path under a folder of :func:`_media_folders`.

    Returns:
        The file in the first folder that has it; where none has it,
        its path in the released folder, which is then no file.
    """
    for folder in _media_folders():
        if (folder / name).is_file():
            return folder / name
    return MEDIA_DIR / name


def _sound_urls() -> dict[str, str]:
    """Return the :func:`_media_url` of every sound the user can choose, by clip name.

    The clips are the ``media/sound-<name>.mp3`` files, which
    ``kiss.scripts.make_chat_sounds`` renders; ``media/kissSounds.js``
    knows the sound ``pop`` of the kind ``send`` as the clip
    ``send-pop``.  The two clips there were before there was a choice
    have entries of their own in the voice config
    (``chatSendAudioUrl``, ``chatReceiveAudioUrl``).
    """
    names: set[str] = set()
    for _ in media_looks():  # the list made while an update has a folder away lacks its clips
        names = {path.name for folder in _media_folders() for path in folder.glob("sound-*.mp3")}
    return {
        name.removeprefix("sound-").removesuffix(".mp3"): _media_url(name)
        for name in sorted(names)
    }


def _media_fingerprint(path: Path) -> tuple[int, int, int, int]:
    """Return a stat-based change fingerprint of a media file.

    ``(st_mtime_ns, st_ctime_ns, st_size, st_ino)``: a copy that
    preserves the source's mtime and size (``cp -p``, archive
    extraction) still moves ctime — which userspace cannot set — and
    an atomic rename-in-place replacement changes the inode.
    """
    st = path.stat()
    return (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino)


def _parts_fingerprint(path: Path) -> tuple[int, int, int, int] | None:
    """Return the :func:`_media_fingerprint` of a file of private parts, None once it is gone.

    An install removes the file under a running daemon after
    :func:`~kiss.server.helpers.media_sources` found it: the file then
    has no parts (``singularity.webapp.fragments``), so the URL is that
    of the released bytes rather than a failed page.
    """
    try:
        return _media_fingerprint(path)
    except FileNotFoundError:
        return None


_FONT_VARS_CSS = (
    # The type of the Claude apps (claude.ai's design system, which
    # Claude Code Desktop is built on).  Their own faces, Anthropic Sans
    # and Anthropic Mono, are proprietary web fonts, so these are the
    # fallback chains those apps declare after them: the platform system
    # font for the UI and the platform monospace for code.  13px is the
    # size of the app's sidebar and composer and the base of main.css's
    # type scale (the transcript's prose is one step up, 14px).
    "      --theme-font-size: 13px;\n"
    "      --theme-font-family: system-ui, -apple-system, "
    '"Segoe UI", Roboto, Helvetica, Arial, sans-serif;\n'
    "      --theme-editor-font-family: ui-monospace, SFMono-Regular, "
    'Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", '
    "monospace;\n"
)
"""The Claude apps' fallback font stacks as ``--theme-*`` variables."""

_DARK_THEME_CSS = (
    # The dark look, in cool blue-greys with blue and cyan as the only
    # brand hues: a blue-black canvas (#0b0f14) with panels one shade
    # up (#121820) and raised surfaces - composer, menus, dialogs - two
    # shades up (#1a212b); hairlines and hover fills are white at low
    # alpha instead of fixed greys, so they read the same on every
    # surface; text in three slate steps (#e7edf3, #93a1b0, #8391a0);
    # the accent blue (#4d9fff) for links, focus, selection and the
    # primary button; inline code in cyan (textPreformat-foreground).
    # Red and yellow are kept for errors and warnings only.  The
    # variable names are the ones the page's stylesheets and Monaco
    # already read.
    "      --theme-foreground: #e7edf3;\n"
    "      --theme-descriptionForeground: #93a1b0;\n"
    "      --theme-errorForeground: #ff5a5a;\n"
    "      --theme-icon-foreground: #b8c4d0;\n"
    "      --theme-focusBorder: #4d9fff;\n"
    "      --theme-editor-background: #0b0f14;\n"
    "      --theme-editor-foreground: #e7edf3;\n"
    "      --theme-editor-selectionBackground: #1d3d63;\n"
    "      --theme-editor-inactiveSelectionBackground: #232b36;\n"
    "      --theme-editor-selectionHighlightBackground: #4d9fff26;\n"
    "      --theme-editorLineNumber-foreground: #7a8696;\n"
    "      --theme-editorLineNumber-activeForeground: #e7edf3;\n"
    "      --theme-editorWidget-background: #1a212b;\n"
    "      --theme-editorWarning-foreground: #e3c07b;\n"
    "      --theme-sideBar-background: #121820;\n"
    "      --theme-sideBar-border: #ffffff14;\n"
    "      --theme-panel-border: #ffffff1a;\n"
    "      --theme-widget-border: #ffffff1a;\n"
    "      --theme-widget-shadow: #00000073;\n"
    "      --theme-editorGroupHeader-tabsBackground: #0b0f14;\n"
    "      --theme-tab-activeForeground: #ffffff;\n"
    "      --theme-tab-inactiveForeground: #93a1b0;\n"
    "      --theme-tab-activeBorderTop: #ffffff26;\n"
    "      --theme-list-hoverBackground: #ffffff13;\n"
    "      --theme-list-inactiveSelectionBackground: #ffffff26;\n"
    "      --theme-input-background: #1a212b;\n"
    "      --theme-input-foreground: #e7edf3;\n"
    "      --theme-input-border: #ffffff26;\n"
    "      --theme-input-placeholderForeground: #8391a0;\n"
    "      --theme-button-background: #4d9fff;\n"
    "      --theme-button-foreground: #0b0f14;\n"
    "      --theme-button-hoverBackground: #7ab8ff;\n"
    "      --theme-textLink-foreground: #4d9fff;\n"
    "      --theme-textLink-activeForeground: #6aabf1;\n"
    "      --theme-textCodeBlock-background: #121820;\n"
    "      --theme-textPreformat-foreground: #5fd4e6;\n"
    "      --theme-toolbar-hoverBackground: #ffffff1a;\n"
    "      --theme-scrollbarSlider-background: #ffffff33;\n"
    "      --theme-terminal-foreground: #b8c4d0;\n"
    "      --theme-terminal-ansiBlack: #1a212b;\n"
    "      --theme-terminal-ansiRed: #ff5a5a;\n"
    "      --theme-terminal-ansiGreen: #4cc38a;\n"
    "      --theme-terminal-ansiYellow: #e3c07b;\n"
    "      --theme-terminal-ansiBlue: #4d9fff;\n"
    "      --theme-terminal-ansiMagenta: #b796ff;\n"
    "      --theme-terminal-ansiCyan: #5ac8d8;\n"
    "      --theme-terminal-ansiWhite: #b8c4d0;\n"
    "      --theme-terminal-ansiBrightBlack: #6b7787;\n"
    "      --theme-terminal-ansiBrightRed: #ff8d77;\n"
    "      --theme-terminal-ansiBrightGreen: #6fd6a3;\n"
    "      --theme-terminal-ansiBrightYellow: #f0d28f;\n"
    "      --theme-terminal-ansiBrightBlue: #7ab8ff;\n"
    "      --theme-terminal-ansiBrightMagenta: #c8a6ff;\n"
    "      --theme-terminal-ansiBrightCyan: #86dbe8;\n"
    "      --theme-terminal-ansiBrightWhite: #ffffff;\n"
    "      --theme-charts-green: #4cc38a;\n"
    "      --theme-charts-red: #ff5a5a;\n"
    "      --theme-charts-yellow: #e3c07b;\n"
    "      --theme-charts-purple: #b796ff;\n"
)
"""The dark blue-grey palette as ``--theme-*`` variables."""

_LIGHT_THEME_CSS = (
    # The light look, one line per dark line: a cool off-white canvas
    # (#f8fafc) with panels a shade down (#f1f5f9) and white raised
    # surfaces; hairlines and hover fills are the blue-black text colour
    # (#0b0f14) at low alpha; text #0b0f14 / #4a5666 / #5b6778, the two
    # secondary steps dark enough for the tinted side panels and the
    # sunken tool card (6.81:1 and 5.24:1 on #f1f5f9); the accent blue
    # #1f6fe5 also fills the primary button, and inline code is a deep
    # cyan.
    "      --theme-foreground: #0b0f14;\n"
    "      --theme-descriptionForeground: #4a5666;\n"
    "      --theme-errorForeground: #c83839;\n"
    "      --theme-icon-foreground: #465263;\n"
    "      --theme-focusBorder: #1f6fe5;\n"
    "      --theme-editor-background: #f8fafc;\n"
    "      --theme-editor-foreground: #0b0f14;\n"
    "      --theme-editor-selectionBackground: #cde2fb;\n"
    "      --theme-editor-inactiveSelectionBackground: #e2e8f0;\n"
    "      --theme-editor-selectionHighlightBackground: #1f6fe526;\n"
    "      --theme-editorLineNumber-foreground: #647082;\n"
    "      --theme-editorLineNumber-activeForeground: #0b0f14;\n"
    "      --theme-editorWidget-background: #ffffff;\n"
    "      --theme-editorWarning-foreground: #9a6700;\n"
    "      --theme-sideBar-background: #f1f5f9;\n"
    "      --theme-sideBar-border: #0b0f1414;\n"
    "      --theme-panel-border: #0b0f141a;\n"
    "      --theme-widget-border: #0b0f141a;\n"
    "      --theme-widget-shadow: #00000026;\n"
    "      --theme-editorGroupHeader-tabsBackground: #f8fafc;\n"
    "      --theme-tab-activeForeground: #0b0f14;\n"
    "      --theme-tab-inactiveForeground: #4a5666;\n"
    "      --theme-tab-activeBorderTop: #0b0f1426;\n"
    "      --theme-list-hoverBackground: #0b0f140d;\n"
    "      --theme-list-inactiveSelectionBackground: #0b0f1414;\n"
    "      --theme-input-background: #ffffff;\n"
    "      --theme-input-foreground: #0b0f14;\n"
    "      --theme-input-border: #0b0f1426;\n"
    "      --theme-input-placeholderForeground: #5b6778;\n"
    "      --theme-button-background: #1f6fe5;\n"
    "      --theme-button-foreground: #ffffff;\n"
    "      --theme-button-hoverBackground: #1757ac;\n"
    "      --theme-textLink-foreground: #1f6fe5;\n"
    "      --theme-textLink-activeForeground: #1757ac;\n"
    "      --theme-textCodeBlock-background: #edf2f7;\n"
    "      --theme-textPreformat-foreground: #0b7285;\n"
    "      --theme-toolbar-hoverBackground: #0b0f140f;\n"
    "      --theme-scrollbarSlider-background: #0b0f1433;\n"
    "      --theme-terminal-foreground: #334155;\n"
    "      --theme-terminal-ansiBlack: #0b0f14;\n"
    "      --theme-terminal-ansiRed: #c83839;\n"
    "      --theme-terminal-ansiGreen: #2d8a4e;\n"
    "      --theme-terminal-ansiYellow: #9a6700;\n"
    "      --theme-terminal-ansiBlue: #1f6fe5;\n"
    "      --theme-terminal-ansiMagenta: #8e6bd9;\n"
    "      --theme-terminal-ansiCyan: #0f7b8a;\n"
    "      --theme-terminal-ansiWhite: #64748b;\n"
    "      --theme-terminal-ansiBrightBlack: #465263;\n"
    "      --theme-terminal-ansiBrightRed: #e5484d;\n"
    "      --theme-terminal-ansiBrightGreen: #3aa35f;\n"
    "      --theme-terminal-ansiBrightYellow: #b07d00;\n"
    "      --theme-terminal-ansiBrightBlue: #4d8ff0;\n"
    "      --theme-terminal-ansiBrightMagenta: #9775fa;\n"
    "      --theme-terminal-ansiBrightCyan: #1794a6;\n"
    "      --theme-terminal-ansiBrightWhite: #8794a3;\n"
    "      --theme-charts-green: #2d8a4e;\n"
    "      --theme-charts-red: #e5484d;\n"
    "      --theme-charts-yellow: #9a6700;\n"
    "      --theme-charts-purple: #8e6bd9;\n"
)
"""The light blue-grey palette as ``--theme-*`` variables."""

_DARK_HIGH_CONTRAST_CSS = (
    # The dark palette at full contrast, one line per line of
    # _DARK_THEME_CSS: a black canvas with white text, solid white
    # borders in place of the low-alpha hairlines, no shadows (the
    # borders separate the surfaces) and the brighter step of each of
    # the dark palette's hues.  Every text colour reaches a contrast of
    # at least 7:1 on the canvas (WCAG AAA); the primary button is a
    # white fill with black text.
    "      --theme-foreground: #ffffff;\n"
    "      --theme-descriptionForeground: #ffffffcc;\n"
    "      --theme-errorForeground: #ff8080;\n"
    "      --theme-icon-foreground: #ffffff;\n"
    "      --theme-focusBorder: #7ab8ff;\n"
    "      --theme-editor-background: #000000;\n"
    "      --theme-editor-foreground: #ffffff;\n"
    "      --theme-editor-selectionBackground: #1757ac;\n"
    "      --theme-editor-inactiveSelectionBackground: #ffffff33;\n"
    "      --theme-editor-selectionHighlightBackground: #7ab8ff4d;\n"
    "      --theme-editorLineNumber-foreground: #ffffffb3;\n"
    "      --theme-editorLineNumber-activeForeground: #ffffff;\n"
    "      --theme-editorWidget-background: #0b0f14;\n"
    "      --theme-editorWarning-foreground: #f0d28f;\n"
    "      --theme-sideBar-background: #000000;\n"
    "      --theme-sideBar-border: #ffffff8c;\n"
    "      --theme-panel-border: #ffffff8c;\n"
    "      --theme-widget-border: #ffffff;\n"
    "      --theme-widget-shadow: #00000000;\n"
    "      --theme-editorGroupHeader-tabsBackground: #000000;\n"
    "      --theme-tab-activeForeground: #ffffff;\n"
    "      --theme-tab-inactiveForeground: #ffffffcc;\n"
    "      --theme-tab-activeBorderTop: #ffffff;\n"
    "      --theme-list-hoverBackground: #ffffff26;\n"
    "      --theme-list-inactiveSelectionBackground: #ffffff40;\n"
    "      --theme-input-background: #000000;\n"
    "      --theme-input-foreground: #ffffff;\n"
    "      --theme-input-border: #ffffff;\n"
    "      --theme-input-placeholderForeground: #ffffffb3;\n"
    "      --theme-button-background: #ffffff;\n"
    "      --theme-button-foreground: #000000;\n"
    "      --theme-button-hoverBackground: #d7d7d7;\n"
    "      --theme-textLink-foreground: #7ab8ff;\n"
    "      --theme-textLink-activeForeground: #a8d1ff;\n"
    "      --theme-textCodeBlock-background: #0b0f14;\n"
    "      --theme-textPreformat-foreground: #ffffff;\n"
    "      --theme-toolbar-hoverBackground: #ffffff33;\n"
    "      --theme-scrollbarSlider-background: #ffffff80;\n"
    "      --theme-terminal-foreground: #ffffff;\n"
    "      --theme-terminal-ansiBlack: #334155;\n"
    "      --theme-terminal-ansiRed: #ff8080;\n"
    "      --theme-terminal-ansiGreen: #6fd6a3;\n"
    "      --theme-terminal-ansiYellow: #f0d28f;\n"
    "      --theme-terminal-ansiBlue: #7ab8ff;\n"
    "      --theme-terminal-ansiMagenta: #c8a6ff;\n"
    "      --theme-terminal-ansiCyan: #86dbe8;\n"
    "      --theme-terminal-ansiWhite: #ffffff;\n"
    "      --theme-terminal-ansiBrightBlack: #b3b3b3;\n"
    "      --theme-terminal-ansiBrightRed: #ffa59e;\n"
    "      --theme-terminal-ansiBrightGreen: #6fd6a3;\n"
    "      --theme-terminal-ansiBrightYellow: #f0d28f;\n"
    "      --theme-terminal-ansiBrightBlue: #a8d1ff;\n"
    "      --theme-terminal-ansiBrightMagenta: #c8a6ff;\n"
    "      --theme-terminal-ansiBrightCyan: #86dbe8;\n"
    "      --theme-terminal-ansiBrightWhite: #ffffff;\n"
    "      --theme-charts-green: #6fd6a3;\n"
    "      --theme-charts-red: #ff8080;\n"
    "      --theme-charts-yellow: #f0d28f;\n"
    "      --theme-charts-purple: #c8a6ff;\n"
)
"""The dark palette at full contrast as ``--theme-*`` variables."""

_LIGHT_HIGH_CONTRAST_CSS = (
    # The light palette at full contrast, one line per line of
    # _LIGHT_THEME_CSS: a white canvas with black text, solid black
    # borders, no shadows and the darker step of each of the light
    # palette's hues, each at a contrast of at least 7:1 on the canvas
    # (WCAG AAA); the primary button is a black fill with white text.
    "      --theme-foreground: #000000;\n"
    "      --theme-descriptionForeground: #000000cc;\n"
    "      --theme-errorForeground: #a8201f;\n"
    "      --theme-icon-foreground: #000000;\n"
    "      --theme-focusBorder: #144c96;\n"
    "      --theme-editor-background: #ffffff;\n"
    "      --theme-editor-foreground: #000000;\n"
    "      --theme-editor-selectionBackground: #144c9640;\n"
    "      --theme-editor-inactiveSelectionBackground: #00000026;\n"
    "      --theme-editor-selectionHighlightBackground: #144c9633;\n"
    "      --theme-editorLineNumber-foreground: #000000b3;\n"
    "      --theme-editorLineNumber-activeForeground: #000000;\n"
    "      --theme-editorWidget-background: #ffffff;\n"
    "      --theme-editorWarning-foreground: #6b4a00;\n"
    "      --theme-sideBar-background: #ffffff;\n"
    "      --theme-sideBar-border: #0000008c;\n"
    "      --theme-panel-border: #0000008c;\n"
    "      --theme-widget-border: #000000;\n"
    "      --theme-widget-shadow: #00000000;\n"
    "      --theme-editorGroupHeader-tabsBackground: #ffffff;\n"
    "      --theme-tab-activeForeground: #000000;\n"
    "      --theme-tab-inactiveForeground: #000000cc;\n"
    "      --theme-tab-activeBorderTop: #000000;\n"
    "      --theme-list-hoverBackground: #0000001a;\n"
    "      --theme-list-inactiveSelectionBackground: #00000026;\n"
    "      --theme-input-background: #ffffff;\n"
    "      --theme-input-foreground: #000000;\n"
    "      --theme-input-border: #000000;\n"
    "      --theme-input-placeholderForeground: #000000b3;\n"
    "      --theme-button-background: #000000;\n"
    "      --theme-button-foreground: #ffffff;\n"
    "      --theme-button-hoverBackground: #3c3c3c;\n"
    "      --theme-textLink-foreground: #144c96;\n"
    "      --theme-textLink-activeForeground: #0b3a7a;\n"
    "      --theme-textCodeBlock-background: #ffffff;\n"
    "      --theme-textPreformat-foreground: #000000;\n"
    "      --theme-toolbar-hoverBackground: #00000026;\n"
    "      --theme-scrollbarSlider-background: #00000080;\n"
    "      --theme-terminal-foreground: #000000;\n"
    "      --theme-terminal-ansiBlack: #000000;\n"
    "      --theme-terminal-ansiRed: #a8201f;\n"
    "      --theme-terminal-ansiGreen: #17603a;\n"
    "      --theme-terminal-ansiYellow: #6b4a00;\n"
    "      --theme-terminal-ansiBlue: #144c96;\n"
    "      --theme-terminal-ansiMagenta: #5a3da8;\n"
    "      --theme-terminal-ansiCyan: #0b5f6b;\n"
    "      --theme-terminal-ansiWhite: #4d4d4d;\n"
    "      --theme-terminal-ansiBrightBlack: #4d4d4d;\n"
    "      --theme-terminal-ansiBrightRed: #a8201f;\n"
    "      --theme-terminal-ansiBrightGreen: #17603a;\n"
    "      --theme-terminal-ansiBrightYellow: #6b4a00;\n"
    "      --theme-terminal-ansiBrightBlue: #144c96;\n"
    "      --theme-terminal-ansiBrightMagenta: #5a3da8;\n"
    "      --theme-terminal-ansiBrightCyan: #0b5f6b;\n"
    "      --theme-terminal-ansiBrightWhite: #000000;\n"
    "      --theme-charts-green: #17603a;\n"
    "      --theme-charts-red: #a8201f;\n"
    "      --theme-charts-yellow: #6b4a00;\n"
    "      --theme-charts-purple: #5a3da8;\n"
)
"""The light palette at full contrast as ``--theme-*`` variables."""

_HIGH_CONTRAST_VARS_CSS = (
    "body.remote-chat.high-contrast {\n" + _DARK_HIGH_CONTRAST_CSS + "    }\n"
    "    body.remote-chat.light-theme.high-contrast {\n"
    + _LIGHT_HIGH_CONTRAST_CSS + "    }\n"
)
"""High-contrast overrides for the "High contrast" toggle of the ``...`` menu.

The chat page inlines this block after :data:`_SHARE_PAGE_LIGHT_VARS_CSS`;
``main.js`` toggles the ``high-contrast`` class on ``<body>`` next to
``light-theme``, so each of the four combinations resolves to one palette.
"""

_THEME_VARS_CSS = (
    ":root {\n" + _FONT_VARS_CSS + _DARK_THEME_CSS + "    }\n"
)
"""The theme variables main.css derives its palette from.

The chat page (:func:`_build_html`) and the shared chat pages
(:func:`_build_share_page`) both inline this block — one copy, so the
two pages can never disagree on the palette.  The dark palette is the
``:root`` default; the light theme swaps in
:data:`_SHARE_PAGE_LIGHT_VARS_CSS`.
"""

_SHARE_PAGE_LIGHT_VARS_CSS = (
    "html.light-theme,\n"
    "    body.remote-chat.light-theme {\n" + _LIGHT_THEME_CSS + "    }\n"
)
"""Light palette overrides for the light/dark theme toggles.

Both pages inline this block after :data:`_THEME_VARS_CSS`.
``share.js`` toggles the ``light-theme`` class on ``<html>``, the
same element the ``:root`` block targets, so ``main.css``'s
``:root``-level derived variables (``--bg``, ``--fg``, ...) pick the
overrides up.  ``main.js`` toggles it on ``<body>`` instead, where
``media/remote-codex.css`` re-derives every semantic variable from
the ``--theme-*`` names, so the remote page follows too.
"""

_SHARE_PAGE_CSS = """\
/* A shared chat page is a normal scrolling document, not the
   fixed-height app shell that main.css lays out. */
html, body { height: auto; overflow: auto; }
#app { height: auto; display: block; }
/* The transcript starts below the floating theme toggle (further
   down), which would otherwise sit on the first task's bubble. */
#output { overflow: visible; padding-top: var(--space-10); }
/* Chrome that only works inside the live chat page. */
.panel-copy-btn, .panel-stop-btn { display: none !important; }
/* The sub-agent tab strip (created and driven by share.js, styled by
   the inlined main.css's #tab-bar / .chat-tab rules). It rides along
   the top of the scrolling document, with room on the right for the
   floating theme toggle. */
#tab-bar {
  position: sticky;
  top: 0;
  z-index: var(--z-docked);
  padding-right: 56px;
}
/* A hidden section (a sub-agent transcript whose tab is not open, or
   the chat itself while a sub-agent tab is selected) must stay hidden
   whatever display value other rules give it. */
.share-task[hidden] { display: none !important; }
/* The floating light/dark theme toggle (wired up by share.js). */
#share-theme-btn {
  position: fixed;
  top: 10px;
  right: 14px;
  z-index: var(--z-drawer);
  display: flex;
  align-items: center;
  justify-content: center;
  width: 34px;
  height: 34px;
  border-radius: var(--radius-round);
  border: 1px solid var(--border);
  background: var(--bg2);
  color: var(--fg);
  cursor: pointer;
}
#share-theme-btn:hover { border-color: var(--border-hover); color: var(--fg-strong); }
/* One .share-task section per task of the chat, oldest first. */
.share-task + .share-task {
  margin-top: var(--space-3);
  border-top: 1px solid var(--border);
}
/* The page's last line: the version and commit that saved it. */
#share-version {
  margin: var(--space-3) 0;
  font-size: var(--fs-sm);
  color: var(--dim);
  text-align: center;
}
"""
"""Layout overrides appended after main.css on a shared chat page."""


def _share_page_filename(title: str, chat_id: str) -> str:
    """Return the file name for a shared chat page.

    ``chat-<title-slug>-<chat-id>.html`` when the chat has a title,
    so the file is recognisable in a folder listing (a slug of up to
    60 characters: lower-case letters, digits and hyphens); the
    filename-safe chat id (up to 80 characters) is always the suffix,
    which keeps the name unique per chat and makes re-sharing the
    same chat overwrite its previous page.  A chat without a usable
    title gets the previous ``chat-<chat-id>.html`` name.

    Args:
        title: The chat title as shown in the tab (may be empty).
        chat_id: The chat's id.

    Returns:
        The bare file name (no directory).
    """
    safe_id = re.sub(r"[^A-Za-z0-9._-]+", "-", chat_id)
    safe_id = safe_id.strip("-.")[:80] or "chat"
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60].strip("-")
    if slug:
        return f"chat-{slug}-{safe_id}.html"
    return f"chat-{safe_id}.html"


def _build_share_page(title: str, body_html: str) -> str:
    """Build one standalone, self-contained shared chat page.

    Wraps *body_html* — the chat page's serialized chat, one
    ``.share-task`` section (task panel + transcript) per task
    of the chat, plus one hidden ``.share-task.share-subagent``
    section per sub-agent the chat fanned out (see
    ``buildShareableHtml`` in ``media/main.js``) —
    in a complete HTML document that needs no
    server: ``media/main.css`` (the exact stylesheet the chat page
    uses), both highlight.js themes, the palette variables
    (dark plus the light-mode overrides behind the page's theme
    toggle) and ``media/share.js`` (collapse / expand behaviour for
    the event panels, the task panel, the sub-agent tab strip
    that opens and closes the sub-agent sections like the live
    chat page's tabs, and the light/dark toggle) are all inlined.

    The page's last line records the code that saved it: the daemon's
    version and short git commit, the pair the Configuration header
    shows (:func:`_read_version`, :func:`_read_commit`).  One the
    daemon cannot determine (an install with neither ``_commit.txt``
    nor git) is recorded as ``unknown``.

    Args:
        title: Page title; falls back to "KISS Sorcar chat".
        body_html: The serialized ``#output`` markup (one
            ``.share-task`` section per task), placed verbatim inside
            the page's ``#app``.

    Returns:
        The complete HTML document string.
    """
    main_css = media_text("main.css")
    brand_css = media_text("brand.css")
    hljs_dark_css = media_text("highlight-dark.css")
    hljs_light_css = media_text("highlight-light.css")
    share_js = media_text("share.js")
    page_title = html.escape(title.strip() or f"{PRODUCT_NAME} chat")
    saved_by = html.escape(
        f"Saved by {PRODUCT_NAME} version {_read_version() or 'unknown'}, "
        f"commit {_read_commit() or 'unknown'}"
    )
    # Both highlight.js themes ship inline; share.js's theme toggle
    # flips which one applies through the style elements' media
    # attribute (dark is the default).
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="UTF-8">\n'
        '<meta name="viewport" content="width=device-width, '
        'initial-scale=1.0">\n'
        f"<title>{page_title}</title>\n"
        "<style>\n" + _THEME_VARS_CSS + "</style>\n"
        "<style>\n" + _SHARE_PAGE_LIGHT_VARS_CSS + "</style>\n"
        '<style id="hljs-style-dark">\n' + hljs_dark_css + "\n</style>\n"
        '<style id="hljs-style-light" media="not all">\n'
        + hljs_light_css + "\n</style>\n"
        "<style>\n" + main_css + "\n</style>\n"
        "<style>\n" + brand_css + "\n</style>\n"
        "<style>\n" + _SHARE_PAGE_CSS + "</style>\n"
        "</head>\n"
        "<body>\n"
        '<button id="share-theme-btn" type="button" '
        'title="Switch to light mode" '
        'aria-label="Switch to light mode"></button>\n'
        '<div id="app">\n' + body_html + "\n</div>\n"
        f'<footer id="share-version">{saved_by}</footer>\n'
        "<script>\n" + share_js + "</script>\n"
        "</body>\n"
        "</html>\n"
    )


@singularity.takes_over("multiuser.access")
def _names_machine() -> bool:
    """Whether the page served before any sign-in may name this machine: for its one user, yes.

    The page is the same for whoever reaches the port.  A daemon that
    others sign in to as well leaves the machine's name out of it; the
    owner's page names the machine once the owner has signed in.
    """
    return True


def _page_title() -> str:
    """Return the remote page's ``<title>``: ``KISS Sorcar: <machine name>``.

    The machine name is ``platform.node()`` (the same host name the
    task settings report as "Machine info"), so a user with several
    KISS servers open can tell the browser tabs apart.  Falls back to
    the bare product name when the host name is unknown, or is not
    for everybody who is served the page (:func:`_names_machine`).
    """
    node = platform.node().strip() if _names_machine() else ""
    return f"{PRODUCT_NAME}: {node}" if node else PRODUCT_NAME


def _build_html() -> str:
    """Build the webapp's HTML page.

    Fills the ``{{PLACEHOLDER}}`` slots of ``media/chat.html``:
    cache-busted ``/media/`` URLs of the stylesheets and scripts
    (``transport.js`` is the WebSocket transport ``main.js`` talks
    to the daemon through), the inline brand / tricks / tips / voice
    JSON, the ``loading...`` model name and the auth-modal block.
    ``media/assetLoadGuard.js`` is inlined as the first script of
    ``<head>`` so it is installed before any asset can fail to load,
    and ``media/displayCorners.js`` after it so the first paint of an
    iPhone's Home Screen web app already follows the screen's corners.

    The page is served before any login, to whoever reaches the port,
    so of the Inject promptlets it holds only those shipped with the
    package.  The user's own (``MY_INJECTION.md``, the first
    ``userCount`` entries of the list) follow the login: the
    ``tricksData`` answer to the page's ``ready`` carries them.

    Returns:
        The complete HTML string.
    """
    version = _read_version()
    tricks_data = read_tricks_data()
    bundled_tricks = tricks_data["tricks"][tricks_data["userCount"]:]
    subs = _page_subs(version, _read_commit())
    subs["TRICKS_JSON"] = json.dumps(bundled_tricks).replace("</", "<\\/")
    subs["MY_TRICKS_COUNT"] = "0"
    subs["TIPS_JSON"] = json.dumps(tips_data(version)).replace("</", "<\\/")
    page = list(_page_template())
    for at in range(1, len(page), 3):
        page[at], page[at + 1] = _fill_placeholder(subs, page[at], page[at + 1]), ""
    return "".join(page)


_PLACEHOLDER_RE = re.compile(r"( ?)\{\{([A-Z_]+)\}\}")

_PAGE_TEMPLATE: tuple[list[tuple[int, int, int, int]], list[str]] = ([], [])
"""The fingerprints of ``chat.html``'s source files, and the template they gave, split."""


def _page_template() -> list[str]:
    """Return ``media/chat.html`` split at its ``{{PLACEHOLDER}}`` slots.

    ``[text, space, key, text, space, key, ..., text]``: the stretches
    of the template and, between two of them, the optional space in
    front of a slot and the slot's key (:func:`_fill_placeholder`).

    The file is read, its private parts are filled in and the text is
    split when the :func:`_media_fingerprint` of one of its source
    files is not the one the kept split was made from.  That is the
    rule :func:`_media_url` re-hashes an asset by, so the page is as
    current as the URLs it names, under a daemon that keeps running
    across an in-place upgrade too.  Reading, filling and scanning its
    140 kB for slots were 5.7 ms of the 11 ms a render of the page
    took, 4.4 ms of them in one call that kept every other thread of
    the daemon waiting.

    Raises:
        OSError: There is no such file, or it cannot be read.
    """
    global _PAGE_TEMPLATE
    fingerprint = [_media_fingerprint(path) for path in media_sources("chat.html")]
    kept = _PAGE_TEMPLATE
    if kept[0] != fingerprint:
        kept = (fingerprint, _PLACEHOLDER_RE.split(media_text("chat.html")))
        _PAGE_TEMPLATE = kept
    return kept[1]


def _page_subs(version: str, commit: str) -> dict[str, str]:
    """Return the static ``{{PLACEHOLDER}}`` substitutions of the chat page.

    Everything :func:`_build_html` fills except the per-request tricks
    and tips JSON, so :func:`_app_shell_urls` can list the page's
    media URLs without rendering those.

    Args:
        version: The installed version string (:func:`_read_version`).
        commit: The short commit hash of the running code
            (:func:`_read_commit`); shown after the version.
    """
    commit_suffix = f" ({commit})" if commit else ""
    head_style = (
        f'<link href="{_media_url("remote-codex.css")}" rel="stylesheet">\n'
        "  <style>\n"
        "    html, body { height: 100%; margin: 0; padding: 0; overflow: hidden; }\n"
        "    body { background: var(--theme-editor-background, #0b0f14);\n"
        "            color: var(--theme-editor-foreground, #e7edf3); }\n"
        "    " + _THEME_VARS_CSS
        + "    " + _SHARE_PAGE_LIGHT_VARS_CSS
        + "    " + _HIGH_CONTRAST_VARS_CSS + "  </style>"
    )
    auth_modal = (
        '    <div id="auth-modal" style="display:none;" role="region"\n'
        '         aria-labelledby="auth-modal-title">\n'
        '      <div class="auth-modal-content">\n'
        '        <div class="auth-modal-title" id="auth-modal-title">'
        'Remote access</div>\n'
        '        <label for="auth-modal-input" id="auth-modal-label" '
        'style="display:block; margin-bottom:6px;">'
        f'Password for this {html.escape(PRODUCT_NAME)} server</label>\n'
        '        <input type="password" id="auth-modal-input" '
        'class="auth-modal-input"\n'
        '               autocomplete="current-password" '
        'placeholder="Enter password"\n'
        '               aria-describedby="auth-modal-error">\n'
        '        <div id="auth-modal-error" role="alert" '
        'style="min-height:1.2em; margin-top:6px; '
        'color: var(--theme-errorForeground, #ff5a5a);"></div>\n'
        '        <div class="auth-modal-actions">\n'
        '          <button id="auth-modal-cancel" '
        'class="auth-modal-btn auth-modal-cancel"\n'
        '                  type="button">Cancel</button>\n'
        '          <button id="auth-modal-ok" '
        'class="auth-modal-btn auth-modal-ok"\n'
        '                  type="button">Unlock</button>\n'
        '        </div>\n'
        '      </div>\n'
        '    </div>\n'
    )
    subs = {
        "VIEWPORT": "width=device-width,initial-scale=1,maximum-scale=1",
        "HEAD_SCRIPT": "\n".join(
            "<script>\n" + media_text(name) + "</script>"
            for name in ("assetLoadGuard.js", "displayCorners.js")
        ),
        "STYLE_HREF": _media_url("main.css"),
        "BRAND_STYLE_HREF": _media_url("brand.css"),
        "ICON_SVG_HREF": _media_url("kiss-icon.svg"),
        "ICON_PNG_HREF": _media_url("kiss-icon.png"),
        "WELCOME_LOGO_SRC": _media_url("welcome-logo.png"),
        "WELCOME_LOGO_DARK_SRC": _media_url("welcome-logo-dark.png"),
        # The light palette is the remote page's default theme: the body
        # is rendered with ``light-theme`` (and the light highlight
        # sheet) so the first paint is already light; main.js drops the
        # class again for a client whose saved choice is dark.
        "HLJS_CSS_HREF": _media_url("highlight-light.css"),
        "HEAD_STYLE": head_style,
        "BODY_CLASS_ATTR": ' class="remote-chat light-theme"',
        "PRODUCT_NAME": html.escape(PRODUCT_NAME),
        # The app's name on a phone's Home Screen.
        "SHORT_NAME": html.escape(BRAND["short_name"]),
        # The browser tab names the machine the daemon runs on, so a
        # user with several servers open can tell them apart.
        "PAGE_TITLE": html.escape(_page_title()),
        "HOME_DIR": html.escape(HOME_DIR),
        "CHROME_EXTENSION_DIR": html.escape(chrome_extension_dir_name(HOME_DIR)),
        "BRAND_JSON": json.dumps(
            {
                "productName": PRODUCT_NAME,
                "shortName": BRAND["short_name"],
                "homeDir": HOME_DIR,
                # The version of this daemon's welcome logos: the page
                # fetches a registered machine's only when they differ.
                "logos": machine_brand.brand_info()["logos"],
            },
        ).replace("</", "<\\/"),
        "INPUT_PLACEHOLDER": "Describe the outcome you want to achieve... (@ for files)",
        "ENTERKEYHINT": ' enterkeyhint="send"',
        "MODEL_NAME": "loading...",
        "VERSION_SUFFIX": f" {version}{commit_suffix}" if version else "",
        "AUTH_MODAL": auth_modal,
        "HLJS_SRC": _media_url("highlight.min.js"),
        "MARKED_SRC": _media_url("marked.min.js"),
        "API_SRC": _media_url("api.js"),
        "PANEL_COPY_SRC": _media_url("panelCopy.js"),
        "SIGN_IN_CARD_SRC": _media_url("signInCard.js"),
        "CTX_MENU_SRC": _media_url("contentContextMenu.js"),
        "TREE_MENU_SRC": _media_url("treeContextMenu.js"),
        "BROWSER_TAB_SRC": _media_url("browserTab.js"),
        "TERMINAL_TAB_SRC": _media_url("terminalTab.js"),
        "PDF_VIEW_SRC": _media_url("pdfView.js"),
        "PROJECTS_SRC": _media_url("projects.js"),
        "CONNECTOR_LOGOS_SRC": _media_url("connectorLogos.js"),
        "MOBILE_SWIPE_SRC": _media_url("mobileSwipe.js"),
        "APP_WINDOW_SRC": _media_url("appWindow.js"),
        "AUDIO_PREFS_SRC": _media_url("audioPrefs.js"),
        "KISS_SOUNDS_SRC": _media_url("kissSounds.js"),
        # The kit and the apps of the Apps panel (kiss/apps), in the
        # order of its apps.json.
        "APPS_STYLE_TAGS": "\n  ".join(
            f'<link href="{_media_url(name)}" rel="stylesheet">'
            for name in apps.media_names("styles")
        ),
        "APPS_SCRIPT_TAGS": "\n  ".join(
            f'<script src="{_media_url(name)}"></script>'
            for name in apps.media_names("scripts")
        ),
        # The autocomplete of the text boxes other than the composer
        # (media/textAutocomplete.js).
        "TEXT_AUTOCOMPLETE_SRC": _media_url("textAutocomplete.js"),
        # The list, with a search box, of the drop-downs of the strip at
        # the bottom of the window (media/searchSelect.js).
        "SEARCH_SELECT_SRC": _media_url("searchSelect.js"),
        # What a drag carries and what a drop brings (media/dragDrop.js).
        "DRAG_DROP_SRC": _media_url("dragDrop.js"),
        "MAIN_SRC": _media_url("main.js"),
        # The button that makes a panel fill the window (media/panelExpand.js).
        "PANEL_EXPAND_SRC": _media_url("panelExpand.js"),
        "HLJS_THEME_CSS": json.dumps({
            "dark": _media_url("highlight-dark.css"),
            "light": _media_url("highlight-light.css"),
        }),
        "TRANSPORT_SRC": _media_url("transport.js"),
        "TIPS_SRC": _media_url("tips.js"),
        "VOICE_SRC": _media_url("voice.js"),
        "VOICE_CONFIG": json.dumps({
            "voskSrc": _media_url("vosk.js"),
            "modelUrl": "/voice-model.tar.gz",
            "ackAudioUrl": _media_url("working-on-it.mp3"),
            "chatSendAudioUrl": _media_url("chat-send.mp3"),
            "chatReceiveAudioUrl": _media_url("chat-receive.mp3"),
            "soundUrls": _sound_urls(),
        }),
    }
    # What the private parts of the page (kiss.server.helpers.filled_media)
    # have placeholders for.
    if private_webapp is not None:
        subs.update(private_webapp.page_subs(_media_url))
    return subs


def _fill_placeholder(subs: dict[str, str], space: str, key: str) -> str:
    """Return what one ``{{KEY}}`` slot of the template becomes, from *subs*.

    Attribute-string placeholders carry their own leading space; the
    template writes them after a separating space
    (``<body {{BODY_CLASS_ATTR}}>``) only so htmlhint can parse the
    tag.  Drop that space so the page renders exactly
    ``<body class="remote-chat light-theme">``.  An unknown key is
    left in place.

    Args:
        subs: The substitutions, by key.
        space: The space the template has in front of the slot, or ``""``.
        key: The slot's key.
    """
    if key not in subs:
        return f"{space}{{{{{key}}}}}"
    if key in _ATTR_STRING_KEYS:
        return subs[key]
    return space + subs[key]


_ATTR_STRING_KEYS = frozenset({"BODY_CLASS_ATTR", "ENTERKEYHINT"})


def _build_manifest() -> str:
    """Return the web app manifest (``/manifest.webmanifest``) as JSON.

    The manifest names the app after the brand and points at the brand
    icons, so a browser's "install as app" and the standalone window
    ``kiss-app`` opens (:mod:`kiss.server.standalone_app`) show the
    product's name and icon rather than a generic page.  ``display:
    standalone`` asks for a window without browser UI.
    """
    return json.dumps(
        {
            "name": PRODUCT_NAME,
            "short_name": BRAND["short_name"],
            "description": BRAND["tagline"],
            "id": "/",
            "start_url": "/",
            "scope": "/",
            "display": "standalone",
            # The light palette's canvas, the page's first paint.
            "background_color": "#f8fafc",
            "theme_color": "#f8fafc",
            "icons": [
                {"src": _media_url("kiss-icon.png"), "sizes": "512x512", "type": "image/png"},
                {"src": _media_url("kiss-icon.svg"), "sizes": "any", "type": "image/svg+xml"},
            ],
        },
        indent=2,
    )


_MEDIA_URL_RE = re.compile(r"/media/[A-Za-z0-9_.-]+\?v=[0-9a-f]+")


def _app_shell_urls(brand_assets: list[str]) -> list[str]:
    """Return the URLs the service worker precaches: the app shell.

    The shell is the page itself (``/``) plus every cache-busted
    ``/media/<name>?v=<hash>`` URL the page's substitutions reference
    (stylesheets, scripts, the theme CSS swapped in by ``main.js``,
    the voice engine and its ack sound).  Deriving the list from
    :func:`_page_subs` keeps it in lockstep with the page: an asset
    added there is precached without a second list to maintain.  The
    hashes come from :func:`_media_url`, so the list is stable while
    the assets on disk are unchanged and changes exactly when an
    asset's bytes change — even under a daemon that keeps running
    across an in-place upgrade.

    Args:
        brand_assets: The media files ``brand.css`` references
            (:func:`_brand_css_asset_names`); a skin's
            ``url("kiss-icon.png")`` resolves next to the stylesheet,
            so the browser requests the plain ``/media/<name>`` (no
            ``?v=``) and those files are precached under exactly that
            URL.
    """
    # Without the version label: it holds no media URL, and the commit
    # hash behind it costs a ``git rev-parse`` spawn per render in a
    # daemon run from a checkout (the browser re-fetches ``/sw.js``
    # on every navigation).
    rendered = " ".join(_page_subs("", "").values())
    urls = sorted(set(_MEDIA_URL_RE.findall(rendered)))
    return ["/", *urls, *(f"/media/{name}" for name in brand_assets)]


_CSS_URL_RE = re.compile(r"""url\(\s*["']?([A-Za-z0-9_.-]+)["']?\s*\)""", re.IGNORECASE)
_CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)


def _brand_css_asset_names() -> list[str]:
    """Return the media files ``brand.css`` references through relative ``url()``.

    Comments are ignored and names that do not exist in the media
    directory are skipped.
    """
    try:
        css = media_text("brand.css")
    except OSError:
        return []
    names = sorted(set(_CSS_URL_RE.findall(_CSS_COMMENT_RE.sub("", css))))
    return [name for name in names if media_file(name).is_file()]


def _build_service_worker() -> str:
    """Render ``media/sw.js`` for the ``/sw.js`` endpoint.

    Substitutes the ``__KISS_SW_SHELL__`` placeholder with a JSON
    object ``{"version": <hash of the manifest>, "urls": [...]}``
    (see :func:`_app_shell_urls`).  Because the manifest is part of
    the script, the browser sees a byte-different worker — and
    installs it, with a new cache name — whenever any shell asset
    changes; identical assets yield an identical script and the
    browser keeps the worker it has.

    Returns:
        The complete service-worker script.
    """
    brand_assets = _brand_css_asset_names()
    urls = _app_shell_urls(brand_assets)
    # The brand.css assets are listed without ``?v=``, so fold their
    # content hashes into the version separately: a swapped logo must
    # still roll the worker.
    version_input = urls + [_media_url(name) for name in brand_assets]
    shell = {
        "version": hashlib.sha256("\n".join(version_input).encode("utf-8")).hexdigest()[:16],
        "urls": urls,
    }
    tpl = media_text("sw.js")
    return tpl.replace("__KISS_SW_SHELL__", json.dumps(shell))


def _git_provider_result(
    provider: Callable[..., dict[str, Any]], work_dir: str, *args: Any,
) -> dict[str, Any]:
    """Run a ``kiss.server.explorer`` git *provider* on *work_dir* (worker thread).

    Returns ``{"error": ...}`` when *work_dir* is not a directory; the
    ``isdir`` probe runs here, off the event loop, because a work dir
    on a hung network mount must not stall every connection.
    """
    if not os.path.isdir(work_dir):
        return {"error": f"Directory not found: {work_dir}"}
    return provider(work_dir, *args)


def _close_unregistered_links() -> None:
    """Retire this process's cached links to the machines the registry no longer lists (blocking).

    The registry is read here, by the worker thread that runs this,
    not by its caller: on Windows the read waits for a writer of the
    file, for up to ten seconds.
    """
    machines.close_links(machines.load_machines())


def _read_version() -> str:
    """Return the daemon's version, as reported to ``update_available``.

    Read from the bundled ``_version.py`` on every call (never cached):
    ``install.sh`` replaces the installed package and restarts the
    service, so the file always names the running code.
    """
    vfile = Path(__file__).parent.parent / "core" / "_version.py"
    try:
        text = vfile.read_text(encoding="utf-8")
    except OSError:
        return ""
    m = re.search(r"""__version__\s*=\s*["']([^"']+)["']""", text)
    return m.group(1) if m else ""


def _read_commit() -> str:
    """Return the short git commit hash of the running code, or ``""``.

    An installed copy has no ``.git``: ``install.sh`` writes the
    checkout's hash to ``core/_commit.txt``.  A daemon run straight
    from a checkout asks git instead.
    """
    kiss_dir = Path(__file__).parent.parent
    try:
        return (kiss_dir / "core" / "_commit.txt").read_text(encoding="utf-8").strip()
    except OSError:
        pass
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=kiss_dir,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def _version_tuple(v: str) -> tuple[int, ...] | None:
    """Return ``v`` parsed as an int-tuple, or ``None`` on failure.

    ``kiss-agent-framework`` uses CalVer ``YYYY.M.P``; ``None`` is
    returned for anything that cannot be parsed so a malformed PyPI
    payload never triggers a false "update available" notification.
    Each dot-separated component must be ASCII digits only — a bare
    ``int()`` also accepts ``"+1"``, ``"1_0"`` and unicode digits,
    which would misjudge the update direction for malformed version
    strings.
    """
    parts = [p for p in v.strip().split(".") if p != ""]
    if not parts:
        return None
    out: list[int] = []
    for p in parts:
        if re.fullmatch(r"\d+", p, re.ASCII) is None:
            return None
        out.append(int(p))
    return tuple(out)


def _compare_versions(a: str, b: str) -> int:
    """Compare two CalVer/SemVer-ish version strings.

    Returns ``1`` when *a* > *b*, ``-1`` when *a* < *b*, ``0`` when
    they compare equal (including the case where either is
    unparseable — see :func:`_version_tuple`).  Shorter tuples are
    right-padded with zeros so ``"2026.6"`` and ``"2026.6.0"`` are
    equal.
    """
    ta, tb = _version_tuple(a), _version_tuple(b)
    if ta is None or tb is None:
        return 0
    n = max(len(ta), len(tb))
    ta = ta + (0,) * (n - len(ta))
    tb = tb + (0,) * (n - len(tb))
    return (ta > tb) - (ta < tb)


def _fetch_latest_version() -> str | None:
    """Fetch the latest ``kiss-agent-framework`` version from PyPI.

    Returns the version string on success, ``None`` on any error
    (network failure, malformed JSON, missing key).  Callers must
    treat ``None`` as "no information" — never as "no update".
    ``KISS_DISABLE_UPDATE_CHECK=1`` in the environment (the kill switch
    the test suite sets) returns ``None`` without asking PyPI.
    """
    if os.environ.get("KISS_DISABLE_UPDATE_CHECK", "") == "1":
        return None
    try:
        req = urllib.request.Request(
            _PYPI_LATEST_URL,
            headers={"Accept": "application/json"},
        )
        with urllib.request.urlopen(  # noqa: S310 — fixed PyPI URL
            req, timeout=_PYPI_FETCH_TIMEOUT,
        ) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        logger.debug("PyPI version fetch failed", exc_info=True)
        return None
    if not isinstance(data, dict):
        return None
    info = data.get("info")
    if not isinstance(info, dict):
        return None
    version = info.get("version")
    if not isinstance(version, str) or not version.strip():
        return None
    return version.strip()


_UPDATE_SNOOZE_MS = 24 * 60 * 60 * 1000


def _update_check_cache_path() -> Path:
    """Return the path of the "Remind me later" update-snooze cache."""
    return machine_home() / ".update-check.json"


def _read_update_check_cache() -> dict[str, Any]:
    """Return the parsed update-check cache, ``{}`` when unreadable."""
    try:
        data = json.loads(
            _update_check_cache_path().read_text(encoding="utf-8"),
        )
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _is_update_snoozed(latest: str) -> bool:
    """Return True while a "Remind me later" snooze covers *latest*.

    The snooze holds until it expires, but a release NEWER than the
    snoozed one breaks through (``_compare_versions`` returns 0 for an
    unparseable ``snoozedLatest``, so a version-less snooze suppresses
    everything until expiry).
    """
    cache = _read_update_check_cache()
    until_ms = cache.get("snoozeUntilMs")
    if not isinstance(until_ms, (int, float)) or until_ms <= 0:
        return False
    if time.time() * 1000 >= until_ms:
        return False
    snoozed = cache.get("snoozedLatest")
    return _compare_versions(latest, snoozed if isinstance(snoozed, str) else "") <= 0


def _record_update_snooze(latest: str) -> None:
    """Record a 24h snooze for release *latest* in the snooze cache.

    Written atomically via a unique temp file + rename so a reader
    never sees a partial file.
    """
    payload = {
        "snoozeUntilMs": int(time.time() * 1000) + _UPDATE_SNOOZE_MS,
        "snoozedLatest": latest,
    }
    try:
        atomic_write_text(
            _update_check_cache_path(), json.dumps(payload), create_mode=0o666,
        )
    except Exception:
        logger.debug("Failed to record update snooze", exc_info=True)


def _http_response(
    status: int,
    content_type: str,
    body: bytes,
    extra_headers: list[tuple[str, str]] | None = None,
) -> Response:
    """Build a proper HTTP/1.1 Response for the websockets server.

    Args:
        status: HTTP status code (e.g. 200, 404).
        content_type: MIME type for the Content-Type header.
        body: Response body bytes.
        extra_headers: Additional ``(name, value)`` headers, e.g. a
            ``Content-Disposition`` for downloads.

    Returns:
        A websockets ``Response`` with Content-Length and Connection headers.
    """
    return Response(
        status,
        HTTPStatus(status).phrase,
        Headers([
            ("Content-Type", content_type),
            ("Content-Length", str(len(body))),
            ("Connection", "close"),
            ("Cache-Control", "no-cache, no-store, must-revalidate"),
            ("Pragma", "no-cache"),
            ("Expires", "0"),
            *(extra_headers or []),
        ]),
        body,
    )


def _error_page(status: int, heading: str, advice: str, details: str) -> Response:
    """Return a small plain-language HTML error page.

    Browsers show HTTP error bodies to people, so they read like a
    note, not a log line: ``heading`` says what happened, ``advice``
    what to do next, and ``details`` (for the person who administers
    the server) is tucked into a collapsed ``<details>``.

    Args:
        status: The HTTP status code (403, 404, 502, ...).
        heading: One short sentence naming the problem.
        advice: One or two sentences telling the reader what to do.
        details: Technical hint for administrators.

    Returns:
        A ``text/html`` response carrying the page.
    """
    page = (
        "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        f"<title>{html.escape(heading)}</title>"
        # The light palette: its canvas, text, secondary text and link.
        "<style>body{font-family:system-ui,-apple-system,\"Segoe UI\",Roboto,"
        "Helvetica,Arial,sans-serif;margin:0;padding:48px 20px;"
        "max-width:36em;line-height:1.5;color:#0b0f14;background:#f8fafc}"
        "h1{font-size:1.4em;font-weight:600;margin:0 0 .5em}"
        "details{margin-top:2em;color:#4a5666}summary{cursor:pointer}"
        "a{color:#1f6fe5;text-decoration:none}a:hover{text-decoration:underline}"
        "</style></head><body>"
        f"<h1>{html.escape(heading)}</h1>"
        f"<p>{html.escape(advice)}</p>"
        f"<p><a href=\"/\">Go to the {html.escape(PRODUCT_NAME)} start page</a></p>"
        "<details><summary>For the server administrator</summary>"
        f"<p>{html.escape(details)}</p></details>"
        f"<p style=\"color:#8391a0;font-size:.85em\">HTTP {status}</p>"
        "</body></html>"
    )
    return _http_response(
        status, "text/html; charset=utf-8", page.encode("utf-8"),
    )


def _read_media_file(name: str) -> bytes | None:
    """Return the bytes of the media file *name* if it is a real file inside a media folder.

    Performs the symlink-safe containment check, the ``is_file`` stat and
    the read together so callers can run the whole lot in one worker
    thread.  Any :class:`OSError` (e.g. ``ELOOP`` from a symlink cycle
    hit by ``resolve()``) or :class:`ValueError` (a NUL byte in the
    path) is treated as "not found".

    Args:
        name: Candidate path beneath a folder of :func:`_media_folders`.

    Returns:
        The file contents as a page is to get them
        (:func:`~kiss.server.helpers.read_media`), or ``None`` when
        the path escapes every media folder, is not a regular file, or
        cannot be resolved or read.  A file that no folder has while
        an update has one away is looked for again
        (:func:`~kiss.server.helpers.media_looks`).
    """
    try:
        for _ in media_looks():
            for folder in _media_folders():
                # Check and read the same resolved path, so a symlink that
                # changes target between the two cannot serve unchecked bytes.
                resolved = (folder / name).resolve()
                if resolved.is_relative_to(folder.resolve()) and resolved.is_file():
                    return read_media(name, resolved)
    except (OSError, ValueError):
        return None
    return None


async def _logged(
    coro: Coroutine[Any, Any, None], msg: str, level: int = logging.DEBUG,
) -> None:
    """Await *coro*, logging any exception as *msg* at *level* (a background task body).

    Args:
        coro: The coroutine to run.
        msg: The log message of a failure (the traceback is attached).
        level: The logging level of that message.
    """
    try:
        await coro
    except Exception:
        logger.log(level, msg, exc_info=True)


async def _cancel_task(task: asyncio.Task[None] | None) -> None:
    """Cancel *task* (if any) and wait for it to unwind.

    Only a cancellation of the awaiting task that arrives during the
    wait propagates (``asyncio.wait`` raises it); the cancelled
    *task*'s own ``CancelledError`` stays in it, so a caller that is
    itself already unwinding from a cancellation (``stop_async`` in a
    cancelled serving task's ``finally``) is not mistaken for newly
    cancelled.  A task that already died with an exception is logged
    rather than re-raised into the caller's shutdown sequence.

    Args:
        task: The asyncio task to cancel, or ``None`` for a no-op.
    """
    if task is None:
        return
    task.cancel()
    await asyncio.wait({task})
    if not task.cancelled() and task.exception() is not None:
        logger.warning(
            "background task %r ended with an error", task, exc_info=task.exception(),
        )


def _read_log_from(path: Path, offset: int) -> bytes:
    """Return the bytes of the append-only log *path* from *offset* on.

    Seeks instead of reading the whole file: the update log grows for
    the lifetime of the installation.  Blocking; run it off the loop.

    Args:
        path: The log file.
        offset: Byte position where the wanted slice begins.

    Returns:
        The slice, or ``b""`` when the log cannot be read.
    """
    try:
        with open(path, "rb") as log:
            log.seek(offset)
            return log.read()
    except OSError:
        return b""


def _close_listener(listener: WebSocketServer) -> None:
    """Stop *listener* from accepting, at once, and have the library close its connections.

    The library closes a listener in a task, the listening sockets
    first.  A loop that ends cancels its tasks (``asyncio.run``), and
    one that had not run yet left the sockets open, accepting for
    nobody, with nothing able to close them (the library closes a
    listener once): they are closed here.
    """
    listener.close()
    listener.server.close()


def _close_orphaned_listener(bind: asyncio.Future[WebSocketServer]) -> None:
    """Close a listener whose creator was cancelled while awaiting the bind.

    Done-callback installed by :meth:`RemoteAccessServer._serve_wss` on
    the shielded ``serve()`` future when the outer await is cancelled;
    retrieving the exception also silences "exception never retrieved".

    Args:
        bind: The completed ``websockets.serve`` future.
    """
    if not bind.cancelled() and bind.exception() is None:
        _close_listener(bind.result())


def _sender_stamps(cmd: dict[str, Any]) -> dict[str, Any]:
    """Return the stamps that say whose command *cmd* is, for a command built on its behalf.

    ``ServerApi.dispatch`` stamps every command of a connection with
    its sender (``user``, ``isOwner``; a server that tells one stay of
    a user from the next adds ``userEpoch``).  A handler that builds
    further commands for that connection and hands them straight to
    the backend copies the stamps, so that each is answered as its
    sender's: a command without them is the owner's.  A ``/file/``
    link keeps them for as long as it lasts
    (:meth:`RemoteAccessServer._file_link`).

    Args:
        cmd: The stamped command that caused the new ones.
    """
    stamps = {"user": cmd.get("user", ""), "isOwner": cmd.get("isOwner", True)}
    if "userEpoch" in cmd:
        stamps["userEpoch"] = cmd["userEpoch"]
    return stamps


_browser_handoffs_lock = threading.Lock()
_browser_handoffs_server: RemoteAccessServer | None = None
"""The server whose browser hand-offs are the process's, under the lock above.

A server that binds its port registers its own in place of those before,
and a server that stops unregisters only its own: registered and
unregistered each in one step, so that a stop which the process's next
daemon overtakes takes none of that daemon's down.
"""

_live_servers_lock = threading.Lock()
_live_servers: weakref.WeakSet[RemoteAccessServer] = weakref.WeakSet()
"""The servers of this process that listen and have not stopped, under the lock above.

What the process has one of is theirs together.  No guest's program may
connect to the port of any of them
(:meth:`RemoteAccessServer._join_live_servers`), and the MCP connections
and the talk player are ended by a server that stops while no other
serves (:func:`_end_for_the_process`).  Held weakly: a
server that was dropped without a stop serves nothing once it is
collected, and is not counted from then on.
"""


def _block_live_ports() -> None:
    """Keep the guests' programs from every port a live server listens on.

    Called under :data:`_live_servers_lock` by the server that joined or left.
    """
    guest.set_blocked_ports(
        port for server in _live_servers for port in server._listening_ports
    )


_process_teardown_lock = threading.Lock()
"""Held while a server that stops ends what the process has one of.

A server that binds meanwhile is not seen by the one that ends them,
and its tasks would connect and talk through what is being ended: it
takes no request before the lock is free
(:func:`_await_process_teardown`).  Taken before :data:`_live_servers_lock`,
never inside it.
"""


def _end_for_the_process(end: Callable[[], object]) -> None:
    """Run *end*, which ends something the process has one of, unless a server of it serves.

    Args:
        end: The blocking teardown.  Runs under
            :data:`_process_teardown_lock`, so that the look at
            :data:`_live_servers` and the teardown are one step for a
            server that joins them meanwhile.
    """
    with _process_teardown_lock:
        with _live_servers_lock:
            live = bool(_live_servers)
        if not live:
            end()


def _await_process_teardown() -> None:
    """Wait for the teardown in flight of what the process has one of (blocking).

    For a server that has joined :data:`_live_servers`: none starts
    from then on, and the one that started before has ended on return.
    """
    with _process_teardown_lock:
        pass


def _off_the_loops_executor[T](
    work: Callable[[], T], worker: ThreadPoolExecutor | None = None,
) -> asyncio.Future[T]:
    """Start the blocking *work* on a thread that is not one of the running loop's executor.

    On a loop the server was started on
    (:meth:`RemoteAccessServer.start_async`) that executor is an
    embedder's: work in its queue waits for whatever else runs there,
    and work that waits long on one of its workers keeps the rest
    waiting.

    Args:
        work: The blocking call; runs in the caller's context, as with
            ``asyncio.to_thread``.
        worker: The caller's executor of one thread, for work that
            recurs.  A thread is started for *work* otherwise.

    Returns:
        The future of *work*.
    """
    executor = worker or ThreadPoolExecutor(max_workers=1, thread_name_prefix="kiss-web-own")
    job = asyncio.get_running_loop().run_in_executor(
        executor, partial(contextvars.copy_context().run, work),
    )
    if worker is None:
        executor.shutdown(wait=False)  # Its thread ends with the work.
    return job


async def _off_loop_to_the_end[T](
    work: Callable[..., T], *args: object, worker: ThreadPoolExecutor | None = None,
) -> T:
    """Run the blocking *work* off the loop and wait for its end, a cancellation included.

    A cancelled ``asyncio.to_thread`` ends the wait, not the worker:
    what the caller does next (a rollback, a shutdown) would overtake
    the worker, which then takes or writes for a server that is gone.
    Here a cancelled caller goes on waiting, and is cancelled once the
    worker has ended: what it took can be given back, what it wrote
    taken back.  The loop runs meanwhile.  The wait is for the
    executor's future, not for a task around it: the tasks are all
    cancelled when their loop ends (``asyncio.run``).

    The work is a step of a start, of its rollback or of a stop, or one
    that a stop waits for: it has a thread that the loop's executor
    cannot keep from it (:func:`_off_the_loops_executor`).  A stop that
    waited in an embedder's queue stayed advertised meanwhile, or
    listening, behind the start it was to interrupt.

    Args:
        work: The blocking call; runs in the caller's context, as with
            ``asyncio.to_thread``.
        args: Its arguments.
        worker: As for :func:`_off_the_loops_executor`.

    Returns:
        What *work* returned.

    Raises:
        asyncio.CancelledError: The caller was cancelled meanwhile.  The
            work has ended all the same, and what it raised is dropped.
    """
    job = _off_the_loops_executor(partial(work, *args), worker)
    try:
        return await asyncio.shield(job)
    except asyncio.CancelledError:
        while not job.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait([job])
        if not job.cancelled():
            job.exception()  # retrieved: the cancellation is what the caller is told
        raise


class RemoteAccessServer:
    """Web server providing remote browser access to KISS Sorcar.

    Serves the Sorcar chat page and bridges commands/events over a
    WebSocket: plain HTTP for peers on this machine's loopback, TLS for
    everything else (see ``_HeadAwareServerConnection``); a self-signed
    certificate is auto-generated in ``$KISS_HOME/tls/`` when
    *certfile*/*keyfile* are not
    provided.  Optionally starts a ``cloudflared`` tunnel so the server
    is reachable from the public internet without manual port-forwarding
    or DNS setup.

    When *tunnel_token* is provided, a **named tunnel** is used, giving
    a fixed URL that persists across restarts.  Without a token, a
    quick-tunnel is created with a random ``*.trycloudflare.com`` URL.

    A named tunnel's public hostname is configured in the Cloudflare
    Zero Trust dashboard and is **not** embedded in the token, nor
    echoed by ``cloudflared`` in a parseable form.  To advertise the
    public URL to clients (in ``$KISS_HOME/remote-url.json`` and via the
    ``remote_url`` WebSocket broadcast), the user must supply that URL
    via *tunnel_url*, the ``CLOUDFLARE_TUNNEL_URL`` env var, or the
    ``tunnel_url`` key in ``$KISS_HOME/config.json``.

    Args:
        host: Bind address (default ``"0.0.0.0"`` for all interfaces).
        port: TCP port for both HTTPS and WSS (default ``8787``).
        use_tunnel: If True, start a tunnel on launch: ``cloudflared``
            unless *tunnel_backend* is given.
        tunnel_token: Cloudflare named-tunnel token for a fixed URL.
            When set, ``cloudflared tunnel run --token <TOKEN>`` is
            used instead of a quick-tunnel.
        tunnel_url: Public ``https://`` URL of the named tunnel as
            configured in the Cloudflare dashboard.  Only meaningful
            when *tunnel_token* is set.  When provided, this URL is
            returned to clients once the tunnel registers a connection.
        work_dir: The default working directory of the daemon's tasks
            (default: the stored one, else the home directory; see
            :func:`kiss.core.user_config.startup_work_dir`).
        certfile: Path to a PEM certificate file for TLS.
        keyfile: Path to a PEM private key file for TLS.
        ntfy_base_url: Base URL of the ntfy server the active tunnel
            URL is posted to (default the real ``https://ntfy.sh``).
            Tests inject a local emulator here so they never post to
            the production discovery topic.
        tunnel_backend: The tunnel to run in place of ``cloudflared``;
            None (the default) for the ``cloudflared`` tunnels
            described above.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8787,
        use_tunnel: bool = False,
        tunnel_token: str | None = None,
        tunnel_url: str | None = None,
        work_dir: str | None = None,
        certfile: str | None = None,
        keyfile: str | None = None,
        url_file: str | Path | None = None,
        local_endpoint_file: str | Path | None = None,
        ntfy_base_url: str = _NTFY_BASE_URL,
        scheduler: bool = True,
        tunnel_backend: TunnelBackend | None = None,
    ) -> None:
        load_api_keys()
        # ``saveConfig`` was the only caller of apply_config_to_env, so
        # a freshly started daemon kept the DECLARED default budget
        # until the user happened to open and close the settings panel.
        # Applying the persisted config here makes every process start
        # in the state the user last saved.
        cfg = load_config()
        apply_config_to_env(cfg)

        self.host = host
        self.port = port
        self.use_tunnel = use_tunnel
        self.tunnel_token = tunnel_token
        self.tunnel_url = tunnel_url
        # The tunnel of a provider other than cloudflared; None for
        # cloudflared, which this class runs itself.
        self._tunnel_backend = tunnel_backend
        if tunnel_backend is not None:
            tunnel_backend.notify = self._post_tunnel_login
        self._ssl_certfile: str | None = certfile
        self._ssl_keyfile: str | None = keyfile
        self._ssl_context: ssl.SSLContext | None = None
        self._url_file: Path = Path(url_file) if url_file else remote_url_file()

        # The default working directory: *work_dir*, else the stored
        # one, else the home directory (stored on that first start).  A
        # filesystem root (persisted by a pre-guard client, or a
        # degenerate launcher argument) never becomes it: it would root
        # every unstamped command — and the @-mention file scan — at
        # the whole disk.  ``""`` (a home directory that is a root)
        # leaves ``AgentServer`` its own (also root-guarded) fallback.
        # Where the users of the machine have a Drive home, the owner's
        # is the folder when none was chosen (``drive_home``).
        self.work_dir: str = drive_home.default_work_dir(startup_work_dir(work_dir), work_dir)
        # Whether this daemon owns the cron scheduler (see
        # :meth:`_serve_async`).  ``False`` for a private daemon that
        # must never run the user's scheduled jobs nor take part in the
        # cron hand-over between homes: a benchmark daemon.
        self._scheduler = scheduler

        self._voice_speaker_identifier: SpeakerIdentifier | None = None
        self._voice_speaker_broken = False
        self._voice_speaker_lock = threading.Lock()
        # The utterances of the composer's mic that pages are recording.
        self._dictation = DictationStreams(self._send_voice_partial)

        self._printer = WebPrinter()
        self._printer.work_dir = self.work_dir
        self._agent_server = self._new_agent_server()
        if self.work_dir:
            self._agent_server.work_dir = self.work_dir
        # Where a sign-in page goes: the browser of the machine the
        # task's user sits at, which may be another daemon's.
        self.user_browser = UserBrowser(self._printer, self._agent_server.browser_tabs)
        self._server_api = self._new_api()

        self._tunnel_proc: subprocess.Popen[str] | None = None
        self._tunnel_metrics_port: int | None = None
        self._tunnel_unhealthy_ticks = 0
        self._tunnel_started_at: float | None = None
        self._tunnel_failure_count = 0
        self._tunnel_next_retry = 0.0
        self._tunnel_adopted_pid: int | None = None
        self._tunnel_rate_limited = False
        self._tunnel_force_restart_count = 0
        self._tunnel_force_restart_next_allowed = 0.0
        # Serialises publishing a freshly spawned cloudflared into
        # ``_tunnel_proc`` against ``_stop_tunnel``: cancelling the
        # watchdog task does not stop the ``_start_tunnel`` in flight on
        # its thread, so without this a stop could see "no
        # process" and the start could publish a live one afterwards.
        self._tunnel_lock = threading.Lock()
        self._tunnel_stopped = False
        # ``_detach_tunnel`` ran: a spawn that publishes afterwards hands
        # its cloudflared to the next daemon instead (see there).
        self._tunnel_detached = False
        # A Settings sheet changed the tunnel's settings
        # (``_switch_tunnel_from_thread``): the next tunnel check
        # replaces the running tunnel by the one they name
        # (``_switch_tunnel``), and until it has withdrawn that
        # tunnel's URL ``_tunnel_status`` names none.
        self._tunnel_switch_wanted = False
        self._ntfy_base_url = ntfy_base_url
        self._last_posted_url: str | None = None
        # Consecutive failed ntfy posts and the earliest time of the
        # watchdog's next try; see :meth:`_post_url_if_changed`.
        self._ntfy_failure_count = 0
        self._ntfy_next_retry = 0.0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ws_server: Any = None
        # Second WSS listener bound to 127.0.0.1:<port> beside the
        # wildcard one; see :meth:`_bind_loopback_alias`.
        self._ws_loopback_server: Any = None
        # Raw transports of connections still sniffing their first byte
        # or in their TLS handshake (``_HeadAwareServerConnection``);
        # closed with the listeners.
        self._sniffing: set[Any] = set()
        # ``(stamp, remote_password)`` of config.json: the password and
        # the file's stat stamp it was read under, published as ONE
        # tuple so the two can never come from different reads; see
        # :meth:`_stored_remote_password`.
        self._remote_password_cache: tuple[tuple[int, int, int] | None, str] = (None, "")
        # The password-authenticated (``"remote"``) connections and
        # their ``conn_state``: sent nothing more once their password
        # is no longer the one in force (:meth:`_password_session_stale`).
        self._password_sessions: dict[Any, dict[str, Any]] = {}
        # The open connections of other machines' links, each with the
        # public key its machine was admitted by (``_register_link``).
        self._machine_links: dict[Any, bytes] = {}
        self._printer.revoked = self._password_session_stale
        # Where same-machine clients learn this daemon's URL and the
        # per-start secret that marks them as local (see
        # :mod:`kiss.agents.sorcar.local_endpoint`).  Written once the WSS
        # listener is bound; removed on shutdown while it is still ours.
        self._local_endpoint_file: Path = (
            Path(local_endpoint_file) if local_endpoint_file
            else local_endpoint.default_endpoint_path()
        )
        self._local_token: str = local_endpoint.new_token()
        # The brand's $KISS_HOME/services.d helpers (Seamless Loop's hub
        # relay): started once the endpoint file they read is written,
        # stopped with the daemon.
        self._services = Services()
        # Set by start_private_async: only token-authenticated local
        # clients may use the daemon, never a remote password.
        self._local_only: bool = False
        # The pending self-SIGTERM of a "Server reset" click; a second
        # click while it is pending is a no-op, ``stop_async`` cancels it.
        self._server_reset_handle: asyncio.TimerHandle | None = None
        # Tabs whose merge outlived a shutdown grace period already
        # (:meth:`_await_active_merges`).
        self._merges_given_up: set[str] = set()
        # The HTML documents pages staged for "Open in Browser".
        self._html_views = html_views.HtmlViews()
        # The videos and sounds content tabs play, and the files they
        # download, by the token of their /file/ link.
        self._file_links = file_links.FileLinks()
        self._watchdog_task: asyncio.Task[None] | None = None
        self._ping_tasks: dict[Any, asyncio.Task[None]] = {}
        self._tunnel_check_task: asyncio.Task[None] | None = None
        self._tls_refresh_task: asyncio.Task[None] | None = None
        self._machine_inbox_task: asyncio.Task[None] | None = None
        # The registered machines by public key (``_machine_keys``),
        # with the revision of ``machines.json`` they were read at.
        self._machine_keys_cache: tuple[object, dict[bytes, str]] = (None, {})
        self._latest_version: str | None = None
        self._version_check_task: asyncio.Task[None] | None = None
        self._history_archive_task: asyncio.Task[None] | None = None
        # Set when the server stops: ends the archive pass under way, which
        # runs on a worker thread that a cancelled task does not stop.
        self._history_archive_stop = threading.Event()
        self._task_eta_sweep_task: asyncio.Task[None] | None = None
        self._machines_watch_task: asyncio.Task[None] | None = None
        self._user_settings_watch_task: asyncio.Task[None] | None = None
        self._shutdown_initiated = False
        # Tasks whose worker the shutdown sweep could not stop, and that
        # worker; see :meth:`_force_exit_if_worker_stuck`.
        self._stuck_workers: list[tuple[str, threading.Thread]] = []
        # True once this instance's listener was bound: from then on it
        # may have admitted agent tasks; see :meth:`start_async`.
        self._listened = False
        # Cleared while a start waits for what its requests are answered
        # with: the tabs of the daemon it replaces
        # (:meth:`_bind_listeners`), and what a server of this process
        # that stopped is still ending (:func:`_await_process_teardown`).
        # No request is answered until then (:meth:`_process_request`).
        self._may_answer = asyncio.Event()
        self._may_answer.set()
        # Whether the last :meth:`_write_local_endpoint_file` published
        # this server's endpoint; see :meth:`_watchdog_reclaim_loopback`.
        self._endpoint_published = False
        # Ends the connector sync this server started (:meth:`_bind_listeners`).
        self._hosted_sync = threading.Event()
        self._shutdown_future: asyncio.Future[None] | None = None
        self._local_url = f"http://localhost:{self.port}"
        self._active_url: str | None = None
        # Stamp of the latest ``remote_url`` publication; see
        # :meth:`_broadcast_remote_url`.
        self._url_publish_gen = 0
        # Same for the ``update_available`` state (see
        # :meth:`_broadcast_update_available`).
        self._update_publish_gen = 0
        # The watchdog's in-flight LAN-URL republish (see
        # :meth:`_republish_urls`); tracked so shutdown can cancel it.
        self._republish_task: asyncio.Task[None] | None = None
        # The announcement of the tunnel URL to the registered machines,
        # and whether a URL was published since it last began; see
        # :meth:`_announce_tunnel_url`.
        self._announce_task: asyncio.Task[None] | None = None
        self._announce_wanted = False
        # Serialises the URL-file writers; see :meth:`_write_url_file_sync`.
        self._url_file_lock = threading.Lock()
        # Stamp of the URL file as this server last wrote it (``None``:
        # never); the ownership witness of :meth:`_remove_own_url_file`.
        self._url_file_stamp: tuple[int, int, int] | None = None
        self._last_ips: frozenset[str] = frozenset()
        # PEM of the auto-generated server certificate the live SSL
        # context is serving; see :meth:`_refresh_tls_cert`.
        self._tls_loaded_cert: bytes = b""
        self._pending_ip_change: frozenset[str] | None = None
        self._pending_ip_change_count: int = 0
        self._auth_failures: dict[str, list[float]] = {}
        self._setup_users()
        self._install_root: Path = _KISS_AI_ROOT
        self._update_log_path: Path = machine_home() / "update.log"
        self._update_proc: subprocess.Popen[bytes] | None = None
        self._update_starting = False
        self._update_watch_task: asyncio.Task[None] | None = None
        # Finishes the restart an installer deferred while tasks ran
        # (_deferred_restart_loop).
        self._deferred_restart_task: asyncio.Task[None] | None = None
        # "Update when idle": ``_update_when_idle_task`` polls the agent
        # registry and runs the installer once no task is in flight.  It
        # stays tracked (for shutdown) until it finishes; ``_armed`` is
        # the generation of the poller still waiting for idle (0 once
        # it launched or was cancelled), i.e. non-zero while a Cancel
        # can still call it off.  Every arm takes a fresh generation and
        # a poller's idle check acts only on its own, so a cancelled
        # poller cannot consume a re-arm that belongs to a NEW poller.
        self._update_when_idle_task: asyncio.Task[None] | None = None
        self._update_when_idle_armed = 0
        self._update_when_idle_gen = 0
        self._update_models_log_path: Path = (
            machine_home() / "update_models.log"
        )
        self._update_models_argv: list[str] = [
            sys.executable,
            "-m",
            "kiss.scripts.update_models",
            "--model-info",
            str(machine_home() / "MODEL_INFO.json"),
        ]
        self._update_models_proc: subprocess.Popen[bytes] | None = None
        self._update_models_starting = False
        self._update_models_watch_task: asyncio.Task[None] | None = None
        self._lifecycle_lock = asyncio.Lock()
        # The shutdown in flight, which every ``stop_async`` waits for.
        self._stop_task: asyncio.Task[None] | None = None
        # The port of every socket of the listener, for the guests' port
        # blocklist (see ``_join_live_servers``, which assigns it under
        # ``_live_servers_lock``).
        self._listening_ports: frozenset[int] = frozenset()
        # What handled each signal :meth:`start` routed to this server,
        # until :meth:`_restore_signal_handlers` gives it back.
        self._signals_before: dict[int, Any] = {}
        # Whether ``_on_sea_commands_changed`` is subscribed to the SEA
        # slash-command registry (see ``_start_sea_command_watcher``).
        self._sea_command_subscribed = False

    async def _process_request(
        self, connection: ServerConnection, request: Request
    ) -> Response | None:
        """Serve HTTP requests for the HTML page and static assets.

        Returns a :class:`Response` for regular HTTP requests, or
        ``None`` to let the WebSocket handshake proceed for ``/ws``.

        This is the choke point of the no-password lockdown for every
        PARSED request: when the configured ``remote_password`` is
        empty, EVERY request from a non-loopback peer — the HTML
        page, static assets, the trajectory data endpoints, and the
        ``/ws`` WebSocket upgrade itself — is refused with ``403``.
        (The one request kind answered before the parser runs, the
        HEAD health check, applies the same rule in
        :func:`_head_health_response`.)  The one exception is the
        upgrade that may open the link of a registered machine
        (:meth:`_may_be_machine_link`), whose handshake admits that
        machine's key and no password.  Without this gate the
        default ``0.0.0.0`` bind would let any LAN machine
        authenticate with the empty password.  Legitimate remote
        traffic is unaffected: it arrives via the local cloudflared
        tunnel (a loopback peer), and the tunnel is only started (or
        kept alive) when a password is configured.

        Args:
            connection: The server connection (used for the peer
                address check above).
            request: The incoming HTTP request.

        Returns:
            An HTTP response, or ``None`` for WebSocket upgrade.
        """
        if (
            not _connection_peer_is_loopback(connection)
            and not self._stored_remote_password()
            and not self._may_be_machine_link(request)
        ):
            addr = getattr(connection, "remote_address", None)
            if addr is None:
                # A lost TLS connection has no peer address any more: its
                # client is gone, not shown to be remote, and is refused
                # like every peer that cannot be shown to be local.
                logger.debug("Refusing a request whose client has gone")
            else:
                logger.warning(
                    "Refusing non-localhost request from %s: "
                    "no remote password is set", addr,
                )
            return _no_password_refusal()
        # A request waits here while a start takes the tabs over
        # (:meth:`_bind_listeners`): none is answered on the tabs read
        # when this server was built, nor while a server of this process
        # that stopped ends the MCP connections and the talk player.
        await self._may_answer.wait()
        try:
            path = unquote(urlsplit(request.path).path)
        except ValueError:
            # A target ``urlsplit`` cannot parse (``//[``) matches no route.
            path = request.path
        if path in ("", "/"):
            # Rendered per page load (off-thread: it reads the
            # template, TIPS.md and the trick files), never cached
            # for the daemon's lifetime — the page embeds
            # ``window.__TRICKS__``, and a list frozen at startup made
            # the Inject panel disagree with the daemon's own
            # ghost-text completions (which re-read the files) as
            # soon as the user edited ``MY_INJECTION.md``.
            html_page = await asyncio.to_thread(_build_html)
            return _http_response(
                200, "text/html; charset=utf-8", html_page.encode("utf-8"),
            )
        if path == "/ws":
            if (
                "Sec-WebSocket-Extensions" in request.headers
                and self._on_this_machine(connection, request)
            ):
                # A page on this machine: its frames never touch a wire, and
                # deflating them costs the event loop more than sending them
                # (125 us for an event of 4 KiB).  Without the offer the
                # handshake agrees on no compression; anybody a network or a
                # tunnel carries keeps it.
                del request.headers["Sec-WebSocket-Extensions"]
            return None
        if simpleapp is not None and (
            path == simpleapp.PREFIX or path.startswith(simpleapp.PREFIX + "/")
        ):
            # The Baby TV app (singularity.simpleapp): its socket, the page the
            # web app's baby button switches to, and the page's files.
            if path == simpleapp.WS_PATH:
                return None
            return _http_response(*await asyncio.to_thread(simpleapp.http_reply, path))
        if sdlc is not None and (path == sdlc.PREFIX or path.startswith(sdlc.PREFIX + "/")):
            # The SDLC app (singularity.sdlc): its two sockets, the pages of
            # the team and of an outside tester, and the pages' files.
            if path in (sdlc.WS_PATH, sdlc.GUEST_WS_PATH):
                return None
            return _http_response(*await asyncio.to_thread(sdlc.http_reply, path))
        if path == "/sw.js":
            # The offline app-shell service worker (media/sw.js with
            # the precache manifest filled in).  Served from the site
            # root so its scope covers "/"; the no-store headers of
            # _http_response make every navigation's update check
            # fetch the current script.
            sw_script = await asyncio.to_thread(_build_service_worker)
            return _http_response(
                200, "text/javascript; charset=utf-8", sw_script.encode("utf-8"),
            )
        if path == "/manifest.webmanifest":
            manifest = await asyncio.to_thread(_build_manifest)
            return _http_response(
                200, "application/manifest+json; charset=utf-8", manifest.encode("utf-8"),
            )
        if path in ("/trajectories", "/trajectories/"):
            return _http_response(
                200,
                "text/html; charset=utf-8",
                await asyncio.to_thread(TRAJECTORY_TEMPLATE.read_bytes),
            )
        extra = await self._extra_route(connection, request, path)
        if extra is not None:
            return extra
        if path == "/api/jobs":
            return await self._trajectory_refusal(connection, request) or _http_response(
                *await asyncio.to_thread(sorcar_api.ServerApi.trajectory_jobs),
            )
        if path.startswith("/api/jobs/") and path.endswith("/trajectories"):
            # The job name (already URL-decoded with the whole path)
            # is checked and the payload built by the server API.
            return await self._trajectory_refusal(connection, request) or _http_response(
                *await asyncio.to_thread(sorcar_api.ServerApi.job_trajectories, path),
            )
        if path == standalone_app.APP_WINDOW_API:
            # kiss-app asks whether the standalone app's popup window
            # (macOS) is connected.
            return _http_response(
                200,
                "application/json; charset=utf-8",
                json.dumps(standalone_app.app_window_state()).encode(),
            )
        if path == standalone_app.APP_WINDOW_POSITION_API:
            # The standalone app's popup asks where the window server
            # has its window (macOS, media/appWindow.js).
            return await self._app_window_position(connection, request)
        if path == DAEMON_API:
            # The page asks, on every auth_ok, which daemon process it
            # reached; a changed answer after a reconnect reloads it.
            version = await asyncio.to_thread(_read_version)
            return _http_response(
                200,
                "application/json; charset=utf-8",
                json.dumps({"instance": DAEMON_INSTANCE, "version": version}).encode(),
            )
        if path == WEBCLIP_PATH:
            # A signed configuration profile that puts a full-screen
            # icon for the webapp on an iPhone's Home Screen (the "..."
            # menu's "iPhone Home Screen" item).  The MIME type is what
            # makes Safari offer the install; no Content-Disposition,
            # because ``attachment`` sends the file to the Files app
            # instead of the profile installer.  The URL is the one a
            # phone can reach (tunnel, else LAN); without one there is
            # nothing to put on a Home Screen.
            webclip_url = await asyncio.to_thread(self._webclip_url)
            if not webclip_url:
                return _error_page(
                    404,
                    "There is no address to put on a Home Screen yet",
                    f"{PRODUCT_NAME} is only reachable from this computer "
                    "right now: it publishes no tunnel URL and no LAN URL. "
                    "Set a remote password in Settings, then try again "
                    "from the phone.",
                    f"{WEBCLIP_PATH} needs a tunnel or LAN URL; "
                    "_webclip_url() returned ''.",
                )
            profile = await asyncio.to_thread(_webclip_profile, webclip_url)
            return _http_response(200, WEBCLIP_MIME, profile)
        if path == "/ca.crt":
            # The auto-generated local CA certificate (public data, no
            # key) so a phone on the LAN can install and trust it and
            # stop warning about the Local/LAN URLs.  The MIME type
            # makes iOS offer the profile installer; the filename
            # keeps Android's download recognisable.  Absent when the
            # daemon runs with an explicit --certfile pair.
            ca_bytes = await asyncio.to_thread(
                _local_ca_cert_bytes,
            ) if self._serves_local_ca else None
            if ca_bytes is None:
                return _error_page(
                    404,
                    "There is no certificate to download here",
                    "This server runs with its own certificate files, so "
                    "it has no local CA certificate to install. Go back "
                    "to the start page.",
                    "/ca.crt is only served when the daemon generated "
                    "its own local CA (no --certfile/--keyfile).",
                )
            return _http_response(
                200, "application/x-x509-ca-cert", ca_bytes,
                [("Content-Disposition",
                  'attachment; filename="kiss-sorcar-local-ca.crt"')],
            )
        if path == "/voice-model.tar.gz":
            model_file = await asyncio.to_thread(_ensure_voice_model)
            if model_file is None:
                return _error_page(
                    502,
                    "The voice model could not be downloaded",
                    "The server could not fetch the speech-recognition "
                    "model right now. Check the server's internet "
                    "connection and try again in a minute.",
                    "_ensure_voice_model() returned None: the download "
                    "from the model host failed or timed out.",
                )
            # A sibling process (a second daemon, a test beside a live
            # one) may be publishing its own download of the archive at
            # this very moment; on Windows its ``os.replace`` denies a
            # plain open of the name for a few milliseconds.
            body = await asyncio.to_thread(read_bytes_waiting_for_writer, model_file)
            return _http_response(200, "application/gzip", body)
        if path.startswith("/view/"):
            return await self._html_view_response(path)
        if path.startswith("/file/"):
            return await asyncio.to_thread(self._file_link_response, path, request)
        if path.startswith("/media/"):
            media_body = await asyncio.to_thread(_read_media_file, path[7:])
            if media_body is not None:
                return _http_response(200, _media_type(path[7:]), media_body)
        return _error_page(
            404,
            "There is nothing at this address",
            "The link may be old or mistyped. Go to the start page to "
            f"open {PRODUCT_NAME}.",
            f"No route matches {path[:200]!r}.",
        )

    async def _html_view_response(self, path: str) -> Response:
        """Answer ``GET /view/<token>/<name>`` with the document staged under the token.

        The "Open in Browser" button of an HTML content tab uploads the
        document (:meth:`_handle_stage_html_view`) and opens this
        address in a new browser tab at the same moment, so the request
        waits for an upload still on its way
        (:meth:`~kiss.server.html_views.HtmlViews.get`).  The document
        goes out under :data:`~kiss.server.html_views.RESPONSE_HEADERS`
        and in no other way: sandboxed into an opaque origin, its
        scripts cannot reach the chat page this host serves.  The HTML
        document is never read from disk for this route, and the name
        after the token only labels the browser tab.

        A request shows no credential but the address itself, so a
        document is served only while the daemon still works for the
        sender of the ``stageHtmlView`` that carried it
        (``TaskRunner._removed_user_refusal``) and that sender's files
        are open.  This daemon serves one user, the owner, whose
        documents are always served; one that serves several serves
        none of a guest whose stay ended since or whose files are
        locked or closed, and keeps it no longer.

        Args:
            path: The request's URL-decoded path, starting ``/view/``.

        Returns:
            The document, or a 404 page when none is staged under the
            token (never staged, dropped for newer ones or with what
            the daemon kept for its sender, or lost with a daemon
            restart).
        """
        document = await self._html_views.get(
            path.split("/")[2], self._agent_server._removed_user_refusal,
        )
        if document is None:
            return _error_page(
                404,
                "This page is no longer available",
                f"Open it again from {PRODUCT_NAME}, with the Open in Browser "
                "button of the file's tab. A large page may still be on its "
                "way: reloading this tab in a moment can show it.",
                "No HTML document is staged under this /view/ token: staged "
                "documents are kept in memory only, the oldest dropped first.",
            )
        return _http_response(
            200, "text/html; charset=utf-8", document, html_views.RESPONSE_HEADERS,
        )

    def _file_link_response(self, path: str, request: Request) -> Response:
        """Answer ``GET /file/<token>/<name>`` with the bytes of the file the token links.

        The link ``openFile`` gave a video or a sound file the page
        plays, or a file no tab can show (:mod:`kiss.server.file_links`).
        A request with a ``Range`` header (a ``<video>`` element's) gets
        that part, at most :data:`_FILE_LINK_CHUNK_BYTES` of it, as a
        206 answer; one without, or with one in another unit than
        bytes, gets the whole file, up to
        :data:`_FILE_LINK_WHOLE_MAX_BYTES`, uncompressed
        (``Accept-Ranges`` keeps :func:`speed_up_response` off it).
        ``?download=1`` makes the
        answer an attachment typed by :func:`_download_mime`.  The file
        is opened again for each request as ``openFile`` opens it, for
        the sender the link was given to (:meth:`_open_linked_file`), and
        the answer is sandboxed and never sniffed, so no document it
        holds runs in the page's origin.  The name after the token only
        labels the file.  Blocking (reads the file).

        Args:
            path: The request's URL-decoded path, starting ``/file/``.
            request: The HTTP request.

        Returns:
            The bytes, a 416 answer for a range past the file's end,
            or an error page for a token no link has or a file that
            can no longer be read.
        """
        try:
            query = urlsplit(request.path).query
        except ValueError:  # a target no URL parser takes links no file
            query = ""
        try:
            opened = self._file_links.open(path.split("/")[2], self._open_linked_file)
        except guest.Refused as exc:
            # A guest of the machine whose files were locked or closed
            # since the link was made, or who may no longer read the
            # file: the sentence as it is.
            return _error_page(
                404, "This file can no longer be read", str(exc),
                "Opening the linked file was refused.",
            )
        except OSError as exc:
            return _error_page(
                404,
                "This file can no longer be read",
                f"It may have been moved or deleted. Open it again from {PRODUCT_NAME}.",
                f"Opening the linked file failed: {exc}",
            )
        if opened is None:
            return _error_page(
                404,
                "This file link is no longer valid",
                f"Open the file again from {PRODUCT_NAME}.",
                "No file is linked under this /file/ token: links are kept "
                "in memory only, the oldest dropped first.",
            )
        file, f = opened
        download = parse_qs(query).get("download") == ["1"]
        mime = (not download and _stream_mime(file)) or _download_mime(file)
        headers = [
            ("Accept-Ranges", "bytes"),
            ("Content-Security-Policy", "sandbox"),
            ("X-Content-Type-Options", "nosniff"),
            ("Referrer-Policy", "no-referrer"),
        ]
        if download:
            headers.append(
                ("Content-Disposition", f"attachment; filename*=UTF-8''{quote(file.name)}"),
            )
        with f:
            size = os.fstat(f.fileno()).st_size
            range_header = request.headers.get("Range", "")
            if not file_links.counts_bytes(range_header):
                # The cap holds for the bytes read, not only the stat
                # size: a file still being appended to can outgrow it.
                cap = _FILE_LINK_WHOLE_MAX_BYTES
                body = b"" if size > cap else f.read(cap + 1)
                if size > cap or len(body) > cap:
                    return _error_page(
                        413,
                        "This file is too large to fetch whole",
                        "Play it in its tab, or copy it off the machine another way.",
                        f"Over {_FILE_LINK_WHOLE_MAX_BYTES} bytes, the most a /file/ "
                        "answer without a Range header carries.",
                    )
                return _http_response(200, mime, body, headers)
            span = file_links.byte_range(range_header, size, _FILE_LINK_CHUNK_BYTES)
            body = b""
            if span is not None:
                f.seek(span[0])
                body = f.read(span[1] - span[0] + 1)
        if span is None or not body:
            return _http_response(416, mime, b"", [*headers, ("Content-Range", f"bytes */{size}")])
        last = span[0] + len(body) - 1
        return _http_response(
            206, mime, body, [*headers, ("Content-Range", f"bytes {span[0]}-{last}/{size}")],
        )

    def _open_linked_file(
        self, path: Path, work_dir: str, sender: dict[str, Any],
    ) -> BinaryIO | None:
        """Open the file *path* of a ``/file/`` link for *sender*, whom the link was given to.

        A request for a link shows no credential but the link itself,
        so the link is good only while the daemon still works for the
        sender of the ``openFile`` that it answered
        (``TaskRunner._removed_user_refusal``).  This daemon serves one
        user, the owner, whose links always open; one that serves
        several opens none for a guest whose stay ended since: taken
        off the allowed users, the address let in again or not.  The
        file is then opened as :func:`_open_regular_file` opens it.

        Args:
            path: The resolved file.
            work_dir: The work folder of the command.
            sender: The stamps of who sent the command (:func:`_sender_stamps`).

        Returns:
            The open file; ``None`` for a sender nothing is done for
            here any more, whose link is kept no longer
            (:meth:`FileLinks.open <kiss.server.file_links.FileLinks.open>`).

        Raises:
            OSError: As :func:`_open_regular_file`.
            kiss.core.guest.Refused: A guest may not read it.
        """
        if self._agent_server._removed_user_refusal(sender):
            return None
        return _open_regular_file(path, work_dir)

    def _machine_keys(self) -> dict[bytes, str]:
        """Return the public key of every registered machine, with the machine's registry name.

        A machine whose key is here may open a link to this daemon
        (:meth:`ServerApi._admit_machine
        <kiss.server.sorcar.ServerApi._admit_machine>`).  The registry
        is read again when ``machines.json`` changed and costs one
        ``stat`` otherwise, so every frame of a link may ask whether
        its machine is still registered.  What is read is kept only
        when the file is still the one that was stamped, and machines
        read when no file was stamped are not kept: those of a
        registry written and removed again meanwhile were kept as the
        machines of no file, for good.
        """
        registry = machines.machines_file()
        stamp = file_stamp(registry)
        seen, keys = self._machine_keys_cache
        if stamp != seen:
            keys = {}
            for machine in machines.load_machines():
                try:
                    keys[machine_channel.decoded(machine.key)] = machine.name
                except machine_channel.ChannelError:  # an entry of an older version: no key
                    continue
            if file_stamp(registry) == stamp and (stamp is not None or not keys):
                self._machine_keys_cache = (stamp, keys)
        return keys

    def _may_be_machine_link(self, request: Request) -> bool:
        """Whether *request* may open the link of a registered machine.

        The one request a daemon without a remote password takes from
        another host: the WebSocket upgrade at ``/ws``, while a machine
        with a key is registered here (one added over ssh, say).  It
        proves nothing: the handshake that follows admits a registered
        key and nothing else (:meth:`ServerApi.authenticate
        <kiss.server.sorcar.ServerApi.authenticate>`).  A request whose
        target is no URL, or that repeats its ``Upgrade`` header, is
        none.
        """
        try:
            return (
                urlsplit(request.path).path == "/ws"
                and request.headers.get("Upgrade", "").lower() == "websocket"
                and bool(self._machine_keys())
            )
        except (ValueError, LookupError):  # a malformed target, a repeated header
            return False

    def _register_link(self, websocket: Any, key: bytes) -> bool:
        """Register *websocket* as an open link of the machine with the public key *key*.

        Only while that machine is registered, as of this call: the
        look at the registry and the registration are one step of the
        event loop, so a machine removed before it is refused here and
        one removed after it has this connection closed
        (:meth:`_drop_unregistered_links`).  :meth:`_handle_connection`
        forgets the connection when it ends.

        Returns:
            Whether the machine is registered, and the connection with it.
        """
        if key not in self._machine_keys():
            return False
        self._machine_links[websocket] = key
        return True

    def _admit_enrolment(self, request: object, signer: str = "") -> dict[str, Any]:
        """Carry out the enrolment request of a machine that adds this one; return the reply.

        :func:`machine_enrolment.admit
        <kiss.server.machine_enrolment.admit>`, which has this daemon
        let the users of the request in (:meth:`_let_in`), for a
        request from either way in: the sealed
        link of a machine that proved the remote password (*signer*:
        the key that signed its handshake), or the inbox of this
        account (:meth:`_watch_machine_inbox`).  The users it added
        are followed (:meth:`_users_changed`); the
        registry watch tells the pages the machines.  Blocking (the
        registry, ``config.json``).

        Returns:
            The reply, or ``{"error": text}`` for a request that was
            refused: nothing changed then.
        """
        try:
            reply = machine_enrolment.admit(request, self._let_in, signer)
        except machines.MachineError as exc:
            logger.warning("An enrolment request was refused: %s", exc)
            return {"error": str(exc)}
        logger.info(
            "A machine enrolled here: new machines %s, new users %s",
            reply["machines"], reply["users"],
        )
        self._users_changed()
        return reply

    def _peer_is_loopback(self, connection: Any) -> bool:
        """Return True when *connection*'s raw TCP peer is loopback.

        Backend primitive for :meth:`ServerApi.authenticate`; thin
        wrapper over :func:`_connection_peer_is_loopback` (see there
        for the fail-closed / no-forwarded-headers rationale).

        Args:
            connection: A WebSocket server connection (or any object
                with a ``remote_address`` tuple).

        Returns:
            True when the TCP peer is an IPv4/IPv6 loopback address.
        """
        return _connection_peer_is_loopback(connection)

    def _on_this_machine(self, connection: ServerConnection, request: Request) -> bool:
        """Whether *request* is that of a browser page or a program on this machine itself.

        A direct loopback peer (no forwarded client IP: a visitor the
        cloudflared tunnel relays is a loopback peer too) whose request
        names this machine (:func:`_names_this_machine`: not a page of
        another site in a browser here).

        Args:
            connection: The connection the request arrived on.
            request: The HTTP request.

        Returns:
            True for a requester on this machine.
        """
        return (
            _connection_peer_is_loopback(connection)
            and sorcar_api.is_loopback_ip(self._client_ip(connection))
            and _names_this_machine(request)
        )

    async def _app_window_position(
        self, connection: ServerConnection, request: Request,
    ) -> Response:
        """Answer the standalone app's popup that asks where its window is.

        ``GET /api/app-window-position?bounds=<left>,<top>,<width>,<height>``
        (:data:`standalone_app.APP_WINDOW_POSITION_API`) names the
        bounds the popup's page reads.  The answer is
        ``{"position": [left, top], "fit": true}``
        (:func:`standalone_app.app_window_position_answer`): the
        window's place on the window server, ``null`` when that cannot
        be told or the query names no bounds, and whether a window
        larger than its display is to be fitted into it.  The app's
        browser runs on this machine, so only a requester on it is
        answered (:meth:`_on_this_machine`); anybody else is refused
        (403) before the window server is asked, which starts a
        process each time.

        Args:
            connection: The connection the request arrived on.
            request: The HTTP request.

        Returns:
            The JSON answer, or the refusal.
        """
        if not self._on_this_machine(connection, request):
            return _http_response(
                403, "application/json; charset=utf-8",
                b'{"error": "Only the app on this machine has a window to ask about"}',
            )
        answer = await asyncio.to_thread(
            standalone_app.app_window_position_answer, urlsplit(request.path).query
        )
        return _http_response(
            200, "application/json; charset=utf-8", json.dumps(answer).encode(),
        )

    async def _trajectory_refusal(
        self, connection: ServerConnection, request: Request,
    ) -> Response | None:
        """Return the refusal of a trajectory data request, ``None`` when it may be served.

        ``/api/jobs`` and ``/api/jobs/<job>/trajectories`` hand out the
        saved trajectories of every job (prompts, assistant messages,
        tool exchanges) to the ``/trajectories`` page.  The
        no-password lockdown of :meth:`_process_request` admits every
        loopback peer, which a visitor relayed by the cloudflared
        tunnel is, so these two routes authenticate the requester the
        way :meth:`ServerApi.authenticate` does a WebSocket client: a
        direct loopback peer (no forwarded client IP: a browser or
        program on this machine) whose request names this machine
        (:func:`_names_this_machine`: not a page of another site in
        that browser) is served as it is; everybody else must send the
        configured ``remote_password`` as the password of an HTTP
        ``Authorization: Basic`` credential (401 with a
        ``WWW-Authenticate`` challenge otherwise, which a browser on
        the trajectory page answers with its password prompt), and
        nobody is served while no password is set (403).  A guest is
        not served either: the session token of an allowed user, sent
        where the password goes, is answered 403 with
        :data:`kiss.server.users.OWNER_ONLY`, for the trajectories are
        those of the owner's runs: a run saves one only when its caller
        asks for it, and a run made for a guest saves none
        (``Base._save``).  A wrong
        non-empty password counts toward the per-IP lockout shared
        with the handshake (429 while it holds); a credential-less
        request, every page's first fetch, does not, nor does a
        guest's token.  The private
        daemon (:attr:`local_only`) serves nobody: it admits only
        token-authenticated local clients, and an HTTP request carries
        no token, so the loopback admission would hand the owner's
        trajectories to every user of the machine.

        Args:
            connection: The connection the request arrived on.
            request: The HTTP request.

        Returns:
            The refusal response, or ``None`` for an admitted requester.
        """
        if self._local_only:
            return _http_response(
                403, "application/json; charset=utf-8",
                b'{"error": "This private server serves no trajectory data"}',
            )
        if self._on_this_machine(connection, request):
            return None
        ip = self._client_ip(connection)
        lock_remaining = self._auth_lock_remaining(ip)
        if lock_remaining > 0.0:
            return _http_response(
                429, "application/json; charset=utf-8",
                b'{"error": "Too many failed logins; try again later"}',
                [("Retry-After", str(int(lock_remaining) + 1))],
            )
        stored_password = self._stored_remote_password()
        if not stored_password:
            logger.warning(
                "Refusing trajectory request from %s: no remote password is set", ip,
            )
            return _no_password_refusal()
        client_pw = _basic_auth_password(request)
        if password_accepted(client_pw, stored_password):
            return None
        if self._user_session(client_pw):
            return _http_response(
                403, "application/json; charset=utf-8",
                json.dumps({"error": users.OWNER_ONLY}).encode(),
            )
        if client_pw:
            self._record_auth_failure(ip)
        return _http_response(
            401, "application/json; charset=utf-8",
            b'{"error": "The remote password is required"}',
            [("WWW-Authenticate", f'Basic realm="{PRODUCT_NAME}", charset="UTF-8"')],
        )

    def _client_ip(self, websocket: ServerConnection) -> str:
        """Return the source IP of *websocket*, whose bucket is the rate-limit key.

        The public WSS port is reached through the local ``cloudflared``
        tunnel, which connects over **loopback**.  Using the raw TCP
        peer address as the rate-limit key would therefore collapse
        *every* tunnel visitor onto a single ``127.0.0.1`` bucket, so a
        single bad actor's failed guesses (or one user fat-fingering the
        password) would trip the brute-force lockout for **everyone** —
        after which new visitors are refused with ``auth_locked`` and
        never shown the password prompt at all ("the remote webapp
        doesn't ask for a password").

        To key the lockout on the *real* client instead, when the direct
        TCP peer is loopback we trust the client IP that the relay
        (cloudflared, a local reverse proxy) reports in the upgrade
        request headers (:func:`_forwarded_client_ip`).  The
        header is honoured **only** for loopback peers — a non-loopback
        peer connecting directly (bypassing cloudflared) could otherwise
        spoof the header to evade or poison the lockout — so direct
        connections always fall back to their real TCP address.

        Returns:
            A stable per-client string, whose bucket
            (:func:`_auth_bucket`) is the rate-limit key, or
            ``"?"`` when the peer address is unknown or a relayed
            request names no client that can be believed
            (:func:`_forwarded_client_ip`).  A loopback address means
            a client on this machine that no proxy relayed.
        """
        peer_ip = _peer_ip(websocket)
        if peer_ip and sorcar_api.is_loopback_ip(peer_ip):
            forwarded = _forwarded_client_ip(websocket)
            if forwarded:
                return forwarded
        return peer_ip or "?"

    def _auth_lock_remaining(self, ip: str) -> float:
        """Return the seconds left in the rate-limit lock of *ip*'s bucket (0.0 if none).

        A bucket (:func:`_auth_bucket`: an IPv4 address, the /64 of an
        IPv6 address) is locked while it has :data:`_AUTH_FAIL_MAX`
        failures within the most recent :data:`_AUTH_FAIL_WINDOW`
        seconds, so the lock ends when the oldest of its last
        :data:`_AUTH_FAIL_MAX` failures leaves the window; the returned
        value is the time until then, so callers can tell a locked-out
        client exactly when to retry.
        """
        now = time.monotonic()
        fails = self._prune_auth_failures(_auth_bucket(ip), now)
        if len(fails) < _AUTH_FAIL_MAX:
            return 0.0
        return max(0.0, _AUTH_FAIL_WINDOW - (now - fails[-_AUTH_FAIL_MAX]))

    def _prune_auth_failures(self, bucket: str, now: float) -> list[float]:
        """Drop *bucket*'s failures older than the window; return the rest.

        A bucket (:func:`_auth_bucket`) with no recent failure loses its
        entry altogether, so the dict stays bounded to buckets that
        failed recently.
        """
        fails = [
            t for t in self._auth_failures.get(bucket, ())
            if now - t <= _AUTH_FAIL_WINDOW
        ]
        if fails:
            self._auth_failures[bucket] = fails
        else:
            self._auth_failures.pop(bucket, None)
        return fails

    def _record_auth_failure(self, ip: str) -> None:
        """Record a failed authentication attempt from *ip*, in its bucket.

        Also sweeps fully-expired entries for EVERY tracked bucket:
        :meth:`_auth_lock_remaining` only prunes the entry of the bucket
        that reconnects, so on a public tunnel an attacker rotating
        source addresses would otherwise leave one stale entry per
        distinct bucket forever.  The sweep bounds the dict to buckets
        that failed within the last :data:`_AUTH_FAIL_WINDOW` seconds.
        """
        now = time.monotonic()
        for bucket in list(self._auth_failures):
            self._prune_auth_failures(bucket, now)
        self._auth_failures.setdefault(_auth_bucket(ip), []).append(now)

    @property
    def local_token(self) -> str:
        """The per-start secret a loopback client presents to be local.

        Published to same-machine clients through the endpoint file
        (:mod:`kiss.agents.sorcar.local_endpoint`), whose 0600 mode restricts
        it to the owning user: only that user's processes can act as
        local clients.
        """
        return self._local_token

    @property
    def local_only(self) -> bool:
        """Whether only token-authenticated local clients are admitted.

        True for the private daemon :meth:`start_private_async` serves:
        it replaces an owner-only channel, so a remote-password login
        (an empty password admits anyone who can reach the port) must
        not open it to other users of the machine.
        """
        return self._local_only

    async def _run_cmd(self, cmd: dict[str, Any]) -> None:
        """Run a backend command in the thread-pool executor.

        Every command this daemon runs is its owner's:
        ``ServerApi.dispatch`` lets no other through.

        Args:
            cmd: The command.
        """
        await asyncio.to_thread(self._agent_server._handle_command, cmd)

    async def _handle_connection(self, websocket: ServerConnection) -> None:
        """Serve one WebSocket connection (:meth:`_ws_handler`), then forget it as a machine link.

        A link is registered by its handshake (:meth:`_register_link`),
        before :meth:`_ws_handler` holds anything to clean up after
        itself; whatever ends the connection, it is forgotten here.
        """
        try:
            await self._ws_handler(websocket)
        finally:
            self._machine_links.pop(websocket, None)

    async def _ws_handler(self, websocket: ServerConnection) -> None:
        """Handle a WebSocket client connection.

        Performs the ``auth`` handshake, then relays messages between
        the client and the ``AgentServer`` command dispatcher.  A
        *local* client (a loopback peer that presented the local
        token: ``daemon_client`` runs) joins the printer's local-client
        set — so task-event copies reach it only for the tabs it
        addressed — and its commands run with ``is_local`` set.  A
        remote browser joins the plain client set.  Another daemon's
        request link (``MachineLink``, ``"link": true``) is never
        local: it forwards the Explorer, Source Control and file
        requests of that daemon's browser clients, which want the
        browser replies.

        Every command of another machine's link is stamped with the
        name that machine is registered under here, as of that frame
        (``peerMachine``; the key is removed from every other
        connection's commands, so no client can supply it), and a link
        whose machine is no longer registered is shut out at its next
        frame (:meth:`_drop_unregistered_links` does not wait for one).

        Args:
            websocket: The WebSocket server connection.
        """
        # (``request`` is None only before the opening handshake, done by now.)
        ws_path = websocket.request.path if websocket.request is not None else ""
        if sdlc is not None and ws_path.split("?", 1)[0] == sdlc.GUEST_WS_PATH:
            # The page of an outside tester of the SDLC app: the token of
            # its link admits it to its one ticket, and it never passes
            # the ``auth`` handshake, which would make it the owner's.
            await self._serve_sdlc_guest(websocket)
            return
        auth = await self._server_api.authenticate(websocket)
        if auth is None:
            return
        # The standalone app's popup window (kiss-app on macOS) marks
        # its connection; the daemon quits a browser whose popup closed.
        # The app is the owner's: no guest's connection is its window.
        ws_query = urlsplit(ws_path).query
        app_window = not auth.token and standalone_app.app_window_query(ws_query)
        # The popup names its window's bounds, to be found by among the
        # windows of the browser that runs the app as it connects: the
        # browser this connection's events are of, whenever they come.
        app_bounds = standalone_app.app_window_bounds(ws_query)
        app_browser = standalone_app.app_browser_pid() if app_window else None
        if simpleapp is not None and urlsplit(ws_path).path == simpleapp.WS_PATH:
            if app_window:
                await self._hold_app_window(websocket, app_bounds, app_browser)
            else:
                await self._serve_simpleapp(websocket, auth)
            return
        if sdlc is not None and urlsplit(ws_path).path == sdlc.WS_PATH:
            await self._serve_sdlc(websocket, auth)
            return
        is_local = auth.kind == "local" and not auth.link
        # Whose chat tabs the connection is told and makes: a guest's when
        # a session token admitted it, else the owner's (``""``).  Fixed
        # here for as long as the connection lives.  A session that ended
        # since the handshake names no user any more: its connection, shut
        # out at its first frame, is nobody's rather than the owner's.
        guest_user = self._session_user(auth.token) if auth.token else ""
        tab_user = guest_user or auth.token

        self._printer.add_client(
            websocket, local=is_local, link=auth.link, parts=auth.parts, bundle=auth.bundle,
            user=tab_user, near=auth.kind == "loopback", views=auth.views,
            stream=bool(auth.user_browser) and not auth.token, slices=auth.slices,
        )
        # ``link``: a daemon-link peer, told only the replies to its own
        # requests and the global events of its user; one a machine's key
        # admitted, the replies alone (see ``WebPrinter.add_client``).
        ws_base = (
            getattr(getattr(self, "_agent_server", None), "work_dir", "")
            or getattr(self, "work_dir", "")
            or os.getcwd()
        )
        conn_state: dict[str, Any] = {
            "conn_id": uuid.uuid4().hex, "link": auth.link, "token": auth.token,
            "authKind": auth.kind,
            "baseWorkDir": os.path.realpath(ws_base),
            "tabUser": tab_user,
            # Another daemon's connection: its commands keep the user that
            # daemon stamped them with (``ServerApi.dispatch``).  Every
            # connection a machine's key admitted is one, whatever its
            # finish says it is for: a machine that names no role still
            # forwards the commands of its users, not this machine's
            # owner's.  Never a guest's connection, whatever its
            # ``auth`` frame says.
            "peer": bool(auth.link or auth.user_browser or auth.machine) and not auth.token,
            # The key a registered machine's link was admitted with (as
            # the registry writes it), empty for every other connection.
            "machineKey": machine_channel.encoded(auth.machine) if auth.machine else "",
        }
        conn_id = conn_state["conn_id"]
        # Every command of the connection, from a remote browser or a
        # local client alike, goes to the code API's ``dispatch`` with
        # this one context: the API layer validates it against the
        # catalog and stamps it (``connId``, tab registration); nothing
        # is routed here.
        ctx = sorcar_api.ApiContext(
            endpoint=websocket, conn_state=conn_state, is_local=is_local,
        )
        self._printer.bind_conn(conn_id, websocket)
        # Whoever watches the daemon through the connection may be asked
        # to open the owner's sign-in pages: never a guest's connection,
        # whatever its ``auth`` frame announced.
        if not auth.link and not auth.token:
            self.user_browser.connected(conn_id, auth.kind, auth.user_browser)
        if auth.token:
            self._printer.guest_conns.add(conn_id)
        # A browser's page (no Python client, no other daemon): its user
        # is online while it stays.
        page = not (is_local or auth.link or auth.user_browser)
        if app_window:
            standalone_app.app_window_event("open", app_bounds, app_browser)
        # A password session ends with its password, whether it sends
        # another frame or not.
        password_watch: asyncio.Task[None] | None = None
        if auth.kind == "remote":
            conn_state["password"] = auth.password
            # The browser of a session holds no password, and is sent none.
            if self._admitted_by_session(conn_state):
                self._printer.session_conns.add(conn_id)
            self._password_sessions[websocket] = conn_state
            password_watch = asyncio.create_task(self._watch_password_session(websocket))
        try:
            # The hooks of a subclass, under the ``try``: one that raises
            # (a worker thread that cannot start) ends the connection
            # with everything registered above taken down again.  The
            # guest's first: its teardown needs what it kept, the
            # page's takes a page that never opened.
            if guest_user:
                self._guest_connected(conn_id, guest_user, auth.token)
            if page:
                self._page_opened(conn_id, auth.token)
            async for message in websocket:
                try:
                    cmd = json.loads(message)
                except json.JSONDecodeError:
                    continue
                if not isinstance(cmd, dict):
                    continue
                peer_machine = self._machine_keys().get(auth.machine) if auth.machine else None
                if auth.machine and peer_machine is None:
                    logger.warning(
                        "Frame %r from %s, a machine that is no longer registered; closing",
                        cmd.get("type", ""), websocket.remote_address,
                    )
                    await self._shut_out(websocket, _UNREGISTERED_MACHINE)
                    break
                if peer_machine is None:
                    cmd.pop("peerMachine", None)
                else:
                    cmd["peerMachine"] = peer_machine
                if not self._frame_password_accepted(cmd, auth.kind, conn_state):
                    # Every frame of a password-authenticated client
                    # must carry the password in force NOW (it is
                    # re-read from config.json each time; the one
                    # exception is the client that asked for the
                    # rotation, until it speaks the new password).
                    logger.warning(
                        "Frame %r from %s carries a wrong password; closing",
                        cmd.get("type", ""), websocket.remote_address,
                    )
                    await self._shut_out(websocket)
                    break
                # Whose command this is, as of now: the owner may sign
                # in to the tunnel server while the connection is open.
                conn_state["user"] = self._user_of(auth.token)
                try:
                    await self._server_api.dispatch(cmd, ctx)
                except websockets.exceptions.ConnectionClosed:
                    raise
                except Exception:
                    logger.warning(
                        "Error handling client command %r; "
                        "connection kept",
                        cmd.get("type", ""), exc_info=True,
                    )
                # What the command said to its client: the ``pong`` of a
                # ``ping`` sent next goes after it (``ServerApi.ping``).
                conn_state["said"] = self._printer.queued_sends(websocket)
        except websockets.exceptions.ConnectionClosed:
            pass
        except Exception:
            logger.debug("WS handler error", exc_info=True)
        finally:
            if password_watch is not None:
                password_watch.cancel()
            self._password_sessions.pop(websocket, None)
            self._dictation.forget(websocket)
            self._printer.guest_conns.discard(conn_id)
            self._printer.session_conns.discard(conn_id)
            try:
                # Whether the browser said that its page is going away
                # (closed, loaded anew, gone to another address): it
                # closed the connection first, with that code.  Every
                # other end leaves the page there, connecting again
                # (_app_window_ended).
                left = (
                    websocket.close_code == standalone_app.APP_WINDOW_GONE_CLOSE_CODE
                    and websocket.protocol.close_rcvd_then_sent is True
                )
                # Each service is told on its own: one that fails (a
                # thread that cannot start) costs neither the others
                # their notice nor the connection its release below.
                for gone_for, facts in (
                    (self._agent_server.drop_connection_state, ()),
                    (self._agent_server.browser_tabs.viewer_gone, ()),
                    (self._agent_server.terminals.viewer_gone, ()),
                    (self._server_api.remote_views.viewer_gone, ()),
                    (self.user_browser.disconnected, ()),
                    (self._viewer_gone, (left,)),
                ):
                    try:
                        gone_for(conn_id, *facts)
                    except Exception:
                        logger.warning(
                            "Connection teardown step %s failed",
                            gone_for.__qualname__, exc_info=True,
                        )
                # After them: what raises here leaves the services told
                # all the same (the tabs the connection named are closed).
                if guest_user:
                    self._guest_disconnected(conn_id)
            finally:
                self._printer.unbind_conn(conn_id)
                self._printer.remove_client(websocket)
                if app_window:
                    self._app_window_ended(websocket, app_browser)
                if page:
                    self._page_closed(conn_id)

    @staticmethod
    def _app_window_ended(websocket: ServerConnection, browser: int | None) -> None:
        """Count the end of *websocket*, a connection of the standalone app's popup window.

        *browser* is the browser the popup ran in, as its ``open`` named it.

        The browser closes with "going away" when the page is gone
        (window closed, reload, a move to another page); any other code
        (our keepalive timed out, the connection broke) leaves the page
        there, connecting again.  So does a close this daemon started
        (its listeners closing), which the page answers with our code.
        A window closed while this daemon was sending to it ends as a
        broken connection too: the browser resets the connection, and
        its "going away" is lost.
        """
        gone = (
            websocket.close_code == standalone_app.APP_WINDOW_GONE_CLOSE_CODE
            and websocket.protocol.close_rcvd_then_sent
        )
        standalone_app.app_window_event("closing" if gone else "dropped", browser=browser)

    async def _hold_app_window(
        self,
        websocket: ServerConnection,
        bounds: tuple[int, int, int, int] | None,
        browser: int | None,
    ) -> None:
        """Count the popup window for as long as its Baby TV page holds *websocket*.

        The popup that moved from the web app to the Baby TV page
        (``/simpleapp/ws?appWindow=1``) has no other connection that
        lasts: its API calls are sockets of their own.  Without this
        one the daemon would take the popup for closed and quit its
        browser once the window is minimized.  The page is sent
        nothing, and what it sends is dropped.

        Args:
            websocket: The page's connection, past its handshake.
            bounds: The window's bounds as the page named them, or None.
            browser: The pid of the browser that runs the app now, or None.
        """
        standalone_app.app_window_event("open", bounds, browser)
        try:
            async for _ in websocket:
                pass
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            self._app_window_ended(websocket, browser)

    def _stored_remote_password(self) -> str:
        """Return the ``remote_password`` of ``config.json`` as of now.

        Costs one ``stat`` per call: the file is parsed again only when
        its stamp ``(st_ino, st_mtime_ns, st_size)`` differs from the
        one the cached value was read under.  The inode is part of the
        stamp because file times are jiffy-grained on Linux (two
        same-length writes a few milliseconds apart share
        ``st_mtime_ns`` more often than not), and ``save_config``
        publishes every write by ``os.replace`` of a temporary file
        created while the previous file still holds its inode, so the
        inode differs on every write.  A missing or unreadable file
        reads as an empty password (remote access off), as
        ``load_config`` reports it.

        Called from the event loop and from executor threads
        (:meth:`_lan_urls`) without a lock: the cache is a single
        tuple of the stamp and the password read under it, replaced
        in one assignment, so a refresh that finishes after a newer
        one can only publish an OLDER coherent pair, which the next
        call's ``stat`` sees as stale and reads again.  Publishing the
        two separately let an old password end up under the current
        stamp, where no later ``stat`` could tell it from a fresh read.
        """
        stamp = file_stamp(user_config.CONFIG_PATH)
        cached_stamp, password = self._remote_password_cache
        if stamp != cached_stamp:
            password = str(load_config().get("remote_password", "") or "")
            self._remote_password_cache = (stamp, password)
        return password

    async def _serve_simpleapp(self, websocket: ServerConnection, auth: sorcar_api.Auth) -> None:
        """Answer the one API call a Baby TV page opened its socket for (``/simpleapp/ws``).

        The page (``singularity.simpleapp.hosted``) passed the web app's
        ``auth`` handshake and now sends ``{"method", "params"}``, with
        the password again when it was admitted by one, as every frame
        of the web app carries it.  It is answered with ``{"result"}``
        or ``{"error"}`` and the socket ends with this handler.  Such a
        socket never joins the printer's clients: it is sent no events.
        A password that stopped being in force while the call ran
        (changed, or cleared) is answered like a wrong one instead: the
        answer is no longer that page's to read, as on ``/ws``
        (:meth:`_password_session_stale`).

        The app makes its calls to the daemon with the local token, as
        the owner of the machine: it lists, starts and stops the owner's
        tasks.  A guest (admitted by a session token) is therefore
        answered ``{"error": users.OWNER_ONLY, "code": "owner_only"}``
        and no call is made, except for a channel's call
        (``simpleapp.for_anyone``), which shows nothing of the owner's.
        That one is made in the guest's name: the channels remember the
        screens that came on each user's TV apart, the owner's under no
        name in the machine home, a guest's in the guest's own store
        while it is open, and look for videos about the subjects of the
        owner's tasks for the owner's TV alone.  A token whose session
        names no user any more makes no call rather than one in the
        owner's name.

        The answer says whose call it was (``viewer``: a guest's
        name, ``""`` for the owner; the refusal of a token without a
        user names nobody).  The page goes by the sign-in its
        browser keeps, which another account's may replace while the
        TV is on: a page that holds something of one account sends
        that account's name with its calls, is answered none of them
        for another (``simpleapp.answer``), and loads itself anew when
        an answer names another.

        Args:
            websocket: The page's connection.
            auth: What its handshake admitted it as.
        """
        try:
            frame = json.loads(await websocket.recv())
        except (ValueError, websockets.exceptions.ConnectionClosed):
            return
        if not isinstance(frame, dict):
            return
        conn_state: dict[str, Any] = {"password": auth.password, "token": auth.token}
        if not self._frame_password_accepted(frame, auth.kind, conn_state):
            await self._shut_out(websocket)
            return
        guest = self._session_user(auth.token) if auth.token else ""
        if auth.token and not (guest and simpleapp.for_anyone(frame)):
            reply = {"error": users.OWNER_ONLY, "code": "owner_only"}
        else:
            reply = await asyncio.get_running_loop().run_in_executor(
                _SIMPLEAPP_EXECUTOR, simpleapp.answer, self._local_endpoint_file, frame, guest,
            )
        if guest or not auth.token:
            reply["viewer"] = guest
        if auth.kind == "remote" and self._session_ended(conn_state):
            await self._shut_out(websocket)
            return
        await self._printer._timed_send(websocket, json.dumps(reply))

    async def _serve_sdlc(self, websocket: ServerConnection, auth: sorcar_api.Auth) -> None:
        """Serve a team page of the SDLC app for as long as its socket stays open (``/sdlc/ws``).

        The page (``singularity.sdlc.hosted``) passed the web app's
        ``auth`` handshake.  Its calls are made as the guest whose
        session token admitted it, else as the owner of the machine
        (in the app ``owner@`` and the host name up to its first dot,
        which is no account's address, while the machine is signed in
        nowhere).  Another daemon's link is nobody's page: it is closed.

        Args:
            websocket: The page's connection, past its handshake.
            auth: What its handshake admitted it as.
        """
        if auth.link or auth.machine or auth.user_browser:
            return
        user = self._session_user(auth.token) if auth.token else users.owner_now()
        if auth.token and not user:
            await self._shut_out(websocket)
            return
        opener = functools.partial(sdlc.open_socket, user, not auth.token)
        await self._serve_sdlc_socket(websocket, opener, auth)

    async def _serve_sdlc_guest(self, websocket: ServerConnection) -> None:
        """Serve the page of an outside tester of the SDLC app (``/sdlc/guest-ws``).

        The first frame is ``{"token": "<of the tester's link>"}``.  A
        link that works is answered ``{"ok": true}`` and the socket then
        serves the calls the app allows a tester about the link's one
        ticket; any other first frame, or none within
        :data:`_SDLC_GUEST_TOKEN_WAIT` seconds, closes the socket.

        Args:
            websocket: The page's connection, which passed no handshake.
        """
        try:
            first = json.loads(await asyncio.wait_for(websocket.recv(), _SDLC_GUEST_TOKEN_WAIT))
        except (ValueError, TimeoutError, websockets.exceptions.ConnectionClosed):
            return
        opener = functools.partial(sdlc.open_guest_socket, first)
        await self._serve_sdlc_socket(websocket, opener, None, '{"ok": true}')

    async def _serve_sdlc_socket(
        self,
        websocket: ServerConnection,
        opener: Callable[[Callable[[str], None], Callable[[], None]], int | None],
        auth: sorcar_api.Auth | None,
        greeting: str = "",
    ) -> None:
        """Answer the frames of an SDLC page until its socket closes.

        A frame is ``{"id", "method", "params"}``, with the password
        again when a password admitted the page, as every frame of the
        web app carries it.  Each runs on a worker
        (``singularity.sdlc.hosted.call``), several at a time, and its
        answer and the events the app sends unasked reach the page in
        the order they were queued (:meth:`_write_sdlc_frames`).  Such a
        socket never joins the printer's clients.  A frame with a wrong
        password, a password that stopped being in force and a guest's
        session that ended shut the page out, as on ``/ws``.

        Args:
            websocket: The page's connection, admitted.
            opener: Registers the socket with the app, given what sends
                a text frame to the page and what ends the socket, both
                callable from any thread; answers the number of the
                app's connection, or None when the app does not admit
                the socket, which is then closed.
            auth: What the web app's handshake admitted the page as;
                None for a tester's page, admitted by its link.
            greeting: The frame the page is sent first, if any.
        """
        loop = asyncio.get_running_loop()
        outbox: asyncio.Queue[str | None] = asyncio.Queue()
        send = functools.partial(_queue_sdlc_frame, loop, outbox)
        number = await loop.run_in_executor(
            _SDLC_EXECUTOR, opener, send, functools.partial(send, None),
        )
        if number is None:
            return
        if greeting:
            outbox.put_nowait(greeting)
        conn_state: dict[str, Any] = {}
        password_watch: asyncio.Task[None] | None = None
        if auth is not None:
            conn_state.update(password=auth.password, token=auth.token)
        if auth is not None and auth.kind == "remote":
            self._password_sessions[websocket] = conn_state
            password_watch = asyncio.create_task(self._watch_password_session(websocket))
        writer = asyncio.create_task(self._write_sdlc_frames(websocket, outbox))
        try:
            async for message in websocket:
                try:
                    frame = json.loads(message)
                except ValueError:
                    continue
                if not isinstance(frame, dict):
                    continue
                if auth is not None and not (
                    self._frame_password_accepted(frame, auth.kind, conn_state)
                    and (not auth.token or self._session_user(auth.token))
                ):
                    await self._shut_out(websocket)
                    break
                loop.run_in_executor(_SDLC_EXECUTOR, sdlc.call, number, frame)
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            writer.cancel()
            if password_watch is not None:
                password_watch.cancel()
            self._password_sessions.pop(websocket, None)
            sdlc.close_socket(number)

    async def _write_sdlc_frames(
        self, websocket: ServerConnection, outbox: asyncio.Queue[str | None],
    ) -> None:
        """Send an SDLC page the frames queued for it, in their order; ``None`` ends its socket.

        A password session whose password is no longer in force is sent
        nothing more (:meth:`_password_session_stale`): its watch shuts
        it out.  A page that stopped reading is dropped by the bounded
        send every frame goes through, which ends its handler.

        Args:
            websocket: The page's connection.
            outbox: The frames, as the app's workers queue them.
        """
        while True:
            frame = await outbox.get()
            if frame is None:
                await websocket.close()
                return
            if self._password_session_stale(websocket):
                continue
            if not await self._printer._timed_send(websocket, frame):
                return

    def _frame_password_accepted(
        self, cmd: dict[str, Any], kind: sorcar_api.AuthKind, conn_state: dict[str, Any],
    ) -> bool:
        """Strip the ``password`` of a frame and, for a ``"remote"`` client, check it.

        The ``password`` key is removed from *cmd* whatever *kind* is,
        so no handler ever sees it.  Only a password-authenticated
        (``"remote"``) client is policed: the stored password is
        checked against ``config.json`` for every frame
        (:meth:`_stored_remote_password`, a ``stat`` unless the file
        changed), so the one in force is always the one ``install.sh``
        set last.  Local-token clients, machine links and loopback
        browsers (``"local"`` and ``"loopback"``) are always accepted.

        A client that changes the password itself (Settings > Remote
        password, a ``saveConfig`` frame carrying a different
        ``remote_password``) learns the new one from the
        ``remotePasswordChanged`` event, but frames it sent before that
        event reached it (a command in flight, the ping that follows a
        reconnect's queued batch) still carry the one it was admitted
        with.  Those are honoured: ``conn_state["rotated_from"]`` keeps
        that password from the saving frame until the connection's
        first frame with the password in force, which ends the
        allowance.  It is per connection (gone with the socket) and
        never widens who is admitted: that connection was already in.
        Every other password-authenticated client is shut out, at its
        next frame or by its watch.  The allowance belongs to that one
        rotation: ``conn_state["rotated_to"]`` keeps the password the
        frame asked for, and once the stored password is another one
        (a later change by another client or ``install.sh``) the old
        password is as stale on this connection as on any other
        (audit 2026-11-01: it used to stay admitted, and a ``getConfig``
        so admitted disclosed the replacement password).

        An EMPTY stored password means remote access is off: every
        frame of every password-authenticated client is refused, the
        one that cleared the password included (its ``saveConfig``
        was the last frame it got served, and the shut-out is its
        answer), before the equality and in-flight checks, which
        would otherwise admit a bare frame.

        ``conn_state["password"]`` keeps the stored password the
        connection last presented, for a session that sends nothing
        (:meth:`_password_session_stale`).
        """
        client_pw = cmd.pop("password", "")
        if kind != "remote":
            return True
        if not isinstance(client_pw, str):
            client_pw = ""
        stored = self._stored_remote_password()
        if not self._password_in_force(client_pw, stored, conn_state):
            return False
        if password_accepted(client_pw, stored):
            conn_state.pop("rotated_from", None)
            conn_state["password"] = stored
            if cmd.get("type") == "saveConfig":
                cfg = cmd.get("config")
                new_pw = cfg.get("remote_password") if isinstance(cfg, dict) else None
                if isinstance(new_pw, str) and new_pw != stored:
                    conn_state["rotated_from"] = stored
                    conn_state["rotated_to"] = new_pw
        return True

    @staticmethod
    def _password_in_force(password: str, stored: str, conn_state: dict[str, Any]) -> bool:
        """Whether *password* is good for a ``"remote"`` connection while *stored* is stored.

        It is when it is the stored one, or the one the connection
        itself replaced with the stored one (``rotated_from`` and
        ``rotated_to`` of *conn_state*, see
        :meth:`_frame_password_accepted`).  None is while no password
        is stored.
        """
        if not stored:
            return False
        if password_accepted(password, stored):
            return True
        rotated_from = conn_state.get("rotated_from", "")
        return (
            bool(rotated_from)
            and password_accepted(conn_state.get("rotated_to", ""), stored)
            and password_accepted(password, rotated_from)
        )

    def _password_session_stale(self, endpoint: Any) -> bool:
        """Whether *endpoint* is a password session whose password is no longer in force.

        The per-frame check refuses such a session at the next frame
        it sends; one that sends nothing after the password was
        changed or cleared would go on receiving every event.  So the
        printer asks before it writes each frame
        (``WebPrinter.revoked``): the session gets nothing more from
        the moment ``config.json`` holds another password, whoever
        wrote it (a ``saveConfig``, ``install.sh``), and its watch
        closes it (:meth:`_watch_password_session`).  The password
        looked at is the stored one the session last presented
        (``conn_state["password"]``); the connection that asked for
        the rotation keeps its allowance.  Local-token, certificate
        and loopback clients are no password sessions.  Costs them a
        dictionary miss, a password session one ``stat``.
        """
        conn_state = self._password_sessions.get(endpoint)
        return conn_state is not None and self._session_ended(conn_state)

    def _session_ended(self, conn_state: dict[str, Any]) -> bool:
        """Whether the credential a ``"remote"`` connection was admitted with is no longer good.

        Its password (:meth:`_password_in_force`).
        """
        stored = self._stored_remote_password()
        return not self._password_in_force(conn_state["password"], stored, conn_state)

    async def _watch_password_session(self, websocket: ServerConnection) -> None:
        """Shut a password session out soon after its password stopped being in force.

        It is already sent nothing (:meth:`_password_session_stale`);
        this tells its page so, which would otherwise look connected
        until the user typed something.  Runs as a task of the
        connection's handler, looking every
        :data:`REMOTE_PASSWORD_POLL` seconds.
        """
        while not self._password_session_stale(websocket):
            await asyncio.sleep(REMOTE_PASSWORD_POLL)
        logger.warning(
            "The password of %s is no longer in force; closing", websocket.remote_address,
        )
        await self._shut_out(websocket)

    async def _shut_out(self, websocket: ServerConnection, text: str = "Wrong password.") -> None:
        """Tell the client of *websocket* that it is no longer admitted, then close the socket.

        It leaves the printer first, with what was queued for it: the
        error is the one frame it is still sent, by the bounded send
        every frame goes through, so a peer that stopped reading
        cannot hold the caller.  At the error the page forgets the
        password it holds; the close makes it reconnect and ask for
        the one in force.

        Args:
            websocket: The connection to end.
            text: The ``text`` of the ``auth_failed`` error: why.
        """
        self._printer.remove_client(websocket)
        await self._printer._timed_send(websocket, json.dumps(
            {"type": "error", "code": "auth_failed", "text": text},
        ))
        await websocket.close()

    async def _drop_unregistered_links(self) -> None:
        """Shut out every open link whose machine is no longer registered here.

        After the registry changed (:meth:`_machines_registry_watch`):
        a machine that was removed, here or by its own request
        (``machineForget``), keeps no connection, a stream that sends
        nothing included.  The changed registry is read on a worker
        thread: on Windows that read waits for its writer.  The links
        are taken before that read: one admitted while it runs was
        admitted by a look at the registry of its own
        (:meth:`_register_link`), which this read may be older than.
        """
        links = list(self._machine_links.items())
        registered = await asyncio.to_thread(self._machine_keys)
        for websocket, key in links:
            if key not in registered:
                await self._shut_out(websocket, _UNREGISTERED_MACHINE)

    def _bootstrap_events(self, owner: bool) -> list[dict[str, Any]]:
        """The events a ``ready`` answers with after its ``tricksData``:
        ``tipsData`` and, for the owner of the machine, the
        ``notification`` of each thing about it the owner must know
        (:meth:`_owner_notices`).

        Reads the bundled tips, the opt-out marker and the files behind
        the notices, so callers run it off the event loop.

        Args:
            owner: Whether the ``ready`` is the owner's, not a guest's.
        """
        events: list[dict[str, Any]] = [{"type": "tipsData", **tips_data(_read_version())}]
        if owner:
            events.extend(self._owner_notices())
        return events

    def _owner_notices(self) -> list[dict[str, Any]]:
        """Return the ``notification`` events of what the owner must know about the machine.

        After an install that retired the VS Code extension or that ran
        into problems, its notice.

        None of them goes to a guest: they tell of the machine, and
        only the owner can act on them.  Reads the ``.vscode-retired``
        flag and the ``.install-problems`` file.
        """
        notices = [vscode_retired_notice(self._loopback_url), install_problems_notice()]
        return [notice for notice in notices if notice is not None]

    async def _send_signin(self, conn_id: str) -> None:
        """Send *conn_id* the ``signin`` event when the brand's hook says the user must sign in.

        The tail of a ``ready``, run as a background task once the page
        has its tabs back (:meth:`_handle_ready`): the hook is a process
        of up to :data:`kiss.server.signin.STATUS_TIMEOUT` seconds, which
        must neither hold up the tab restore and the transcript replay
        nor the page's next command, and the window must come after the
        ``focusInput`` that would otherwise take its focus.  The event is
        queued from the thread, under the status lock (see
        :func:`kiss.server.signin.send_signin`): a sign-in that succeeds
        while the answer is on its way to this loop could otherwise have
        its ``signinDone`` overtaken by a ``signin`` that reopens the window.
        """
        await asyncio.to_thread(
            send_signin, partial(broadcast_to_conn, self._printer, conn_id=conn_id),
        )

    def _ask_before_reset(self, conn_id: str) -> bool:
        """Have the page of *conn_id* ask before a restart that would end a task; say whether so.

        For a "Reset Server" that its page sent without asking, since
        none of its tabs runs a task (``serverReset`` with ``confirmed:
        false``).  A task of another window, or one admitted since the
        page looked, runs here all the same, and the restart would end
        it with nobody asked: the page is sent ``server_reset_confirm``
        and asks then.  With no task in flight none is admitted from
        that verdict on (:meth:`_active_tabs_holding_runs`), so the
        restart that follows ends none either.

        Args:
            conn_id: Requesting connection id.
        """
        if not self._active_tabs_holding_runs(_MAX_RESTART_HOLD_S):
            return False
        broadcast_to_conn(self._printer, {"type": "server_reset_confirm"}, conn_id)
        return True

    async def _handle_server_reset(self, conn_id: str = "") -> None:
        """Restart the ``kiss-web`` daemon at the user's request.

        Server-side handler for the settings-panel "Server reset"
        button.  Broadcasts an acknowledgement ``notification`` to the
        requesting window (stamped with its ``connId`` so siblings do
        not pop a banner), then schedules a ``SIGTERM`` to this very
        process after a short delay so the notification flushes to the client
        before its socket drops.  The ``SIGTERM`` is caught by
        :meth:`_handle_shutdown_signal`, which runs the
        :meth:`_shutdown_on_sigterm` graceful-shutdown path (stopping
        in-flight agent tasks, then unwinding the ``asyncio.run`` loop
        in :meth:`start` so its cleanup runs).  The process
        then exits and the supervising macOS LaunchAgent (``KeepAlive``)
        / Linux systemd unit (``Restart=always``) respawns a fresh
        ``kiss-web`` that re-adopts the same port and ``cloudflared``
        tunnel — so the public URL is preserved across the reset.

        No new task is admitted from here to the restart (the hold of
        :meth:`_active_tabs_holding_runs`, for as long as one lasts): a
        task started during the delay was ended by the ``SIGTERM``.

        Args:
            conn_id: Requesting connection id (``""`` to broadcast).
        """
        loop = self._loop
        assert loop is not None
        # A server that stops restarts nothing: the timer was called off
        # as it began to (:meth:`_enter_shutdown`), and one armed now
        # would signal the process of an embedder after the stop.
        if self._shutdown_initiated or self._server_reset_handle is not None:
            return
        with agent_state.STATE_LOCK:  # the lock ``_cmd_run`` admits a task under
            self._agent_server._restart_hold_until = time.monotonic() + _MAX_RESTART_HOLD_S
        broadcast_to_conn(self._printer, {
            "type": "notification",
            "id": "server-reset-restarting",
            "severity": "info",
            "message": f"Restarting the {PRODUCT_NAME} web server…",
        }, conn_id)
        self._write_server_reset_flag(conn_id)
        self._server_reset_handle = loop.call_later(
            _SERVER_RESET_DELAY, self._trigger_server_reset,
        )

    def _server_reset_flag_path(self) -> Path:
        """Path of the pending-reset flag file.

        Lives next to ``remote-url.json`` so tests that supply a
        custom ``url_file=`` automatically get an isolated flag
        location and never touch the user's real ``~/.kiss``.
        """
        return self._url_file.parent / _SERVER_RESET_FLAG_NAME

    def _write_server_reset_flag(self, conn_id: str) -> None:
        """Persist a pending-reset marker before the daemon SIGTERMs.

        Args:
            conn_id: Requesting connection id (kept for diagnostics
                only — the connection itself cannot survive the
                SIGTERM, so the post-restart notification is
                broadcast to all reconnecting clients).
        """
        flag_path = self._server_reset_flag_path()
        try:
            # Shared atomic writer (unique temp + replace): a
            # hand-rolled fixed ``.tmp`` sibling let a concurrent
            # writer truncate the temp inode the first writer had
            # already renamed onto the flag, exposing an empty flag.
            atomic_write_text(
                flag_path,
                json.dumps(
                    {"requested_at": time.time(), "conn_id": conn_id},
                ),
                create_mode=0o666,
            )
        except OSError:
            logger.debug(
                "Could not write server-reset pending flag at %s",
                flag_path, exc_info=True,
            )

    def _maybe_schedule_server_reset_complete(self) -> None:
        """Schedule the post-restart broadcast iff a pending flag exists.

        Called once from :meth:`_setup_server` after the WSS
        listeners are bound and the watchdog tasks are armed.  The
        flag file written by :meth:`_write_server_reset_flag` in the
        previous daemon instance is CLAIMED first — atomically renamed
        to a pid-unique sibling, so the toast fires at most once per
        user-initiated reset even if the daemon restarts again before
        the timer runs — then its content is checked to be the JSON
        object the writer produces, and only then is the delayed
        "Server restart complete" broadcast queued.  A marker that
        cannot be claimed (unlinkable, or a directory sitting at the
        path) or that holds anything else is never announced: doing
        so used to re-announce a "completed restart" on every start.
        """
        flag_path = self._server_reset_flag_path()
        if not flag_path.is_file():
            return
        claimed = flag_path.with_name(
            f"{flag_path.name}.claimed-{os.getpid()}-{uuid.uuid4().hex[:8]}",
        )
        try:
            os.replace(flag_path, claimed)
        except OSError:
            logger.debug(
                "Could not claim server-reset pending flag at %s",
                flag_path, exc_info=True,
            )
            return
        try:
            marker = json.loads(claimed.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            marker = None
        finally:
            claimed.unlink(missing_ok=True)
        if not isinstance(marker, dict):
            logger.debug(
                "Ignoring malformed server-reset pending flag at %s",
                flag_path,
            )
            return
        loop = self._loop
        assert loop is not None
        loop.call_later(
            _SERVER_RESET_COMPLETE_DELAY,
            self._broadcast_server_reset_complete,
        )

    def _broadcast_server_reset_complete(self) -> None:
        """Broadcast the "Server restart complete" notification.

        Pair to the "Restarting the KISS Sorcar web server…" toast
        sent by :meth:`_handle_server_reset` in the *previous*
        daemon instance.  Scheduled from :meth:`_setup_server` when
        a pending-reset flag file is found, and delivered to every
        currently-connected client — the requesting connection
        died with the previous daemon so ``connId`` cannot be
        preserved across the restart, but every page that was
        disconnected by the SIGTERM benefits from the same
        confirmation.  The stable ``id`` lets the existing page's
        dedup (``data-notification-id`` in ``showNotification``)
        replace any stale "restarting" toast in-place instead of
        stacking a duplicate.
        """
        self._printer.broadcast(
            {
                "type": "notification",
                "id": "server-reset-complete",
                "severity": "info",
                "message": f"{PRODUCT_NAME} web server restart complete.",
            },
        )

    def _trigger_server_reset(self) -> None:
        """Send ``SIGTERM`` to this process to trigger a clean restart.

        Runs as a delayed event-loop callback on the main thread (see
        :meth:`_handle_server_reset`).  Delivering ``SIGTERM`` to the
        daemon's own pid routes through :meth:`_handle_shutdown_signal`
        exactly like an external ``pkill``/supervisor stop, so the
        established graceful-shutdown path runs and the supervisor
        respawns a fresh daemon.  On Windows ``os.kill(pid, SIGTERM)``
        is ``TerminateProcess`` (no handler runs, the agents die
        abruptly), so the handler is invoked directly there.
        """
        logger.warning(
            "Server reset requested: pid=%d sending SIGTERM to self",
            os.getpid(),
        )
        if sys.platform == "win32":  # pragma: no cover — Windows only
            self._handle_shutdown_signal(signal.SIGTERM)
            return
        os.kill(os.getpid(), signal.SIGTERM)

    async def _handle_run_update(self, conn_id: str = "") -> None:
        """Run ``~/.kiss/kiss_ai/install.sh`` to update KISS Sorcar.

        The web server locates the installer via
        :func:`_find_install_script` and runs it as a detached
        subprocess (output appended to ``$KISS_HOME/update.log``) since a
        remote browser has no terminal.  When the clone's
        ``install.sh`` is missing, the curl bootstrap
        (:func:`_bootstrap_install_url`) runs instead, which recreates
        ``~/.kiss/kiss_ai`` and installs from it.

        The acknowledgement ``notice`` / ``error`` events are stamped
        with the requesting connection's ``connId`` (when non-empty)
        so they reach ONLY the browser tab whose user clicked "Update":
        clicking Update in one tab must not pop a banner in every
        sibling tab.

        The installer's exit is watched by :meth:`_watch_update_exit`
        so a failure — above all ``install.sh`` losing its
        cross-process update lock to another installer and exiting 1
        with ``another KISS update is already running (pid N)`` — is
        reported to the same window instead of leaving it believing
        an update is under way.

        The spawn itself owns the guards it runs under: cancelling
        this handler (``stop_async``) cannot stop a spawn already
        queued or running in the executor, so :meth:`_update_spawned`,
        a done-callback of the spawn's future, releases the guards of
        a failed spawn and starts the exit watcher of a successful one
        whether or not this coroutine is still around to see it.
        A server that began to stop before the spawn was submitted
        submits none: the installer would restart a daemon that is
        stopping, with nothing left to watch it.

        Args:
            conn_id: Requesting connection id (``""`` to broadcast).
        """
        loop = self._loop
        assert loop is not None
        if self._update_in_progress():
            # Single-flight guard (F4-13): two windows clicking
            # "Update" concurrently must not launch two installers
            # that fetch/reset/overwrite the same tree in parallel.
            broadcast_to_conn(self._printer, {
                "type": "notice",
                "command": "runUpdate",
                "text": (
                    f"A {PRODUCT_NAME} update is already running… "
                    f"(output: {self._update_log_path})"
                ),
            }, conn_id)
            return
        self._update_starting = True
        # From here on the daemon is about to be restarted by the
        # installer: refuse NEW task submits (running ones are the
        # user's explicit choice).  The idle poller has already raised
        # the barrier under the registry lock together with its "no
        # active tasks" verdict; a direct click raises it here.  Every
        # path on which no installer ends up running lowers it again.
        self._set_update_barrier(True)
        # A direct "Update" supersedes an armed "Update when idle": the
        # idle poller must not launch a second installer later.  The
        # poller itself disarms before calling here, so this never
        # cancels the running task.
        spawn = None
        try:
            if self._cancel_update_when_idle():
                await self._broadcast_update_available()
            # When the clone (or its install.sh) is missing —
            # ~/.kiss/kiss_ai was deleted — fall back to the public
            # curl bootstrap,
            # which recreates the clone and hands over to its
            # install.sh, instead of refusing with "install.sh not
            # found".
            script = await loop.run_in_executor(
                None, _find_install_script, self._install_root,
            )
            # No await between the lookup and the callback registration:
            # the server did not begin to stop in between, and once the
            # callback is registered the guards belong to the spawn job
            # and its done-callback.
            if _public_update_only(script):
                broadcast_to_conn(self._printer, {
                    "type": "error",
                    "command": "runUpdate",
                    "done": True,
                    "text": ENTERPRISE_UPDATE_REFUSED,
                }, conn_id)
            elif not self._shutdown_initiated:
                broadcast_to_conn(self._printer, {
                    "type": "notice",
                    "command": "runUpdate",
                    "text": (
                        f"An update of {PRODUCT_NAME} is getting installed… "
                        f"(output: {self._update_log_path})"
                    ),
                }, conn_id)
                spawn = _submit_spawn(
                    loop, partial(self._update_spawned, conn_id, time.time()),
                    self._spawn_update_script, script, conn_id,
                )
        finally:
            if spawn is None:
                # Nothing was spawned (the server stops, or this failed),
                # and a spawn whose submission was refused never runs
                # (:func:`_submit_spawn`): admit runs again and let a
                # later Update click start over.
                self._update_starting = False
                self._set_update_barrier(False)
        if spawn is not None:
            # Shielded: a cancelled handler leaves the spawn running, and
            # its callback (registered first, so it runs first) keeps the
            # guards and starts the watcher.
            await asyncio.shield(spawn)

    def _update_spawned(
        self,
        conn_id: str,
        started: float,
        spawn: asyncio.Future[tuple[subprocess.Popen[bytes], int] | None],
    ) -> None:
        """Hand a spawned installer to its exit watcher, or release the guards.

        Done-callback of the spawn future of :meth:`_handle_run_update`
        (:meth:`_spawn_update_script`) and of
        :meth:`_deferred_restart_loop` (:meth:`_spawn_deferred_restart`),
        run on the event loop whether or not the spawner is still
        awaiting it.  A started installer takes over the single-flight
        guard here, as ``_update_proc`` in the step that clears
        ``_update_starting``, and holds the run-admission barrier until
        :meth:`_watch_update_exit` lowers it; a failed spawn (``None``,
        already reported as an ``error`` event, or a raise the awaiting
        spawner re-raises) owns nothing, so the barrier goes down and a
        later Update click starts over.  A spawn that lands after
        :meth:`stop_async` cancelled the watcher that existed keeps its
        detached installer but starts no watcher on the stopped
        server's loop (as :meth:`_update_models_spawned` does).

        Args:
            conn_id: Requesting connection id (``""`` to broadcast).
            started: When the spawn was submitted (``time.time()``).
            spawn: The executor future of the spawn.
        """
        failed = spawn.cancelled() or spawn.exception() is not None
        spawned = None if failed else spawn.result()
        if spawned is not None:
            self._update_proc = spawned[0]
        self._update_starting = False
        if spawned is None or self._shutdown_initiated:
            self._set_update_barrier(False)
            return
        self._update_watch_task = asyncio.create_task(
            self._watch_update_exit(*spawned, conn_id, started),
        )

    def _set_update_barrier(self, up: bool) -> None:
        """Raise or lower the run-admission barrier of the self-update.

        Writes ``AgentServer._update_installing`` under
        :data:`agent_state.STATE_LOCK` — the lock ``_cmd_run`` holds
        while admitting a run — so a submit observes either the barrier
        or its absence, never a torn state.  Cheap enough to call from
        the event loop (the lock is held only for short critical
        sections).

        Args:
            up: ``True`` to refuse new task submits, ``False`` to
                admit them again.
        """
        with agent_state.STATE_LOCK:
            self._agent_server._update_installing = up

    def _arm_update_barrier_if_idle(self, gen: int = 0) -> bool:
        """Raise the run-admission barrier when no task is in flight.

        The idle verdict (:func:`_snapshot_active_tabs`) and the raise
        happen in ONE :data:`agent_state.STATE_LOCK` critical section
        — the lock ``_cmd_run`` holds while it admits a run — so a
        ``run`` submitted between the caller's "no active tasks"
        observation and the installer spawn is either counted as
        active (and defers the update) or refused by the barrier.
        Nothing is raised once the server began to stop
        (:attr:`_shutdown_initiated`; its sweep of the tasks,
        ``_shutdown_stopping``, set under the same lock, comes after
        waits in which the last task can end by itself): the stop ends
        every task, and the idle daemon it leaves behind must not run
        an installer that would restart it.

        For the idle-update poller (*gen* is its generation) the armed
        generation must still be *gen* (a Cancel, or a Cancel and a
        re-arm, cleared or replaced it) and is CONSUMED here: from here
        on the launch belongs to the poller, and a Cancel arriving later
        finds nothing armed and stands down (conc1018 I2-F1).  For the
        deferred-restart loop (no *gen*) a barrier that is up already
        belongs to an installer about to start (an Update click, the
        idle poller) and is left alone.

        Runs on the event loop, in the step in which the caller enters
        :meth:`_handle_run_update` (or spawns the deferred restart) and
        takes the single-flight guard (``_update_starting``).  An
        installer's exit watcher, a loop callback too, lowers the
        barrier whenever no installer is in progress; were this check
        on a worker thread, a watcher could run between the raise and
        the caller's resume and drop the barrier under it.  Task
        threads hold the lock for milliseconds, which the loop waits
        out as in :meth:`_set_update_barrier`.

        Args:
            gen: The calling poller's generation, or ``0`` for the
                deferred-restart loop.

        Returns:
            ``True`` when the barrier was raised (idle), ``False`` when
            a task is still live and the caller must wait, the daemon
            is shutting down, the idle update was cancelled, or (no
            *gen*) the barrier is up already.
        """
        with agent_state.STATE_LOCK:
            claimed = (
                self._agent_server._update_installing if gen == 0
                else self._update_when_idle_armed != gen
            )
            if (
                claimed or self._shutdown_initiated
                or self._agent_server._shutdown_stopping or _snapshot_active_tabs()
            ):
                return False
            if gen:
                self._update_when_idle_armed = 0
            self._agent_server._update_installing = True
            return True

    def _spawn_update_script(
        self, script: Path | None, conn_id: str = "",
    ) -> tuple[subprocess.Popen[bytes], int] | None:
        """Start the updater detached, logging to the update log.

        With *script* set, runs the clone's committed
        ``scripts/install.sh`` when present — it synchronizes the
        checkout with origin under the update lock before handing over
        to the root ``install.sh``, which itself never touches git —
        and falls back to running *script* directly for clones that
        predate the bootstrap.  With ``None`` (no
        ``~/.kiss/kiss_ai/install.sh`` on this machine), runs the curl
        bootstrap from :func:`_bootstrap_install_url`, which clones the
        repo into ``~/.kiss/kiss_ai`` and hands over to its
        ``install.sh`` — so Update works even where KISS Sorcar was
        never curl-installed.

        Runs in the executor so file I/O and process spawn never block
        the event loop.  ``start_new_session=True`` keeps the updater
        out of the daemon's process group when ``install.sh`` restarts
        this very daemon; under systemd that is not enough (a stop
        signals the whole control group), so the script's own
        ``kiss-service-cgroup-escape`` block moves it into a transient
        scope first.
        ``--non-interactive`` / ``KISS_NONINTERACTIVE=1`` make the
        script answer its ``[Y/n]`` questions with their
        defaults (it would anyway, having no terminal to ask on), and
        ``stdin=DEVNULL`` detaches it from the daemon's stdin.
        ``KISS_DEV_INSTALL=1`` is what both installers read in place of
        ``--dev``: it is set on a development install
        (:func:`kiss.core.config.dev_install`) and removed otherwise, so
        an update keeps the kind of install the machine has and a
        customer's never becomes a development one.
        Failures are emitted as ``error`` events instead of raised,
        stamped with the requesting connection's ``connId`` (when
        non-empty) so only the window that clicked "Update" renders the
        error banner.

        Args:
            script: Absolute path of the ``install.sh`` to execute, or
                ``None`` to run the curl bootstrap instead.
            conn_id: Requesting connection id (``""`` to broadcast).

        Returns:
            The started process and the update log's size at that
            moment (the start of this run's output), or ``None`` when
            the spawn failed.
        """
        # Git for Windows keeps bash.exe off PATH; a bare "bash" there
        # fails with WinError 2 (reported through the OSError path below
        # when no bash is installed at all).
        bash = find_bash() or "bash"
        # Pin KISS_HOME to the home THIS daemon resolved (the brand's
        # default unless the environment overrides it): install.sh
        # runs the post-install hooks of,
        # copies MODEL_INFO.json into and writes the reload marker under
        # $KISS_HOME, and defaults to the stock ``~/.kiss`` otherwise —
        # which a white-label brand's daemon never reads.
        env = child_environ()
        env["KISS_HOME"] = str(machine_home())
        _add_installer_git_env(env, self._update_log_path.parent)
        # The kind of install goes on with the update, in the environment
        # rather than as ``--dev``: the bootstrap of a clone made before
        # the flag existed hands no argument to the root install.sh.
        env.pop("KISS_DEV_INSTALL", None)
        if dev_install():
            env["KISS_DEV_INSTALL"] = "1"
        # The installer serves its cwd from the restarted daemon: keep
        # this daemon's work dir (never the clone's directory, which an
        # update would otherwise turn into the user's work dir).
        cwd = self.work_dir if os.path.isdir(self.work_dir) else str(Path.home())
        if script is not None:
            bootstrap = script.parent / "scripts" / "install.sh"
            # os.path.isfile, not Path.is_file: an unreadable ``scripts``
            # directory must degrade to the root script below, and on
            # Python 3.13 ``Path.is_file`` re-raises the PermissionError
            # (only ENOENT/ENOTDIR/EBADF/ELOOP are swallowed) whereas
            # ``os.path.isfile`` returns False for every OSError.
            if os.path.isfile(bootstrap):
                # scripts/install.sh (the curl bootstrap committed in the
                # clone) synchronizes the checkout with origin under the
                # cross-process update lock and hands over to the root
                # install.sh — which itself never touches git, so running
                # the root script directly would rebuild the stale
                # checkout as-is.  ``KISS_NONINTERACTIVE=1`` is what
                # both installers read in place of ``--non-interactive``.
                argv = [bash, str(bootstrap)]
                env["KISS_NONINTERACTIVE"] = "1"
            else:
                argv = [bash, str(script), "--non-interactive"]
        else:
            # wget where there is no curl: Ubuntu's desktop ships wget alone.
            # The download has a deadline and is whole before bash sees
            # a line of it: a server that stalled held this installer,
            # and with it the barrier that refuses every new task, for
            # good, and what one sent before it hung up was run.  wget
            # bounds only its waits (a body that trickles in exceeds
            # none), so this interpreter runs it (_RUN_BOUNDED) and
            # kills it at the deadline of the whole download: with a
            # SIGKILL, which a wget that inherited an ignored SIGTERM
            # does not outlive, and with no sleep(1) or timeout(1).
            connect, fetch = _BOOTSTRAP_CONNECT_SECONDS, _BOOTSTRAP_FETCH_SECONDS
            argv = [
                bash, "-c",
                "if command -v curl >/dev/null; then script=$(curl -fsSL "
                f'--connect-timeout {connect} --max-time {fetch} "$KISS_BOOTSTRAP_URL"); '
                f'else script=$("$1" -c "$2" {fetch} wget -qO- -t 1 -T {connect} '
                '"$KISS_BOOTSTRAP_URL"); fi && printf "%s\\n" "$script" | bash',
                "bash", sys.executable, _RUN_BOUNDED,
            ]
            env["KISS_BOOTSTRAP_URL"] = _bootstrap_install_url()
            env["KISS_NONINTERACTIVE"] = "1"
        return self._spawn_detached(
            argv, cwd, env, self._update_log_path, conn_id,
            f"{PRODUCT_NAME} update", "runUpdate",
        )

    def _spawn_detached(
        self,
        argv: list[str],
        cwd: str,
        env: dict[str, str] | None,
        log_path: Path,
        conn_id: str,
        what: str,
        command: str,
    ) -> tuple[subprocess.Popen[bytes], int] | None:
        """Start *argv* detached from the daemon, appending its output to *log_path*.

        Shared by the self-updater, the deferred restart and the
        model-catalog updater: all must survive a restart of this daemon
        (``start_new_session=True``, ``stdin=DEVNULL``) and all report a
        spawn failure as an ``error`` event stamped with the requesting
        connection instead of raising.  Besides ``OSError`` that
        includes the ``ValueError`` ``Popen`` raises for a NUL byte in
        an argument or the environment (a deferred-restart record's
        ``home`` becomes ``KISS_HOME``).  Blocking (file I/O, process
        spawn): run it in the executor.

        Args:
            argv: The command line.
            cwd: Working directory of the child.
            env: Environment of the child (``None`` inherits the daemon's).
            log_path: Append-only log the child's stdout/stderr go to.
            conn_id: Requesting connection id (``""`` to broadcast).
            what: What is being started, for the error text.
            command: The update it is part of (``runUpdate`` or
                ``updateModels``), named in the error event: the page
                shows it as that update's last word (``done``) and as
                no other pending operation's refusal.

        Returns:
            The started process and the log's size at that moment (the
            start of this run's output), or ``None`` when the spawn
            failed.
        """
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "ab") as log:
                # Before the spawn: the child shares the open file
                # description, so its first output would move ``tell``.
                log_offset = log.tell()
                proc = subprocess.Popen(
                    argv,
                    cwd=cwd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                return proc, log_offset
        except (OSError, ValueError) as exc:
            broadcast_to_conn(self._printer, {
                "type": "error",
                "command": command,
                "done": True,
                "text": f"Failed to start {what}: {exc}",
            }, conn_id)
            return None

    async def _watch_update_exit(
        self, proc: subprocess.Popen[bytes], log_offset: int, conn_id: str, started: float,
    ) -> None:
        """Report a failed or partly failed installer.

        Polls the detached installer (no executor thread is tied up for
        the minutes an install takes, and the daemon it may restart
        never waits on it).  The problems the run recorded in
        ``$KISS_HOME/.install-problems`` (:mod:`kiss.server.install_problems`:
        a failed hook or brand-home pass, a daemon that did not come
        up, a ``uv sync`` error, ...) go to every window as the sticky
        notification the restarted daemon would otherwise send with its
        ``ready``; this daemon sends it only when the installer did not
        restart it, since the watcher dies with the daemon.  A non-zero
        exit that recorded nothing sends the requesting connection an
        ``error``: the installer's own refusal line when this run's
        slice of the update log holds one (``install.sh`` lost the
        cross-process update lock to another installer), otherwise a
        generic failure pointing at the log.  A clean exit that recorded
        nothing closes the notification a previous run may have left on
        the pages.  The notification is the newest installer's: once a
        later one was spawned, this watcher leaves it to that one's.
        Either way the installer is gone once this returns,
        so the run-admission barrier raised for it is lowered: a daemon
        the installer did not restart (a failed or no-op update) must
        accept tasks again.  Unless the barrier already belongs to the
        NEXT installer: an Update click, the idle poller or the
        deferred-restart loop that lands between this installer's exit
        and the poll that notices it raises the barrier in the loop step
        in which it takes the single-flight guard, so
        :meth:`_update_in_progress` is true again when this watcher
        checks it, and that installer's watcher lowers the barrier.

        Args:
            proc: The installer started by :meth:`_spawn_update_script`
                or :meth:`_spawn_deferred_restart`.
            log_offset: Size of the update log when *proc* started,
                i.e. where this run's output begins.
            conn_id: Requesting connection id (``""`` to broadcast).
            started: When the installer was spawned (``time.time()``):
                a problems file older than that is an earlier run's.
                A second of slack covers file systems with whole-second
                mtimes.
        """
        await _wait_exit(proc)
        if not self._update_in_progress():
            self._set_update_barrier(False)
        notice = await asyncio.to_thread(install_problems_notice, since=started - 1.0)
        newest = self._update_proc is proc
        if notice is not None:
            if newest:
                self._printer.broadcast_to_user("", notice)
            return
        if proc.returncode == 0:
            if newest:
                self._printer.broadcast_to_user(
                    "",
                    {"type": "notification", "id": INSTALL_PROBLEMS_NOTICE_ID, "close": True},
                )
            return
        output = await asyncio.to_thread(
            _read_log_from, self._update_log_path, log_offset,
        )
        text = f"{PRODUCT_NAME} update failed (exit {proc.returncode}), see {self._update_log_path}"
        for line in output.decode("utf-8", errors="replace").splitlines():
            if "another KISS update is already running" in line:
                text = f"{PRODUCT_NAME} update: {line.strip()}"
                break
        broadcast_to_conn(
            self._printer,
            {"type": "error", "command": "runUpdate", "done": True, "text": text},
            conn_id,
        )

    async def _handle_update_models(self, conn_id: str = "") -> None:
        """Refresh ``$KISS_HOME/MODEL_INFO.json`` via ``update_models.py``.

        Services the settings panel's "Update Models" button: runs
        :data:`_update_models_argv` —
        ``kiss.scripts.update_models --model-info
        $KISS_HOME/MODEL_INFO.json`` in this daemon's interpreter — as a
        detached subprocess whose output is appended to
        ``$KISS_HOME/update_models.log``.  The script seeds a missing
        target from the bundled catalog, fetches the latest vendor
        pricing/context tables, capability-tests new models, and
        rewrites the user-local catalog atomically.  Every process
        started AFTER the rewrite reads the refreshed copy through
        ``kiss.core.models.model_info`` (on installed copies; a daemon
        running from a git checkout keeps reading the checkout's bundled
        catalog); this already-running daemon holds the catalog it
        imported at startup until it is restarted.

        Mirrors :meth:`_handle_run_update`: a single-flight guard keeps
        two clicks from racing two updaters over the same file, the
        acknowledgement ``notice`` / ``error`` events are stamped with
        the requesting connection's ``connId`` so they reach only the
        clicking window, and :meth:`_watch_update_models_exit` reports
        the subprocess's exit.

        Args:
            conn_id: Requesting connection id (``""`` to broadcast).
        """
        loop = self._loop
        assert loop is not None
        if _proc_live(self._update_models_starting, self._update_models_proc):
            broadcast_to_conn(self._printer, {
                "type": "notice",
                "command": "updateModels",
                "text": (
                    "A model catalog update is already running… "
                    f"(output: {self._update_models_log_path})"
                ),
            }, conn_id)
            return
        self._update_models_starting = True
        broadcast_to_conn(self._printer, {
            "type": "notice",
            "command": "updateModels",
            "text": (
                f"Updating the model catalog {self._update_models_argv[-1]}… "
                f"(output: {self._update_models_log_path})"
            ),
        }, conn_id)
        # No await between the submission and the callback registration:
        # the guard belongs to the spawn job and its done-callback.
        try:
            spawn = _submit_spawn(
                loop, partial(self._update_models_spawned, conn_id),
                self._spawn_update_models, conn_id,
            )
        except BaseException:
            # The submission was refused (the executor is shut down, no
            # thread could be started), so its job never spawns and no
            # callback owns the guard: it goes and a later click starts
            # over.
            self._update_models_starting = False
            raise
        # Shielded: a cancelled handler leaves the spawn running, and
        # its callback releases the guard and starts the watcher.
        await asyncio.shield(spawn)

    def _update_models_spawned(
        self,
        conn_id: str,
        spawn: asyncio.Future[subprocess.Popen[bytes] | None],
    ) -> None:
        """Hand a spawned catalog updater to its exit watcher and release the guard.

        Done-callback of the spawn future of :meth:`_handle_update_models`,
        run on the event loop whether or not the handler is still
        awaiting it (as :meth:`_update_spawned` for the installer).
        The process is recorded, the single-flight guard released and
        the watcher installed in one loop step: were the guard released
        on the worker thread, a click landing before this step could
        start a second updater, whose watcher handle the first handler
        then replaced with its own, leaving a watcher that
        :meth:`stop_async` never cancels.  A failed spawn (``None``,
        already reported as an ``error`` event, or a raise the awaiting
        handler re-raises) only releases the guard.

        Args:
            conn_id: Requesting connection id (``""`` to broadcast).
            spawn: The executor future of the spawn.
        """
        failed = spawn.cancelled() or spawn.exception() is not None
        proc = None if failed else spawn.result()
        if proc is not None:
            self._update_models_proc = proc
        self._update_models_starting = False
        # ``stop_async`` cancels only the watcher that exists when it
        # runs; a spawn still in flight then must not install one on
        # the stopped server's loop (the updater is detached by design).
        if proc is not None and not self._shutdown_initiated:
            self._update_models_watch_task = asyncio.create_task(
                self._watch_update_models_exit(proc, conn_id),
            )

    def _spawn_update_models(
        self, conn_id: str = "",
    ) -> subprocess.Popen[bytes] | None:
        """Start the model-catalog updater detached, logging its output.

        Runs in the executor so file I/O and the process spawn never
        block the event loop.  ``start_new_session=True`` and
        ``stdin=DEVNULL`` detach the updater from the daemon: the
        catalog refresh (which live-probes new models) may outlive a
        daemon restart.  Spawn failures are emitted as ``error`` events
        instead of raised, stamped with the requesting connection's
        ``connId`` so only the clicking window renders the banner.

        Args:
            conn_id: Requesting connection id (``""`` to broadcast).

        Returns:
            The started process, or ``None`` when the spawn failed.
        """
        spawned = self._spawn_detached(
            self._update_models_argv, str(Path.home()), None,
            self._update_models_log_path, conn_id,
            "the model catalog update", "updateModels",
        )
        if spawned is None:
            return None
        return spawned[0]

    async def _watch_update_models_exit(
        self, proc: subprocess.Popen[bytes], conn_id: str,
    ) -> None:
        """Report the model-catalog updater's exit to the clicking window.

        Polls the detached updater without tying up an executor thread.
        A clean exit gets a completion ``notice`` (unlike the installer
        watched by :meth:`_watch_update_exit`, the catalog refresh gives
        no other feedback — no window reload, no terminal), a non-zero
        exit an ``error`` pointing at the log.

        Args:
            proc: The updater started by :meth:`_spawn_update_models`.
            conn_id: Requesting connection id (``""`` to broadcast).
        """
        await _wait_exit(proc)
        if proc.returncode == 0:
            broadcast_to_conn(self._printer, {
                "type": "notice",
                "command": "updateModels",
                "done": True,
                "text": (
                    "Model catalog update complete "
                    f"(output: {self._update_models_log_path}). New tasks "
                    "pick up the refreshed catalog; use Reset Server to "
                    "refresh this window's model list."
                ),
            }, conn_id)
            return
        broadcast_to_conn(self._printer, {
            "type": "error",
            "command": "updateModels",
            "done": True,
            "text": (
                f"Model catalog update failed (exit {proc.returncode}), "
                f"see {self._update_models_log_path}"
            ),
        }, conn_id)

    def _identify_voice_speaker(self, pcm: bytes) -> int | None:
        """Return the stable speaker number for an utterance's PCM.

        Runs on an executor thread.  The Vosk speaker-identification
        model is built lazily on first use (it may need a one-time
        download); any failure — download, model load, recognition —
        latches speaker identification off for the daemon's lifetime
        and degrades to ``None`` so voice dictation keeps working
        without speaker numbers.

        Args:
            pcm: Raw 16kHz mono s16le PCM of the utterance.

        Returns:
            The speaker number (1, 2, ...) or ``None`` on failure.
        """
        try:
            with self._voice_speaker_lock:
                if self._voice_speaker_broken:
                    return None
                if self._voice_speaker_identifier is None:
                    try:
                        self._voice_speaker_identifier = SpeakerIdentifier(
                            default_models_dir(),
                        )
                    except Exception:
                        # Before the lock is left: nobody who waits for
                        # it loads the model once more.
                        self._voice_speaker_broken = True
                        raise
                identifier = self._voice_speaker_identifier
            # Without the lock: the identifier takes its callers one at
            # a time itself, and a guest's voice may wait there for the
            # guest's store, which nobody else's voice is to wait for.
            return identifier.speaker_of(pcm)
        except Exception:
            # The model is the machine's, and no error of it quotes what
            # was said: logged in full, whoever spoke.
            self._voice_speaker_broken = True
            logger.exception("voice speaker identification failed")
            return None

    def _handle_voice_transcribe(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> Coroutine[Any, Any, None]:
        """Take a remote-web client's speech as it arrives; return what writes it down.

        The returned coroutine (:meth:`_write_down_voice`) may wait its
        turn behind the connection's earlier speech, so a dictated
        utterance is over and the time the speech is answered in runs
        from now (:meth:`DictationStreams.submit`).

        Args:
            cmd: The parsed ``voiceTranscribe`` command.
            endpoint: The client connection to reply to.

        Returns:
            The coroutine that transcribes the speech and replies.
        """
        round_tag = cmd.get("round")
        if not isinstance(round_tag, int) or isinstance(round_tag, bool):
            round_tag = None
        dictated = round_tag if cmd.get("dictation") is True else None
        deadline = self._dictation.submit(endpoint, dictated)
        return self._write_down_voice(cmd, endpoint, round_tag, deadline)

    async def _write_down_voice(
        self, cmd: dict[str, Any], endpoint: Any, round_tag: int | None, deadline: float,
    ) -> None:
        """Write down a remote-web client's speech, as it was said.

        voice.js cannot call gpt-audio itself (the API key lives on
        this machine), so after the in-page wake-word detector hears
        "Hey Sorcar" it captures the utterance that follows and ships
        it here as ``{type: 'voiceTranscribe', audio: <base64 16kHz
        mono s16le PCM>}``.  The words are written down in the language
        they were said in, never translated, by
        the KISS transcription agent (:func:`transcribe_command`) — which
        also reports the language that was spoken — the speaker is
        identified locally (best effort), and the client gets back
        ``{type: 'voiceSpeech', text, speaker, language, round}``, which
        voice.js inserts and submits as the dictated task.  ``round``
        echoes the command's integer ``round`` tag (``None`` for any
        other value): voice.js pairs a tagged reply with exactly that
        dictation, so a cancelled dictation's late reply is refused
        instead of being taken for the next one's.  An
        empty/undecodable audio
        payload or a failed transcription replies with an empty ``text``
        so the page can clear its transcribing indicator.  The audio of
        the owner's utterance is kept for debugging
        (:func:`save_voice_recording`); a guest's is not.

        A client that prepended the wake word's own audio to the
        capture marks the message ``wakePrefixed: true``; the
        transcript must then re-confirm the wake word (the dual wake
        check of :func:`~kiss.server.speech.transcribe_pcm`) or the
        utterance is rejected
        with an empty ``text``.  Such a client also sends
        ``wakeSamples`` — the sample count of the prepended audio —
        so speaker identification runs on the capture alone (the
        pre-wake ring may carry another voice).  ``wakeAgreed: true``
        says both of the page's recognizers (grammar and grammar-free)
        heard the wake word; only then may a non-English transcript
        whose wake word is not in Latin letters still be accepted.  Messages
        without ``wakePrefixed`` (older clients) keep the lenient
        behavior.

        ``dictation: true`` marks speech typed with a mic (the
        composer's, the user chat's, Baby TV's red button),
        which follows no wake word: its transcript comes back whole (a
        first word that sounds like the wake word is the user's;
        :func:`kiss.server.dictation.transcribe_said`) and
        its speaker is not identified, since the page types the words
        for the user and names no speaker.  The page has sent such an
        utterance's audio ahead while it recorded it
        (:meth:`_handle_voice_stream`), so its transcript is mostly
        ready by now (:meth:`DictationStreams.transcript`); with this
        message the utterance is over, whatever audio it carries.

        Speech whose connection has gone by the time its turn comes is
        neither kept nor transcribed nor answered; nor is it
        transcribed when the connection goes while it is kept.  What
        is not written down by *deadline* is answered as no words, and
        a speaker not identified by then as none: the page has given
        the speech up by then, and its later speech waits behind it.

        Args:
            cmd: The parsed ``voiceTranscribe`` command.
            endpoint: The client connection to reply to.
            round_tag: The command's integer ``round``, or ``None``.
            deadline: When the answer is due, on the event loop's clock
                (:meth:`DictationStreams.submit`).
        """
        if self._dictation.gone(endpoint):
            return
        raw = cmd.get("audio", "")
        pcm = b""
        if isinstance(raw, str) and 0 < len(raw) <= _MAX_VOICE_AUDIO_B64:
            try:
                pcm = base64.b64decode(raw, validate=True)
            except (binascii.Error, ValueError):
                logger.warning("voiceTranscribe with undecodable audio")
        text = ""
        language: str | None = None
        speaker: int | None = None
        dictation = cmd.get("dictation") is True
        if pcm:
            assert self._loop is not None
            expect_wake_prefix = bool(cmd.get("wakePrefixed"))
            wake_agreed = cmd.get("wakeAgreed") is True
            wake_samples = cmd.get("wakeSamples")
            if (
                not isinstance(wake_samples, int)
                or isinstance(wake_samples, bool)
                or not 0 < wake_samples < len(pcm) // 2
            ):
                wake_samples = None
            # Keep the audio as received (wake word + speech) so a
            # false trigger can be replayed later.  Never a guest's:
            # the recordings are kept in the machine's home, where the
            # owner and nobody else is to find what was said.
            info: dict[str, Any] = {
                "wakePrefixed": expect_wake_prefix,
                "wakeSamples": wake_samples,
                "wakeAgreed": wake_agreed,
            }
            recording = None
            if not guest.active():
                recording = await by_deadline(self._loop.run_in_executor(
                    None, save_voice_recording, pcm, info,
                ), deadline)
            if self._dictation.gone(endpoint):
                return
            try:
                if dictation:
                    result = await self._dictation.transcript(endpoint, round_tag, pcm, deadline)
                else:
                    heard = await by_deadline(self._loop.run_in_executor(
                        None,
                        partial(
                            transcribe_command,
                            pcm,
                            expect_wake_prefix=expect_wake_prefix,
                            wake_agreed=wake_agreed,
                            wake_samples=wake_samples,
                        ),
                    ), deadline)
                    result = heard if heard is not None else {"text": "", "language": None}
                text = result["text"]
                language = result["language"]
            except Exception:
                # A failed transcription must still reply with empty
                # text so the client can clear its transcribing
                # spinner (F4-15).
                user_context.log_failure(logger, "voiceTranscribe transcription failed")
                text = ""
                language = None
            if recording is not None:
                info.update(text=text, language=language, accepted=bool(text))
                await by_deadline(self._loop.run_in_executor(
                    None, update_voice_recording_info, recording, info,
                ), deadline)
            if text and not dictation:
                # Speaker identification uses the capture alone: the
                # client's wakeSamples marks where the prepended
                # pre-wake ring (which may carry another voice) ends.
                speaker_pcm = pcm
                if wake_samples is not None:
                    speaker_pcm = pcm[2 * wake_samples:]
                speaker = await by_deadline(self._loop.run_in_executor(
                    None, self._identify_voice_speaker, speaker_pcm,
                ), deadline)
        elif dictation:
            # Nothing to transcribe: what the page sent ahead of the
            # utterance is given up, and no request is made.
            await self._dictation.transcript(endpoint, round_tag, pcm, deadline)
        await self._reply_direct(
            endpoint,
            {
                "type": "voiceSpeech", "text": text, "speaker": speaker,
                "language": language, "round": round_tag,
            },
            "voiceTranscribe",
        )

    def _handle_voice_stream(self, cmd: dict[str, Any], endpoint: Any) -> None:
        """Take the audio of a dictated utterance while it is recorded.

        voice.js sends an utterance of the composer's mic in pieces as
        it records it, ``{type: 'voiceStream', round, audio: <base64
        16kHz mono s16le PCM>}``, ahead of the ``voiceTranscribe`` that
        carries it whole under the same ``round``.  The pieces let the
        transcription start before the utterance is over and are
        answered with the words made out so far, ``{type:
        'voicePartial', round, text}``, which the page shows until the
        transcript arrives (:mod:`kiss.server.dictation`).  A piece
        that names no round or carries no decodable audio is dropped:
        the utterance is then transcribed when it arrives whole.

        Args:
            cmd: The parsed ``voiceStream`` command.
            endpoint: The client connection that records.
        """
        round_tag = cmd.get("round")
        raw = cmd.get("audio")
        if (
            not isinstance(round_tag, int)
            or isinstance(round_tag, bool)
            or not isinstance(raw, str)
            or not 0 < len(raw) <= _MAX_VOICE_AUDIO_B64
        ):
            return
        try:
            chunk = base64.b64decode(raw, validate=True)
        except (binascii.Error, ValueError):
            return
        self._dictation.feed(endpoint, round_tag, chunk)

    async def _send_voice_partial(self, endpoint: Any, round_tag: int, text: str) -> None:
        """Send a page the words made out so far of the utterance it records."""
        await self._reply_direct(
            endpoint,
            {"type": "voicePartial", "round": round_tag, "text": text},
            "voiceStream",
        )

    # Client commands are untrusted JSON: every file-oriented handler
    # (``openFile``, ``shareChat``, ``shareChatTasks``, ``checkPaths``,
    # ``ready``) must blank a non-string ``tabId`` / ``title`` /
    # ``chatId`` rather than let it flow into path or reply construction.
    _cmd_str = staticmethod(str_field)

    def _reader(self, cmd: dict[str, Any]) -> str:
        """Return who reads the reply to *cmd*, as ``shown_to`` is told: ``""`` for the owner."""
        viewer = self._agent_server._sender(cmd).viewer
        return "" if viewer.owner else viewer.user

    def _cmd_work_dir(self, cmd: dict[str, Any]) -> str:
        """Return the command's ``workDir``, else the daemon work dir.

        An explicit ``workDir`` wins; a missing, empty or non-string
        value falls back to the backend's global working directory
        (never empty: ``AgentServer`` seeds it with the process cwd or
        the home directory).  Shared by the file handlers so relative
        paths resolve identically everywhere.

        A guest's command works in a folder of the guest's
        (:func:`kiss.core.guest.work_dir`): the ``workDir`` it names
        when that is in the guest's home, in a folder of the owner
        setting ``guest_dirs`` or in one shared with the guest in full
        mode, else ``work`` of the guest's home.  Never the daemon's
        work dir, which is the owner's.  The command's handler runs in
        the guest's context (``ServerApi.dispatch``); one that reached
        this outside it is refused, not served as the owner.

        Nor does the owner's command work in a folder of another user
        of the machine that was not shared with the owner
        (:func:`kiss.core.guest.another_users`): it works in the
        daemon's work dir, so no handler lists, searches or runs git
        there.

        Raises:
            kiss.core.guest.Refused: A guest's command, handled outside
                the guest's context.
        """
        if cmd.get("isOwner") is False and not guest.active():
            raise guest.Refused(users.OWNER_ONLY)
        folder = guest.work_dir(self._cmd_str(cmd, "workDir"))
        if folder and guest.another_users(folder):
            folder = ""
        base = self._agent_server.work_dir
        if (
            folder
            and cmd.get("authKind") == "remote"
            and not cmd.get("localClient", True)
            and not guest.active()
        ):
            # A non-local password client's workDir may narrow within the
            # daemon's workspace, never re-root confinement outside it.
            if not self._inside(os.path.realpath(folder), os.path.realpath(base)):
                return base
        return folder or base

    def _file_cmd_root(self, cmd: dict[str, Any]) -> str:
        """The workspace root confining this file read/write or ``fsAction`` command.

        For a non-local ``loopback`` or ``remote`` session, an explicit ``workDir``
        (or a global ``work_dir`` changed by ``setWorkDir``) is honoured only when it
        lies inside the allowed roots pinned at connection admission; otherwise the
        pinned root itself is used, never an outside folder.

        Args:
            cmd: The stamped command.

        Returns:
            The folder paths in this command resolve and confine against.
        """
        work_dir = self._cmd_work_dir(cmd)
        roots = self._nonlocal_file_roots(cmd)
        if roots is None:
            return work_dir
        real_wd = os.path.realpath(work_dir)
        if any(self._inside(real_wd, r) for r in roots):
            return real_wd
        return roots[0]

    def _nonlocal_file_roots(self, cmd: dict[str, Any]) -> list[str] | None:
        """Real folders a ``local: false`` file command is confined to, or ``None`` if not.

        Returns ``None`` for local-token clients and guests (governed by the
        guest door checks) and for non-file internal commands.  For non-local
        ``loopback`` and ``remote`` sessions the root is ``baseWorkDir`` — the
        daemon workspace pinned at connection admission by ``_ws_handler`` and
        stamped by ``_stamp_sender``, never a client ``workDir`` and never a
        later global ``work_dir`` moved by ``setWorkDir``/``saveConfig``.  A
        loopback client may also reach its own tab's worktree folder.

        Args:
            cmd: The stamped command.

        Returns:
            Allowed real folders, or ``None`` when no extra confinement applies.
        """
        if cmd.get("localClient", True) or guest.active():
            return None
        kind = cmd.get("authKind")
        if kind not in ("loopback", "remote"):
            return None
        server_wd = str(getattr(self._agent_server, "work_dir", "") or os.getcwd())
        base = os.path.realpath(self._cmd_str(cmd, "baseWorkDir") or server_wd)
        roots = [base]
        if kind == "loopback":
            wt = self._printer.worktree_dir_for_tab(self._cmd_str(cmd, "tabId"))
            if wt:
                wt_real = os.path.realpath(wt)
                if wt_real not in roots:
                    roots.append(wt_real)
        return roots

    def _nonlocal_file_error(self, cmd: dict[str, Any], target: str) -> str:
        """Why a non-local client may not read or write *target*, or ``""`` when it may.

        Args:
            cmd: The stamped command.
            target: The resolved target path.

        Returns:
            A refusal message for the reply's ``error``, or ``""`` if allowed.
        """
        if cmd.get("localClient", True):
            return ""
        endpoint_file = self._local_endpoint_file
        if endpoint_file and os.path.realpath(target) == os.path.realpath(str(endpoint_file)):
            return "The daemon's local endpoint file is private."
        roots = self._nonlocal_file_roots(cmd)
        if roots is not None and not any(
            self._inside(os.path.realpath(target), r) for r in roots
        ):
            return f"Not inside the workspace: {self._cmd_str(cmd, 'path') or target}"
        return ""

    def _resolve_tab_file(
        self,
        raw_path: str,
        work_dir: str,
        tab_id: str,
        # Passed (positionally, through asyncio.to_thread) by _open_path_only_prompt.
        file_only: bool = False,
    ) -> Path | None:
        """Resolve *raw_path* for a tab, trying its pending worktree too.

        The one resolution ``openFile``, ``checkPaths`` and a path-only
        ``submit`` use: the path is resolved against *work_dir* first;
        when that names no file and the tab
        has a pending worktree (a finished worktree task whose branch is
        not merged yet), the same relative path is tried inside the
        worktree directory — that is where the task's committed
        artifacts live until the merge.

        A *work_dir* naming a worktree that was merged and removed (a
        stored task keeps the folder it ran in) stands for the same
        folder of its repository, for a path that stays inside it; a
        path that leaves the folder resolves as written.  An absolute
        path into such a worktree stands for the repository's copy too.

        Args:
            raw_path: The path as printed in the transcript (may be
                relative, absolute, or ``~``-prefixed).
            work_dir: The tab's working directory.
            tab_id: The requesting client's tab id (may be ``""``).
            file_only: Accept regular files only.  A directory
                candidate is skipped rather than returned, so it can
                neither satisfy the lookup nor shadow a pending-worktree
                file at the same relative path.

        Returns:
            The resolved path when it names an existing regular file
            (or, unless *file_only*, a directory), otherwise ``None``.

        Raises:
            kiss.core.guest.Refused: For a guest, when *raw_path* is
                outside what the guest may read
                (:func:`kiss.core.guest.readable`).  It is refused by
                the path as asked, before anything is looked at there,
                so the answer tells neither whether the path exists
                nor where a link in it leads.  A candidate the guest
                may not read (a pending worktree, the repository of a
                removed one) is passed over instead: it is not what
                was asked for.  So is, for anybody, a candidate the
                doors may not show them
                (:func:`kiss.core.guest.browsable`): the path is
                answered as one that names no file.
        """
        try:
            path = Path(_expand_user(raw_path))
            refusal = guest.readable(str(Path(work_dir, path)), work_dir)
            if refusal:
                raise guest.Refused(refusal)
            if path.is_absolute() or not work_dir:
                # Resolved first: ``..`` must leave the worktree as written.
                candidates = [remap_vanished_worktree(path.resolve())]
            else:
                folder = Path(work_dir)
                remapped = remap_vanished_worktree(folder)
                if remapped != folder and (folder / path).resolve().is_relative_to(
                    folder.resolve()
                ):
                    folder = remapped
                candidates = [folder / path]
                wt_dir = self._printer.worktree_dir_for_tab(tab_id)
                if wt_dir and wt_dir != work_dir:
                    candidates.append(Path(wt_dir) / path)
            for candidate in candidates:
                resolved = candidate.resolve()
                if (
                    not guest.readable(str(resolved), work_dir)
                    and guest.browsable(str(resolved))
                    and (resolved.is_file() or (not file_only and resolved.is_dir()))
                ):
                    return resolved
        except (OSError, ValueError) as exc:
            # ValueError: a path with an embedded NUL byte.  The caller
            # reports "File not found": the log keeps the real reason
            # (of a guest's path, folder and error what kind each is:
            # the log is the machine's).
            logger.warning(
                "cannot resolve %r under %r: %s",
                user_context.log_value(raw_path), user_context.log_value(work_dir),
                user_context.log_error(exc),
            )
            return None
        return None

    def _resolve_report_file(
        self, raw_path: str, work_dir: str, tab_id: str, since: object,
    ) -> Path | None:
        """Find the report a task of *tab_id* wrote at *raw_path*, once it is in the checkout.

        A page shows a finished task's report once the worktree it was
        written in is merged, and never before, so it asks for the file
        with ``report`` (see :meth:`_handle_open_file`).  Whether it is
        merged is what the daemon was told while it logged the tab's run
        (:meth:`WebPrinter.worktree_merged`), never a guess from a
        file's date, from the directories that exist or from what an
        agent holds now:

        * the log does not hold the run, or a worktree the report may
          have been written in is not known to be merged: nothing;
        * every such worktree is merged: the repository's file (a path
          into the removed worktree stands for it), unless its path is
          git-ignored, for a merge carries no ignored file and the file
          there is another one;
        * the run made no worktree of the path's repository: the file
          the task wrote into the checkout.

        A file still inside a worktree directory is unmerged work and a
        missing file is no report: nothing either.

        Args:
            raw_path: The path as the task's ``Write`` named it.
            work_dir: The folder a relative path resolves in.
            tab_id: The tab whose task wrote the report.
            since: When the task wrote it, in milliseconds since the
                epoch (the ``ts`` the daemon stamped on its ``Write``
                call), which tells the run.  Anything but a number:
                nothing.

        Returns:
            The report's file, or ``None`` when there is none to show.

        Raises:
            kiss.core.guest.Refused: For a guest, when the path is
                outside what the guest may read (refused by the path
                as asked, as in :meth:`_resolve_tab_file`).
        """
        if isinstance(since, bool) or not isinstance(since, (int, float)):
            return None
        try:
            asked = Path(work_dir) / _expand_user(raw_path)
            refusal = guest.readable(str(asked), work_dir)
            if refusal:
                raise guest.Refused(refusal)
            path = asked.resolve()
            merged = self._printer.worktree_merged(tab_id, path, since)
            if merged is False:
                return None
            path = remap_vanished_worktree(path)
            if inside_kiss_worktree(path) or not guest.browsable(str(path)) or not path.is_file():
                return None
            if merged and GitWorktreeOps.is_ignored(path.parent, path):
                return None
            return path
        except (OSError, ValueError) as exc:
            # ValueError: a path with an embedded NUL byte.  Logged as
            # in :meth:`_resolve_tab_file`.
            logger.warning(
                "cannot resolve report %r under %r: %s",
                user_context.log_value(raw_path), user_context.log_value(work_dir),
                user_context.log_error(exc),
            )
            return None

    async def _handle_open_file(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None:
        """Serve the file an ``openFile`` names to its client.

        Handles the ``openFile`` command sent by ``media/main.js`` when
        the user clicks a file link (``span[data-path]``) in a chat
        page.  The path is resolved by :meth:`_resolve_tab_file` (``~``
        expansion, the command's ``workDir``, then the tab's pending
        worktree) and the content is sent directly to the requesting
        *endpoint* via :meth:`_reply_direct` — never broadcast — as a
        single ``fileContent`` JSON object::

            {"type": "fileContent", "path": <resolved abs path>,
             "name": <basename>, "tabId": <echo of cmd tabId>,
             "line": <echo of cmd line, when a positive int>,
             "content": <utf-8 text>,
             "version": <_file_version of the bytes read>}   # on success
            {"type": "fileContent", "path": ..., "name": ..., "tabId": ...,
             "binary": true, "mime": "application/pdf" | "image/...",
             "size": <bytes>, "base64": <bytes>}   # PDF / image viewer
            {"type": "fileContent", "path": ..., "name": ..., "tabId": ...,
             "binary": true, "mime": "video/..." | "audio/...",
             "size": <bytes>, "url": "/file/<token>/<name>"}   # player
            {"type": "fileContent", "path": ..., "name": ...,
             "tabId": ..., "error": <message>}  # on failure
            {"type": "fileContent", "path": <resolved abs path>,
             "name": <basename>, "tabId": ..., "error": <message>,
             "unsupported": true, "size": <bytes>, "mime": <type or "">,
             "url": "/file/<token>/<name>",
             "tooLarge": true (past its cap)}   # content no tab can show

        A PDF or image (``_INLINE_BINARY_MIMES``, up to
        ``_OPEN_BINARY_MAX_BYTES``) is served base64-encoded so the
        client can show it in a viewer tab instead of refusing it as a
        binary file.

        A video or a sound file (``video/*``, ``audio/*``) carries none
        of its bytes: its ``url`` is a ``/file/`` link
        (:meth:`_file_link`) the client's player streams it from.

        Any other binary file (NUL byte in the first 8 KiB), and any
        file past its cap, is one whose content no tab can show: its
        ``error`` reply is flagged ``unsupported``, names the resolved
        file and says its size and type, and its ``url`` (with
        ``?download=1``) downloads it,
        so the client can show what it is in a tab, offer the download,
        and have it opened by the machine's default application
        (:meth:`_handle_open_with_default_app`) or ask for its bytes.
        A command flagged ``download`` asks for those: the bytes of any
        regular file up to ``_OPEN_BINARY_MAX_BYTES``, in the binary
        reply's shape with ``download`` echoed and the ``mime`` of
        :func:`_download_mime`.  The client offers them as a file to
        save, whatever the type.

        A command carrying a ``token`` gets it echoed on every reply
        (success, binary or error): ``media/main.js`` sends a tokened
        ``openFile`` for each ``<img>`` of a result, answer or preview
        whose ``src`` is a file path, and routes the reply to that
        image instead of opening a content tab.

        A ``path:NN`` link's line number arrives as the command's
        ``line`` field; echoing it lets ``media/main.js`` jump the
        opened content tab to that line.  ``version`` stamps the file
        as read (:func:`_file_version`); the client's ``saveFile``
        sends it back so :meth:`_handle_save_file` can detect a file
        that changed on disk while it was open (directory listings
        carry no ``version``: they are never saved).

        Relative paths are resolved against the command's ``workDir``
        (stamped per-connection by
        :meth:`kiss.server.sorcar.ServerApi.dispatch`) and
        fall back to the daemon work dir.  Missing files, unreadable
        files, files larger than :data:`_OPEN_FILE_MAX_BYTES`, and
        binary files (NUL byte in the first 8 KiB) produce an ``error``
        reply instead of content.  An HTML page (``_PREVIEW_SUFFIXES``)
        has the cap :data:`_OPEN_PREVIEW_MAX_BYTES` instead: past the
        editor cap it is sent without ``version``,
        so the client shows its preview frame read-only, and in frames
        of :data:`_FILE_CONTENT_CHUNK_CHARS` (every one but the last
        flagged ``more``, see :func:`_reply_frames`).  A path naming a
        directory replies
        with a plain-text listing (:func:`_directory_listing_text`) as
        the ``content``.

        Args:
            cmd: The parsed ``openFile`` command (``path``, optional
                ``workDir``, ``tabId``, ``line``, ``token``,
                ``background``, ``download``, and ``report`` with
                ``since`` for a finished task's report — see
                :meth:`_resolve_report_file`).
            endpoint: The requesting connection.
        """
        raw_path = self._cmd_str(cmd, "path")
        if not raw_path:
            return
        work_dir = self._file_cmd_root(cmd)
        tab_id = self._cmd_str(cmd, "tabId")
        token = self._cmd_str(cmd, "token")
        download = cmd.get("download") is True
        line = cmd.get("line")
        if isinstance(line, bool) or not isinstance(line, int) or line < 1:
            line = 0

        def _read_file() -> dict[str, Any]:
            reply: dict[str, Any] = {
                "type": "fileContent",
                "path": raw_path,
                "name": Path(raw_path).name,
                "tabId": tab_id,
            }
            if token:
                reply["token"] = token
            if line:
                reply["line"] = line
            if cmd.get("background") is True:
                # The Explorer's "Open to the Side": the client opens
                # the tab without switching to it.
                reply["background"] = True
            try:
                if cmd.get("report") is True:
                    path = self._resolve_report_file(
                        raw_path, work_dir, tab_id, cmd.get("since"),
                    )
                else:
                    path = self._resolve_tab_file(raw_path, work_dir, tab_id)
                if path is None:
                    reply["error"] = f"File not found: {raw_path}"
                    return reply
                refusal = self._nonlocal_file_error(cmd, str(path))
                if refusal:
                    raise guest.Refused(refusal)
                if path.is_dir():
                    # A clicked directory link: reply with a plain-text
                    # listing instead of file content.  isDirectory
                    # tells the client to render the listing as plain
                    # text even when the directory NAME looks like a
                    # markdown/HTML file (foo.md, foo.html, ...).
                    reply["path"] = str(path)
                    reply["name"] = path.name or str(path)
                    reply["isDirectory"] = True
                    reply["content"] = _directory_listing_text(path, work_dir)
                    return reply
                # The type the file's bytes are served as: a download's,
                # a PDF's or an image's for the viewer tab; text has none.
                mime = _download_mime(path) if download else _inline_binary_mime(path)
                # The cap is enforced on the bytes actually read, not
                # on a ``stat`` size: a file still being appended to (a
                # log a transcript links to) can outgrow its stat before
                # the read, and the whole of it would land in one frame.
                preview = not download and path.suffix.lower() in _PREVIEW_SUFFIXES
                cap = _OPEN_BINARY_MAX_BYTES if mime else _OPEN_FILE_MAX_BYTES
                limit = _OPEN_PREVIEW_MAX_BYTES if preview else cap
                with _open_regular_file(path, work_dir) as f:
                    size = os.fstat(f.fileno()).st_size
                    # A video or a sound file: the client plays it from a
                    # /file/ link, so only its head is read.  Only a
                    # binary one is: a playlist or lyrics named like a
                    # sound file is text, and opens as text.
                    stream = "" if download else _stream_mime(path)
                    data = f.read(8192) if stream else b""
                    if b"\0" not in data:
                        stream = ""
                        data += f.read(limit + 1 - len(data))
                if stream:
                    reply["path"] = str(path)
                    reply["name"] = path.name
                    reply["binary"] = True
                    reply["mime"] = stream
                    reply["size"] = size
                    reply.update(self._file_link(cmd, path, work_dir, size))
                    return reply
                binary = not mime and b"\0" in data[:8192]
                oversize = len(data) > cap
                too_large = len(data) > limit
                if (binary or too_large) and not download:
                    # No tab can show its content (a binary file of any
                    # size, a file past its cap): the reply names the
                    # resolved file and says what it is, and the client
                    # shows that in a tab, with the file's download
                    # link and, on this machine, an open in its default
                    # application.
                    reply["unsupported"] = True
                    reply["path"] = str(path)
                    reply["name"] = path.name
                    reply["size"] = size
                    reply["mime"] = mimetypes.guess_type(path.name, strict=False)[0] or ""
                    reply.update(self._file_link(cmd, path, work_dir, size))
                if too_large:
                    reply["error"] = f"File too large to display: {raw_path}"
                    if not download:
                        reply["tooLarge"] = True
                    return reply
                if mime:
                    # A PDF or an image: the client shows the bytes in
                    # a viewer tab (blob: URL) instead of an editor.  A
                    # download: it offers them as a file to save.
                    reply["path"] = str(path)
                    reply["name"] = path.name
                    reply["binary"] = True
                    reply["mime"] = mime
                    reply["size"] = len(data)
                    reply["base64"] = base64.b64encode(data).decode("ascii")
                    if download:
                        reply["download"] = True
                    return reply
                if binary:
                    reply["error"] = f"Cannot display binary file: {raw_path}"
                    return reply
                reply["path"] = str(path)
                reply["name"] = path.name
                try:
                    reply["content"] = data.decode("utf-8")
                except UnicodeDecodeError:
                    # Not valid UTF-8 (Latin-1, a stray byte, ...): show
                    # it with replacement characters but WITHOUT a
                    # version stamp, so the client keeps its read-only
                    # viewer — saving the U+FFFDs back would corrupt
                    # the bytes the decoder could not represent.
                    reply["content"] = data.decode("utf-8", errors="replace")
                    return reply
                if oversize:
                    # An HTML page past the editor cap: the preview
                    # frame shows it, and without a version stamp the
                    # client opens no editor (nothing to save) for it.
                    return reply
                # The client hands this back with its saveFile command,
                # so _handle_save_file can tell that the file changed on
                # disk while it was open in the editor.  Its presence is
                # also what makes the client's editor editable.
                reply["version"] = _file_version(data)
            except guest.Refused as exc:
                # A guest of the machine, outside the folders they may
                # read: the page shows the sentence in the tab it asked
                # the file for.
                reply["error"] = str(exc)
            except OSError as exc:
                reply["error"] = f"Failed to read {raw_path}: {exc}"
            return reply

        reply = await asyncio.to_thread(_read_file)
        await self._reply_direct(endpoint, reply, "openFile")

    def _file_link(
        self, cmd: dict[str, Any], path: Path, work_dir: str, size: int,
    ) -> dict[str, Any]:
        """Issue an ``openFile`` reply's ``/file/`` link to *path* (:mod:`kiss.server.file_links`).

        The file was read while the daemon worked for the command's
        sender.  Where it does so no longer by now
        (``TaskRunner._removed_user_refusal``, what
        :meth:`_open_linked_file` asks at every request), no link is
        kept: the address in the reply is that of a token no link has.

        Args:
            cmd: The ``openFile`` command: the link is its sender's
                (:meth:`_open_linked_file`).
            path: The resolved file ``openFile`` found the requester may read.
            work_dir: The work folder of a guest's command; the owner's is ``""``.
            size: The file's size.

        Returns:
            The reply's fields for it: the link's address as ``url`` and,
            for a file too big for the link to answer whole
            (:data:`_FILE_LINK_WHOLE_MAX_BYTES`), ``noDownload``.
        """
        token = self._file_links.issue(
            path, work_dir, _sender_stamps(cmd), self._agent_server._removed_user_refusal,
        )
        link: dict[str, Any] = {"url": f"/file/{token}/{quote(path.name)}"}
        if size > _FILE_LINK_WHOLE_MAX_BYTES:
            link["noDownload"] = True
        return link

    def _written_for_guest(self, path: Path, data: bytes, work_dir: str) -> bool:
        """Write *data* to the file *path* for a guest of the machine; whether it was one's save.

        Asked by :meth:`_handle_save_file` where the file is written.
        This daemon serves one user: every save is the owner's, and
        nothing is written here.  A daemon that serves several users
        writes a guest's file its own way and answers ``True``.

        Args:
            path: The resolved file.
            data: The bytes it is to hold.
            work_dir: The work folder of the command.

        Raises:
            OSError: *path* cannot be written.
            kiss.core.guest.Refused: The guest may not write it.
        """
        return False

    async def _handle_save_file(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None:
        """Write a remote-web client's editor text back to its file.

        Handles the ``saveFile`` command sent by ``media/main.js`` when
        the user saves an editable content tab (Ctrl/Cmd+S or its Save
        button).  The reply is a single ``fileSaved`` JSON object sent
        directly to the requesting *endpoint* — never broadcast —
        with the shape::

            {"type": "fileSaved", "ok": true,
             "path": <resolved abs path>, "name": <basename>,
             "tabId": <echo>, "token": <echo>,
             "version": <_file_version of the bytes written>}  # ok
            {"type": "fileSaved", "ok": false, "path": ..., "name": ...,
             "tabId": ..., "token": ..., "error": <message>,
             "conflict": true}   # conflict=true only for a stale version

        The path is resolved exactly like :meth:`_handle_open_file`
        resolves it and MUST name an existing regular file: the editor
        only ever shows files the daemon served, so a path that names
        nothing (or a directory) is refused rather than created.  The
        content must be a string no larger than
        :data:`_OPEN_FILE_MAX_BYTES` (the display cap — anything bigger
        could not have been opened).  When the command carries the
        ``version`` the ``fileContent`` reply reported, a file whose
        current :func:`_file_version` no longer matches was changed by
        someone else while it was open (the agent, a shell, another
        client):
        the write is refused with ``conflict`` set unless ``force`` is
        true, so the client can offer the user an explicit overwrite.
        A file that already holds the very text being saved is not a
        conflict (the same save, sent again after its reply was lost).
        Check and write happen under the Explorer's
        :data:`kiss.server.fs_actions.MUTATION_LOCK`, so of two
        clients of THIS daemon racing with the same stale stamp exactly
        one wins, and an Explorer action on the file (a rename or a
        paste onto it, a delete) runs before the check or after the
        write, never in between; a sibling process writing the file
        concurrently is outside that guarantee (the same as any
        editor's).
        The file is replaced atomically
        (:func:`~kiss.core.utils.atomic_write_text`) with its
        permission bits preserved, and written byte-for-byte as UTF-8
        without newline translation so CRLF files stay CRLF.  Where a
        program of another user can write a folder around the file
        (:func:`kiss.server.fs_actions._saved_by_name`) the owner's is
        written in its folder as that folder is opened for the write
        (:func:`kiss.server.fs_actions._pinned`), and what was opened
        is asked about again: a link that a guest's program puts in the
        place of a folder of the path, once the path was resolved,
        leads the save into no folder of another user.  The bits kept
        are then those of the entry of that folder that the save
        replaces, looked at as it is: what is no file by then (a link
        put in its place) is replaced by a file that its owner alone
        reads and writes, with no bits of what the link leads to.

        Args:
            cmd: The parsed ``saveFile`` command (``path``,
                ``content``, optional ``workDir``, ``tabId``,
                ``token``, ``version``, ``force``).
            endpoint: The requesting WSS connection.
        """
        raw_path = self._cmd_str(cmd, "path")
        if not raw_path:
            return
        content = cmd.get("content")
        work_dir = self._file_cmd_root(cmd)
        tab_id = self._cmd_str(cmd, "tabId")
        token = self._cmd_str(cmd, "token")
        expected_version = self._cmd_str(cmd, "version")
        force = cmd.get("force") is True
        from kiss.server.fs_actions import MUTATION_LOCK, _pinned, _saved_by_name

        def _write_file() -> dict[str, Any]:
            reply: dict[str, Any] = {
                "type": "fileSaved",
                "ok": False,
                "path": raw_path,
                "name": Path(raw_path).name,
                "tabId": tab_id,
                "token": token,
            }
            if not isinstance(content, str):
                reply["error"] = "Nothing to save: the content is not text"
                return reply
            try:
                # JSON may legally carry a lone surrogate ("\ud800"),
                # which has no UTF-8 form: refuse it instead of raising
                # past the reply.
                data = content.encode("utf-8")
            except UnicodeEncodeError:
                reply["error"] = "Nothing to save: the content is not valid text"
                return reply
            if len(data) > _OPEN_FILE_MAX_BYTES:
                reply["error"] = f"File too large to save: {raw_path}"
                return reply
            try:
                path = self._resolve_tab_file(raw_path, work_dir, tab_id)
                if path is None:
                    reply["error"] = f"File not found: {raw_path}"
                    return reply
                refusal = self._nonlocal_file_error(cmd, str(path))
                if refusal:
                    reply["error"] = refusal
                    return reply
                if not cmd.get("localClient", True) and (
                    ".git" in Path(str(path)).parts
                    or ".git" in Path(os.path.realpath(str(path))).parts
                ):
                    reply["error"] = "Git metadata folders cannot be changed from here."
                    return reply
                reply["path"] = str(path)
                reply["name"] = path.name
                if path.is_dir():
                    reply["error"] = f"Cannot save a directory: {raw_path}"
                    return reply
                refusal = guest.writable(str(path), work_dir)
                if refusal:
                    reply["error"] = refusal
                    return reply
                # The version check and the publish must be one step:
                # two clients saving the same file with the same stale
                # stamp would otherwise both pass the check and the
                # second silently overwrite the first.
                with MUTATION_LOCK:
                    st = path.stat()
                    if expected_version and not force:
                        # Bounded like _handle_open_file's read: a file
                        # that outgrew the display cap since it was
                        # opened cannot match its stamp anyway.
                        with _open_regular_file(path, work_dir) as f:
                            current = f.read(_OPEN_FILE_MAX_BYTES + 1)
                        # A file that already holds the text being saved
                        # is no conflict, whatever its stamp: it is this
                        # save sent again after its reply was lost with
                        # the connection (the client still holds the
                        # stamp of the text it opened).
                        if current != data and _file_version(current) != expected_version:
                            reply["error"] = (
                                f"{path.name} changed on disk since it was opened"
                            )
                            reply["conflict"] = True
                            return reply
                    if not self._written_for_guest(path, data, work_dir):
                        # *path* is resolved inside the tab's folder: a link
                        # put there since then is replaced, not written through.
                        if _saved_by_name(str(path)):
                            atomic_write_text(
                                path, content, mode=stat_module.S_IMODE(st.st_mode),
                                follow_symlink=False,
                            )
                        else:
                            # A program of another user can write around the file: it is written
                            # in its folder as that is opened now, which is asked about again.
                            with _pinned(path.parent, "", path.name) as folder:
                                held = folder / path.name
                                kept = held.lstat().st_mode  # of the entry that is replaced
                                regular = stat_module.S_ISREG(kept)
                                atomic_write_text(
                                    held, content, follow_symlink=False,
                                    mode=stat_module.S_IMODE(kept) if regular else 0o600,
                                )
                    reply["ok"] = True
                    reply["version"] = _file_version(data)
            except guest.Refused as exc:
                reply["error"] = str(exc)
            except OSError as exc:
                reply["error"] = f"Failed to save {raw_path}: {exc}"
            return reply

        reply = await asyncio.to_thread(_write_file)
        await self._reply_direct(endpoint, reply, "saveFile")

    async def _handle_open_in_browser(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None:
        """Open the HTML file an ``openInBrowser`` names in this machine's default browser.

        Handles the ``openInBrowser`` command ``media/main.js`` sends
        for the "Open in Browser" button of an HTML content tab whose
        page runs on this machine.  The reply goes directly to the
        requesting *endpoint* — never broadcast — with the shape::

            {"type": "openInBrowserResult", "opened": <bool>,
             "path": <echo of the command's path>,
             "token": <echo of the command's token, when it has one>}

        ``opened`` is false for a path that names no HTML file and on
        a daemon that can start no browser (:meth:`_open_html_file`):
        the page then shows the document through ``stageHtmlView``
        instead.  The ``token`` tells the page which click the reply
        answers: the path alone also names a tab that was closed and
        opened again meanwhile.

        Args:
            cmd: The parsed ``openInBrowser`` command (``path``,
                optional ``workDir``, ``tabId``, ``token``).
            endpoint: The requesting WSS connection.
        """
        await self._reply_opened(cmd, endpoint, "openInBrowser", self._open_html_file)

    async def _handle_open_with_default_app(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None:
        """Open the file an ``openWithDefaultApp`` names with this machine's default application.

        Handles the ``openWithDefaultApp`` command ``media/main.js``
        sends, from a page that runs on this machine, for a clicked
        file no tab can show (an ``openFile`` reply flagged
        ``unsupported``).  The reply goes directly to the requesting
        *endpoint* — never broadcast — with the shape::

            {"type": "openWithDefaultAppResult", "opened": <bool>,
             "path": <echo of the command's path>,
             "token": <echo of the command's token, when it has one>}

        ``opened`` is false for a path that names no file, for a
        program, and on a daemon that can start no application
        (:meth:`_open_file_with_default_app`): the page then says that
        the file cannot be displayed.

        Args:
            cmd: The parsed ``openWithDefaultApp`` command (``path``,
                optional ``workDir``, ``tabId``, ``token``).
            endpoint: The requesting WSS connection.
        """
        await self._reply_opened(
            cmd, endpoint, "openWithDefaultApp", self._open_file_with_default_app,
        )

    async def _reply_opened(
        self,
        cmd: dict[str, Any],
        endpoint: Any,
        what: str,
        opener: Callable[[str, str, str], bool],
    ) -> None:
        """Run *opener* on the file *cmd* names and tell *endpoint* whether it opened.

        Args:
            cmd: The parsed command (``path``, optional ``workDir``,
                ``tabId``, ``token``).
            endpoint: The requesting WSS connection.
            what: The command's name; the reply's type is
                ``<what>Result``.
            opener: Called off the event loop with the path, the folder
                a relative path resolves in and the tab id; returns
                whether it opened the file.
        """
        raw_path = self._cmd_str(cmd, "path")
        opened = await asyncio.to_thread(
            opener, raw_path, self._cmd_work_dir(cmd), self._cmd_str(cmd, "tabId"),
        )
        reply: dict[str, Any] = {"type": f"{what}Result", "opened": opened, "path": raw_path}
        token = self._cmd_str(cmd, "token")
        if token:
            reply["token"] = token
        await self._reply_direct(endpoint, reply, what)

    def _open_html_file(self, raw_path: str, work_dir: str, tab_id: str) -> bool:
        """Open the HTML file at *raw_path* in the default browser of this machine.

        The path is resolved exactly like :meth:`_handle_open_file`
        resolves it and must name an existing regular ``.html`` /
        ``.htm`` file (``_PREVIEW_SUFFIXES``); the browser is handed
        its ``file://`` address.  Blocks while the opener starts, so it
        runs off the event loop.

        Args:
            raw_path: The path as the page holds it.
            work_dir: The folder a relative path resolves in.
            tab_id: The tab whose pending worktree is tried too.

        Returns:
            Whether a browser was started on the file: ``False`` for a
            path that names no such file and on a headless daemon.
        """
        path = self._resolve_tab_file(raw_path, work_dir, tab_id, True)
        if path is None or path.suffix.lower() not in _PREVIEW_SUFFIXES:
            return False
        return open_in_default_browser(path.as_uri(), once=False)

    def _open_file_with_default_app(self, raw_path: str, work_dir: str, tab_id: str) -> bool:
        """Open the file at *raw_path* with the application this machine opens its type with.

        The path is resolved exactly like :meth:`_handle_open_file`
        resolves it and must name an existing regular file; a program
        is never started
        (:func:`~kiss.core.browser_handoff.open_with_default_app`).
        Blocks while the opener starts, so it runs off the event loop.

        Args:
            raw_path: The path as the page holds it.
            work_dir: The folder a relative path resolves in.
            tab_id: The tab whose pending worktree is tried too.

        Returns:
            Whether an application was started on the file: ``False``
            for a path that names no file, for a program, and on a
            headless daemon.
        """
        path = self._resolve_tab_file(raw_path, work_dir, tab_id, True)
        return path is not None and open_with_default_app(path)

    async def _handle_stage_html_view(self, cmd: dict[str, Any]) -> None:
        """Keep the HTML document a ``stageHtmlView`` carries for its browser tab.

        Handles the ``stageHtmlView`` command ``media/main.js`` sends
        for the "Open in Browser" button of an HTML content tab: the
        page opens ``/view/<token>/<name>`` in a new tab at the same
        moment, which :meth:`_html_view_response` answers with the
        document.  A ``token`` that does not match
        :data:`~kiss.server.html_views.TOKEN_RE` or an ``html`` that is
        not text is ignored, and there is no reply: the browser tab
        shows the outcome.  The document is kept as its sender's
        (:func:`_sender_stamps`), for as long as the daemon works for
        that sender (:meth:`HtmlViews.stage
        <kiss.server.html_views.HtmlViews.stage>`).

        Args:
            cmd: The parsed ``stageHtmlView`` command (``token``,
                ``html``; its ``name`` only labels the tab's address).
        """
        document = cmd.get("html")
        if isinstance(document, str):
            await self._html_views.stage(
                self._cmd_str(cmd, "token"), document, _sender_stamps(cmd),
                self._agent_server._removed_user_refusal,
            )

    async def _handle_share_chat(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None:
        """Save a chat transcript as a standalone HTML page and reply.

        Handles the ``shareChat`` command sent by ``media/main.js``
        when the user clicks the share button next to the mic button:
        the page serialized the highlighted tab's task panel
        and every event panel of its transcript, and this handler
        wraps them into a self-contained page
        (:func:`_build_share_page`) written to
        ``<workDir>/reports/chat-<title-slug>-<chatId>.html`` (see
        :func:`_share_page_filename`).  The reply is a single
        ``share_done`` JSON object sent directly to the requesting
        *endpoint* — never broadcast — with the shape::

            {"type": "share_done", "tabId": <echo>, "token": <echo>,
             "ok": true, "path": <abs path of the written page>}  # success
            {"type": "share_done", "tabId": <echo>, "token": <echo>,
             "ok": false, "error": <message>}                     # failure

        ``token`` is the page's own name for the export that sent the
        command: by it the page tells this reply from the late one of
        an export it gave up on.

        The chat id is sanitized to a filename-safe token; the target
        directory is created when missing.  ``workDir`` falls back to
        the daemon work dir exactly like :meth:`_handle_open_file`.

        Args:
            cmd: The parsed ``shareChat`` command (``chatId``,
                ``html``, optional ``title``, ``workDir``, ``tabId``,
                ``token``).
            endpoint: The requesting connection (local or remote).
        """
        tab_id = self._cmd_str(cmd, "tabId")
        token = self._cmd_str(cmd, "token")
        chat_id = self._cmd_str(cmd, "chatId")
        body_html = self._cmd_str(cmd, "html")
        title = self._cmd_str(cmd, "title")
        work_dir = self._cmd_work_dir(cmd)
        from kiss.server.fs_actions import MUTATION_LOCK

        def _write_page() -> dict[str, Any]:
            reply: dict[str, Any] = {
                "type": "share_done",
                "tabId": tab_id,
                "token": token,
                "ok": False,
            }
            if not chat_id.strip():
                reply["error"] = "Missing chat id"
                return reply
            if not body_html.strip():
                reply["error"] = "Nothing to share: the chat is empty"
                return reply
            try:
                # JSON may legally carry a lone surrogate (a title the
                # page clipped mid-emoji by UTF-16 units), which has no
                # UTF-8 form: replaced ("?") rather than raised past
                # the reply, which left the share button waiting.
                page = (
                    _build_share_page(title, body_html)
                    .encode("utf-8", "replace").decode("utf-8")
                )
                out_path = (
                    Path(work_dir).expanduser()
                    / "reports"
                    / _share_page_filename(title, chat_id)
                )
                # Atomic: a reader with the previous share of this chat
                # open, or a concurrent share of the same chat from
                # another client, must never observe a torn page.  A
                # guest's page goes into a folder the guest may write,
                # through a descriptor of the folder itself: a program
                # of the guest could turn ``reports`` into a link to a
                # folder of the owner between a check and a write by path.
                # Under the Explorer's lock: an editor's save of the
                # page that passed its version check writes first.
                with MUTATION_LOCK:
                    guest.write_text(out_path, page, work_dir)
                reply["ok"] = True
                reply["path"] = str(out_path)
            except guest.Refused as exc:
                # A guest of the machine whose files were locked or
                # closed since the command was let in, or outside the
                # folders they may write: the sentence as it is.
                reply["error"] = str(exc)
            except Exception as exc:
                reply["error"] = f"Failed to write the chat page: {exc}"
            return reply

        reply = await asyncio.to_thread(_write_page)
        await self._reply_direct(endpoint, reply, "shareChat")

    async def _handle_share_chat_tasks(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None:
        """Send a chat's every persisted task transcript for a share.

        Handles the ``shareChatTasks`` command sent by
        ``media/main.js`` when the user clicks the share button: the
        page needs the transcripts of ALL of the chat's tasks —
        after a reload its DOM holds only the one task the
        session replay repainted — so this returns every non-sub-agent
        ``task_history`` row of the chat, oldest first, straight from
        the history database
        (:func:`~kiss.agents.sorcar.persistence._load_all_chat_events_by_chat_id`).
        The reply is a single ``share_tasks`` JSON object sent
        directly to the requesting *endpoint* — never broadcast —
        with the shape::

            {"type": "share_tasks", "tabId": <echo>, "chatId": <echo>,
             "token": <echo>,
             "tasks": [{"task": <str>, "task_id": <str>,
                        "events": [<event>, ...],
                        "metrics": {"tokens", "cost", "steps",
                                    "start_ts", "end_ts"} | None,
                        "subagents": [{"task": <str>, "task_id": <str>,
                                       "parent_task_id": <str>,
                                       "events": [...],
                                       "metrics": ...}, ...]}, ...],
             "truncated": <bool>}

        ``token`` is the page's own name for the click that sent the
        command: by it the page tells this reply from the late one of an
        earlier click on the same tab and chat.

        ``metrics`` (:func:`~kiss.server.json_printer.task_metrics_from_session`)
        feeds the Tokens / Cost / Steps / Time rows of the saved page's
        per-task info block.

        Each task's ``subagents`` list carries the transcripts of
        every sub-agent the task fanned out (recursively, parents
        before children — see :func:`_share_subagent_entries`), so the
        shared page can open and close them as tabs exactly like the
        live chat page does.

        An optional ``taskId`` narrows the reply to that ONE task (and
        its sub-agents): a sub-agent tab's share takes this path — its
        row is deliberately absent from the chat's task list, but its
        own fan-outs must still reach its shared page.

        A frame is capped at ``_MAX_LINE_BYTES`` and the connection
        dropped on overflow, so when the tasks do not fit
        ``_SHARE_TASKS_MAX_REPLY_BYTES`` the
        OLDEST ones are left out and ``truncated`` is set — the newest
        transcripts are the ones the export cannot redraw from its own
        DOM.  An unknown or empty chat id yields an empty task list:
        the page then exports just what is on screen.  A history
        database failure yields an ``error`` string in the reply, so
        the share click never silently stalls.

        The sender gets the tasks they may read: all of a chat that is
        theirs or shared with them, else the tasks of it that were
        shared with them one by one (``ServerApi.dispatch`` refused a
        chat, or a ``taskId``, they may read nothing of).  The byte
        budget is spent on those tasks alone.

        Args:
            cmd: The parsed ``shareChatTasks`` command (``chatId``,
                optional ``tabId``, optional ``taskId``, optional
                ``token``).
            endpoint: The requesting connection (local or remote).
        """
        tab_id = self._cmd_str(cmd, "tabId")[:_SHARE_TASKS_MAX_ID_CHARS]
        chat_id = self._cmd_str(cmd, "chatId")[:_SHARE_TASKS_MAX_ID_CHARS]
        task_id_filter = self._cmd_str(cmd, "taskId")[
            :_SHARE_TASKS_MAX_ID_CHARS
        ]
        peek = self._printer.peek_recording_for_task
        reply: dict[str, Any] = {
            "type": "share_tasks",
            "tabId": tab_id,
            "chatId": chat_id,
            "token": self._cmd_str(cmd, "token")[:_SHARE_TASKS_MAX_ID_CHARS],
            "tasks": [],
            "truncated": False,
        }
        viewer = self._agent_server._sender(cmd).viewer
        reader = self._reader(cmd)

        def _load_tasks() -> tuple[list[dict[str, Any]], bool]:
            if task_id_filter.strip():
                row = _load_chat_events_by_task_id(task_id_filter)
                rows = [row] if row else []
                truncated = False
            else:
                # The rows are asked for the tasks the sender may read
                # (of a chat of which single tasks were shared with
                # them, those alone): a task that is not theirs takes
                # nothing of the reply's bytes.
                rows, truncated = _load_all_chat_events_by_chat_id(
                    chat_id, _SHARE_TASKS_MAX_REPLY_BYTES, access.visible_tasks_sql(viewer),
                )
            # The sub-agent transcripts ride along inside their task's
            # entry, so they share the task's byte budget: the walk
            # below re-charges each entry (task + sub-agents) newest
            # first and drops the OLDEST entries that no longer fit —
            # the same truncation rule the row loader applies.
            entries: list[dict[str, Any]] = []
            budget = _SHARE_TASKS_MAX_REPLY_BYTES
            for row in reversed(rows):
                task_id = str(row.get("task_id") or "")
                # A message in a transcript names who typed it to who
                # sees that user (``shown_to``), as a replay does.
                entry = shown_to(reader, {
                    "task": row.get("task", ""),
                    "task_id": task_id,
                    # The settings event lets the export's synthesized
                    # task panels carry the same settings info the live
                    # panel shows (see shareTaskPanel in media/main.js).
                    # While the task runs its row is behind it (the
                    # events table is written asynchronously): the
                    # printer's live recording is its transcript, as it
                    # is of a sub-agent (_share_subagent_entries).  The
                    # page fills from these events what its screen has
                    # not loaded of the task.
                    "events": with_synthesized_events(
                        peek(task_id)
                        or cast("list[dict[str, Any]]", row.get("events") or []),
                        row,
                    ),
                    # The row's tokens / cost / steps / start and end
                    # times: the Tokens, Cost, Steps and Time rows of
                    # the saved page's task info (taskPanelInfoHTML).
                    "metrics": task_metrics_from_session(row),
                })
                budget -= len(json.dumps(entry))  # ASCII: length == byte size
                if budget < 0:
                    truncated = True
                    break
                # Every sub-agent the task fanned out (recursively):
                # the export renders them into the shared page's
                # sub-agent tabs (see media/share.js).  The loader is
                # handed the budget LEFT, so an oversized subtree stops
                # loading at the first transcript that cannot ship.
                subs, sub_bytes, overflowed = _share_subagent_entries(
                    task_id, budget, peek,
                )
                if overflowed:
                    truncated = True
                    break
                budget -= sub_bytes
                entry["subagents"] = [shown_to(reader, sub) for sub in subs]
                entries.append(entry)
            entries.reverse()
            return entries, truncated

        if chat_id.strip():
            # One error boundary for the task rows and the sub-agent
            # walk alike: both read the history database.
            try:
                reply["tasks"], reply["truncated"] = await asyncio.to_thread(_load_tasks)
            except Exception as exc:
                logger.warning("shareChatTasks: load failed", exc_info=True)
                reply["error"] = f"Failed to load the chat history: {exc}"
        await self._reply_direct(endpoint, reply, "shareChatTasks")

    async def _handle_check_paths(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None:
        """Tell a client which candidate file paths exist.

        Handles the ``checkPaths`` command sent by ``media/main.js``
        after it linkifies file-path-looking strings in event panel
        contents: a path is rendered as a
        clickable link ONLY when this check confirms it names an
        existing regular file or directory, i.e. that a subsequent
        ``openFile`` click would actually open something.
        Paths are resolved exactly like :meth:`_handle_open_file`
        resolves them (``~`` expansion, then relative to the command's
        ``workDir``, then the tab's pending worktree).  The reply is
        sent directly to the requesting *endpoint* — never broadcast —
        with the shape::

            {"type": "pathsExist", "results": {<path>: <bool>, ...},
             "workDir": <echo of cmd workDir>,
             "tabId": <echo of cmd tabId>}

        For a guest of the machine a path outside the folders they may
        read is answered ``false`` like one that names nothing: it
        becomes no link, and the answer does not tell whether anything
        is there.

        Args:
            cmd: The parsed ``checkPaths`` command (``paths``, optional
                ``workDir``, ``tabId``).
            endpoint: The requesting connection.
        """
        raw_paths = cmd.get("paths")
        if not isinstance(raw_paths, list):
            raw_paths = []
        # The reply's workDir is a correlation key: main.js stamps each
        # candidate with the workDir it sent (data-path-wd) and only
        # applies a reply whose workDir matches.  Echo what the CLIENT
        # sent, or a tab that sent "" would never see its links promoted.
        raw_work_dir = self._cmd_str(cmd, "workDir")
        work_dir = self._file_cmd_root(cmd)
        tab_id = self._cmd_str(cmd, "tabId")

        def _check_paths() -> dict[str, bool]:
            results: dict[str, bool] = {}
            for raw_path in raw_paths:
                if not isinstance(raw_path, str) or not raw_path:
                    continue
                try:
                    found = self._resolve_tab_file(raw_path, work_dir, tab_id)
                    if found is not None and self._nonlocal_file_error(cmd, str(found)):
                        found = None
                except guest.Refused:
                    found = None
                results[raw_path] = found is not None
            return results

        results = await asyncio.to_thread(_check_paths)
        reply = {
            "type": "pathsExist",
            "results": results,
            "workDir": raw_work_dir,
            "tabId": tab_id,
        }
        await self._reply_direct(endpoint, reply, "checkPaths")

    async def _handle_get_replay_image(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None:
        """Serve a picture a replayed transcript left out.

        A replay sends each picture embedded in a ``tool_result`` as a
        ``lazy: {taskId, index}`` handle instead of its base64 bytes
        (:func:`kiss.server.server._lazy_replay_images`); ``media/main.js``
        sends ``getReplayImage`` with that handle when the picture
        comes into view.  The reply goes to the requesting *endpoint*
        only, with the shape::

            {"type": "replayImage", "taskId": ..., "index": ...,
             "token": <echo>, "mime": ..., "b64": ...}

        or, when the task or the picture is unknown or the transcript
        cannot be read, the same without ``mime``/``b64`` and with an
        ``error`` (the page then shows the picture as missing; with no
        answer it would show it as loading for good).

        Args:
            cmd: The parsed ``getReplayImage`` command (``taskId``,
                ``index``, optional ``token``).
            endpoint: The requesting connection.
        """
        task_id = self._cmd_str(cmd, "taskId")
        index = cmd.get("index")
        if isinstance(index, bool) or not isinstance(index, int):
            index = -1
        reply: dict[str, Any] = {
            "type": "replayImage", "taskId": task_id, "index": index,
            "token": self._cmd_str(cmd, "token"),
        }
        try:
            image = await asyncio.to_thread(self._agent_server.replay_image, task_id, index)
        except Exception as exc:
            logger.warning("getReplayImage: load failed", exc_info=True)
            reply["error"] = f"Failed to load the picture: {exc}"
        else:
            if image is None:
                reply["error"] = "no such picture"
            else:
                reply["mime"] = str(image.get("mime") or "image/png")
                reply["b64"] = image["b64"]
        await self._reply_direct(endpoint, reply, "getReplayImage")

    async def _handle_get_task_events(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None:
        """Serve a piece of a lazily loaded transcript.

        A lazy replay leaves out the panels the page shows folded
        (:mod:`kiss.server.lazy_replay`); ``media/main.js`` sends
        ``getTaskEvents`` with the handle of the panel the reader
        opens: its ``taskId``, for the panels a ``summary`` call
        folded its ``seg`` (none for a finished task's Trajectory
        panel) and, when the handle has one, its ``upto`` (the
        transcript as it was when the handle was made).  The reply
        goes to the requesting *endpoint* only, with the shape::

            {"type": "taskEventsPiece", "taskId": ..., "seg": ...,
             "token": <echo>, "events": [...]}

        or, when the transcript cannot be read, the same without
        ``events`` and with an ``error`` (the page then lets the
        reader try again; with no answer the panel would show as
        loading for good).

        Args:
            cmd: The parsed ``getTaskEvents`` command (``taskId``,
                optional ``seg``, ``upto`` and ``token``).
            endpoint: The requesting connection.
        """
        task_id = self._cmd_str(cmd, "taskId")
        seg = cmd.get("seg")
        if isinstance(seg, bool) or not isinstance(seg, int):
            seg = -1
        upto = cmd.get("upto")
        if isinstance(upto, bool) or not isinstance(upto, int):
            upto = None
        reply: dict[str, Any] = {
            "type": "taskEventsPiece", "taskId": task_id, "seg": seg,
            "token": self._cmd_str(cmd, "token"),
        }
        try:
            events = await asyncio.to_thread(
                self._agent_server.task_events_piece, task_id, seg, upto,
            )
            # A message in the piece names who typed it to who sees
            # that user, as in the replay that the piece was left out of.
            reply = await asyncio.to_thread(
                shown_to, self._reader(cmd), {**reply, "events": events},
            )
        except Exception as exc:
            logger.warning("getTaskEvents: load failed", exc_info=True)
            reply["error"] = f"Failed to load the events: {exc}"
        await self._reply_direct(endpoint, reply, "getTaskEvents")

    async def _handle_get_task_timeline(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None:
        """Serve the timeline of a task's sub-agents as an SVG chart.

        The Timeline line of compact mode (``media/main.js``) sends
        ``getTaskTimeline`` with the ``taskId`` of the task its tab
        runs when the reader opens the line, and again while it stays
        open.  The chart is the ``/timeline`` agent's, drawn with no
        model
        (:func:`kiss.agents.seas.timeline.timeline_sea.task_timeline`).
        The reply goes to the requesting *endpoint* only, with the
        shape::

            {"type": "taskTimeline", "taskId": ..., "token": <echo>,
             "svg": <the chart; "" when the task has no sub-agent>}

        or, when the history cannot be read, the same without ``svg``
        and with an ``error`` (the line then says so; with no answer
        it would show as loading until its next fetch).

        Args:
            cmd: The parsed ``getTaskTimeline`` command (``taskId``,
                optional ``token``).
            endpoint: The requesting connection.
        """
        from kiss.agents.seas.timeline.timeline_sea import task_timeline

        task_id = self._cmd_str(cmd, "taskId")
        reply: dict[str, Any] = {
            "type": "taskTimeline", "taskId": task_id, "token": self._cmd_str(cmd, "token"),
        }
        try:
            reply["svg"] = await asyncio.to_thread(task_timeline, task_id)
        except Exception as exc:
            logger.warning("getTaskTimeline: drawing failed", exc_info=True)
            reply["error"] = f"Failed to draw the timeline: {exc}"
        await self._reply_direct(endpoint, reply, "getTaskTimeline")

    async def _reply_direct(
        self, endpoint: Any, reply: dict[str, Any], what: str,
    ) -> None:
        """Send *reply* to *endpoint* only, logging (not raising) failures.

        Shared tail of the Explorer / Source Control handlers below
        and of the ``ready`` nudges: those replies go to the requesting
        connection alone, and a client that vanished mid-request must
        not surface an error.  A ``fileContent`` reply with more text
        than one frame carries goes out as several frames
        (:func:`_reply_frames`), and a long piece of a transcript (a
        ``taskEventsPiece``) in slices to a client that gathers them
        (:func:`~kiss.agents.sorcar.local_endpoint.frame_text`).  A
        sidebar panel's reply
        (:data:`URGENT_REPLY_TYPES`, the ``machines`` rows for one)
        goes ahead of the frames queued for the connection, as it does
        from :meth:`WebPrinter.broadcast`.
        """
        ahead = reply.get("type") in URGENT_REPLY_TYPES
        try:
            for frame in _reply_frames(reply):
                await self._printer._locked_send(
                    endpoint, local_endpoint.frame_text(frame), ahead,
                )
        except Exception:
            logger.debug("%s: failed to write reply", what, exc_info=True)

    async def _handle_list_dir(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None:
        """List a directory for the remote webapp's Explorer view.

        Handles the ``listDir`` command sent by ``media/main.js`` when
        the Explorer view opens (the workspace root) or the user expands
        a folder.  ``path`` is resolved like ``openFile`` resolves it
        (``~`` expansion, then relative to the command's ``workDir``,
        falling back to the daemon work dir); an empty ``path`` names
        the work dir itself.  ``sort`` names the order of the entries
        (:data:`kiss.server.explorer.DIR_SORT_ORDERS`; by name when
        absent or unknown).  The reply goes directly to the requesting
        *endpoint* — never broadcast — with the shape::

            {"type": "dirListing", "path": <abs dir>, "root": <work dir>,
             "tabId": <echo>, "token": <echo>,
             "entries": [{"name", "path", "isDir"}, ...],
             "truncated": <bool>}                 # on success
            {"type": "dirListing", "path": ..., "root": ..., "tabId": ...,
             "token": ..., "error": <message>}    # on failure

        Args:
            cmd: The parsed ``listDir`` command (optional ``path``,
                ``workDir``, ``tabId``, ``token``, ``sort``).
            endpoint: The requesting WSS connection.
        """
        from kiss.server.explorer import list_directory

        raw_path = self._cmd_str(cmd, "path")
        work_dir = self._file_cmd_root(cmd)
        tab_id = self._cmd_str(cmd, "tabId")
        token = self._cmd_str(cmd, "token")
        sort = self._cmd_str(cmd, "sort")

        def _list() -> dict[str, Any]:
            reply: dict[str, Any] = {
                "type": "dirListing",
                "path": raw_path or work_dir,
                "root": work_dir,
                "tabId": tab_id,
                "token": token,
            }
            try:
                path = self._resolve_tab_file(
                    raw_path or work_dir, work_dir, tab_id,
                )
                if path is None or not path.is_dir():
                    reply["error"] = (
                        f"Directory not found: {raw_path or work_dir}"
                    )
                    return reply
                refusal = self._nonlocal_file_error(cmd, str(path))
                if refusal:
                    reply["error"] = refusal
                    return reply
                reply["path"] = str(path)
                reply.update(list_directory(path, sort, work_dir))
            except guest.Refused as exc:
                reply["error"] = str(exc)
            except Exception as exc:
                # OSError (unreadable), ValueError (NUL in a name), or
                # anything else: the view must get a reply either way.
                reply["error"] = f"Failed to list {raw_path or work_dir}: {exc}"
            return reply

        reply = await asyncio.to_thread(_list)
        await self._reply_direct(endpoint, reply, "listDir")

    async def _git_reply(
        self,
        cmd: dict[str, Any],
        endpoint: Any,
        reply_type: str,
        provider: Callable[..., dict[str, Any]],
        *args: Any,
        **fields: Any,
    ) -> None:
        """Run a ``kiss.server.explorer`` git provider and reply to *endpoint*.

        The shared body of the Source Control handlers: every reply
        carries ``type``, the command's ``workDir`` (falling back to
        the daemon work dir), the echoed ``tabId`` / ``token`` and the
        handler's extra *fields*, then either the provider's result
        (data or ``{"error": ...}``) or an ``error`` when the work dir
        does not exist or the provider raised (a path with a NUL byte,
        a broken git install, ...), so the client's view never sits at
        "Loading..." for a command that was accepted.

        Args:
            cmd: The parsed client command.
            endpoint: The requesting WSS connection.
            reply_type: The reply's ``type`` field.
            provider: The git provider, called with the work dir
                and *args* on a worker thread (where the work-dir
                existence check runs too, see :func:`_git_provider_result`).
            *args: Extra positional arguments for *provider*.
            **fields: Extra fields echoed in the reply.
        """
        work_dir = self._cmd_work_dir(cmd)
        reply: dict[str, Any] = {
            "type": reply_type,
            "workDir": work_dir,
            "tabId": self._cmd_str(cmd, "tabId"),
            "token": self._cmd_str(cmd, "token"),
            **fields,
        }
        if cmd.get("authKind") == "loopback" and not cmd.get("localClient", True):
            roots = self._nonlocal_file_roots(cmd) or [
                os.path.realpath(self._agent_server.work_dir)
            ]
            if not any(self._inside(os.path.realpath(work_dir), r) for r in roots):
                reply["workDir"] = roots[0]
                reply["error"] = f"Not inside the workspace: {work_dir}"
                await self._reply_direct(endpoint, reply, reply_type)
                return
        try:
            reply.update(await asyncio.to_thread(_git_provider_result, provider, work_dir, *args))
        except guest.Refused as exc:
            reply["error"] = str(exc)
        except Exception as exc:
            reply["error"] = f"{type(exc).__name__}: {exc}"
        await self._reply_direct(endpoint, reply, reply_type)

    async def _handle_git_status(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None:
        """Report the working-tree changes for the Source Control view.

        Handles the ``gitStatus`` command sent by ``media/main.js`` when
        the Source Control view opens or refreshes.  The repository is
        the one containing the command's ``workDir`` (falling back to
        the daemon work dir).  The reply goes directly to the requesting
        *endpoint* with the shape::

            {"type": "gitStatus", "workDir": <work dir>, "tabId": <echo>,
             "token": <echo>, "taskWorktree": <dir or "">,
             "repo": <abs repo root>, "branch": <name>,
             "changes": [{"path", "absPath", "status", "group"}, ...]}
            {"type": "gitStatus", "workDir": ..., "tabId": ..., "token": ...,
             "error": <message>}                  # not a repo / git failed

        ``taskWorktree`` is the worktree the tab's task runs in (the
        directory recorded from its ``worktree_created``, see
        :meth:`WebPrinter.worktree_dir_for_tab`), ``""`` when the tab
        has none: the page's SOURCE CONTROL badge counts the changes
        of that worktree alone.  See
        :func:`kiss.server.explorer.git_status` for the row fields.

        Args:
            cmd: The parsed ``gitStatus`` command (optional ``workDir``,
                ``tabId``, ``token``).
            endpoint: The requesting WSS connection.
        """
        from kiss.server.explorer import git_status

        task_worktree = self._printer.worktree_dir_for_tab(self._cmd_str(cmd, "tabId"))
        # The tab id is the page's word: a guest is told of a worktree
        # they may read, never of the one another user's tab works in.
        if task_worktree and guest.readable(task_worktree, self._cmd_work_dir(cmd)):
            task_worktree = ""
        await self._git_reply(
            cmd, endpoint, "gitStatus", git_status, taskWorktree=task_worktree,
        )

    async def _handle_git_log(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None:
        """Report the recent commits for the Source Control graph.

        Handles the ``gitLog`` command sent by ``media/main.js`` when the
        Source Control view opens or refreshes.  The repository is the
        one containing the command's ``workDir`` (falling back to the
        daemon work dir); ``limit`` caps the number of commits
        (default :data:`kiss.server.explorer.GIT_LOG_DEFAULT_LIMIT`).
        The reply goes directly to the requesting *endpoint* with the
        shape::

            {"type": "gitLog", "workDir": <work dir>, "tabId": <echo>,
             "token": <echo>, "repo": <abs repo root>, "head": <sha>,
             "commits": [{"sha", "shortSha", "parents", "author", "date",
                          "refs", "subject", "files"}, ...]}
            {"type": "gitLog", "workDir": ..., "tabId": ..., "token": ...,
             "error": <message>}                  # not a repo / git failed

        See :func:`kiss.server.explorer.git_log` for the row fields.

        Args:
            cmd: The parsed ``gitLog`` command (optional ``workDir``,
                ``tabId``, ``token``, ``limit``).
            endpoint: The requesting WSS connection.
        """
        from kiss.server.explorer import GIT_LOG_DEFAULT_LIMIT, git_log

        limit = cmd.get("limit")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            limit = GIT_LOG_DEFAULT_LIMIT
        await self._git_reply(cmd, endpoint, "gitLog", git_log, limit)

    async def _handle_git_show(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None:
        """Serve a commit's patch, a file at a commit, or a revision diff.

        Handles the ``gitShow`` command the remote Source Control graph
        sends for its commit context menu: "Open Changes" (the whole
        commit, or one file of it when ``path`` is given), "Open File"
        (``mode: "file"`` — the file's content at that commit),
        "Compare with..." (``base`` given — ``git diff base sha``) and a
        click on a file row (``mode: "diff"`` — both sides of that
        file's change, see :func:`kiss.server.explorer.git_file_diff`).
        The reply goes directly to the requesting *endpoint* with the
        shape::

            {"type": "gitShow", "workDir", "tabId", "token", "sha",
             "path", "base", "mode", "repo", "subject"?, "text",
             "truncated"}                          # on success
            {"type": "gitShow", ..., "mode": "diff", "original",
             "modified", "originalMissing", "modifiedMissing",
             "parent", "originalPath", "truncated"}
            {"type": "gitShow", ..., "error": <message>}

        Args:
            cmd: The parsed ``gitShow`` command (``sha``, optional
                ``path``, ``origPath``, ``base``, ``mode``, ``workDir``,
                ``tabId``, ``token``).
            endpoint: The requesting WSS connection.
        """
        from kiss.server.explorer import (
            git_compare,
            git_file_at,
            git_file_diff,
            git_show,
        )

        sha = self._cmd_str(cmd, "sha")
        path = self._cmd_str(cmd, "path")
        base = self._cmd_str(cmd, "base")
        mode = self._cmd_str(cmd, "mode") or "patch"
        provider: Callable[..., dict[str, Any]]
        args: tuple[str, ...]
        if base:
            provider, args = git_compare, (base, sha)
        elif mode == "diff":
            # Both sides of one file's change (``mode: "diff"``): the
            # commit against its parent, or the working tree against
            # HEAD when ``sha`` is empty; ``origPath`` is the name
            # before a rename.
            provider = git_file_diff
            args = (sha, path, self._cmd_str(cmd, "origPath"))
        elif mode == "file":
            provider, args = git_file_at, (sha, path)
        else:
            provider, args = git_show, (sha, path)
        await self._git_reply(
            cmd, endpoint, "gitShow", provider, *args,
            sha=sha, path=path, base=base, mode=mode,
        )

    async def _handle_git_action(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None:
        """Run a commit context-menu action (checkout, branch, tag, pick).

        Handles the ``gitAction`` command of the remote Source Control
        graph's context menu; see
        :func:`kiss.server.explorer.git_action` for what each action
        runs.  The reply goes directly to the requesting *endpoint*::

            {"type": "gitActionResult", "workDir", "tabId", "token",
             "action", "sha", "ok": true, "output": <git output>}
            {"type": "gitActionResult", ..., "error": <git's message>}

        Args:
            cmd: The parsed ``gitAction`` command (``action``, ``sha``,
                optional ``name``, ``message``, ``workDir``, ``tabId``,
                ``token``).
            endpoint: The requesting WSS connection.
        """
        from kiss.server.explorer import git_action

        action = self._cmd_str(cmd, "action")
        sha = self._cmd_str(cmd, "sha")
        await self._git_reply(
            cmd, endpoint, "gitActionResult", git_action,
            action, sha, self._cmd_str(cmd, "name"), self._cmd_str(cmd, "message"),
            action=action, sha=sha,
        )

    def _abs_cmd_path(self, raw: str, work_dir: str) -> str:
        """*raw* as an absolute LEXICAL path (``~`` expanded, relative to *work_dir*).

        Lexical: ``.`` / ``..`` segments are folded but no symlink is
        followed, so the path names the Explorer entry itself -- a
        symlink stays the symlink (Delete unlinks it rather than
        deleting its target; a dangling one can still be removed).  It
        also serves an entry that does not exist yet (a rename target),
        which :meth:`_resolve_tab_file` -- existing paths only -- cannot.
        """
        path = Path(_expand_user(raw))
        if not path.is_absolute() and work_dir:
            path = Path(work_dir) / path
        return os.path.normpath(str(path))

    @staticmethod
    def _inside(path: str, root: str) -> bool:
        """Whether the lexical *path* is *root* or below it."""
        root = os.path.normpath(root)
        try:
            return os.path.commonpath([path, root]) == root
        except ValueError:
            return False

    @classmethod
    def _confined(cls, path: str, root: str, follow: bool) -> bool:
        """Whether *path* belongs to the workspace *root* on disk as well.

        Lexical containment (:meth:`_inside`) is not enough: a folder
        symlink inside the workspace that points outside it makes
        ``root/portal/x`` a name for ``/elsewhere/x``.  So the REAL
        location must be under the real root too -- of the entry
        itself when *follow* (a folder to list, search or paste into, a
        file to read), of its parent folder otherwise (an entry that is
        acted on as itself: a symlink is deleted / renamed / copied as
        the link, wherever it points).
        """
        if not cls._inside(path, root):
            return False
        try:
            real_root = os.path.realpath(root)
            probe = path if follow else os.path.dirname(path)
            real = os.path.realpath(probe)
            return os.path.commonpath([real, real_root]) == real_root
        except (OSError, ValueError):
            return False

    async def _handle_fs_action(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None:
        """Run an Explorer context-menu file action.

        Handles the ``fsAction`` command the remote Explorer view sends
        for New File..., New Folder..., Rename..., Delete, Paste (copy
        / move), Find in Folder... and Compare Selected, and for each
        file of the viewer's computer dropped on one of its folders
        (``upload``: ``data`` is the file's bytes in base64, at most
        :data:`_UPLOAD_MAX_BYTES` of them once decoded); see
        :func:`kiss.server.fs_actions.fs_action`.  ``path`` (and
        ``dest`` for ``copy`` / ``move`` / ``compare``) must name
        existing entries; ``rename``'s ``dest`` is the new path.  Paths
        are taken lexically (a symlink is the entry, not its target)
        and must lie inside ``workDir`` -- the Explorer root the menu
        was opened in -- on disk as well as by name (see
        :meth:`_confined`).  The reply goes directly to the requesting
        *endpoint*::

            {"type": "fsResult", "tabId", "token", "action", "path",
             "ok": true, "path": <result path>, "text"?, ...}
            {"type": "fsResult", ..., "error": <message>, "exists"?: true}

        Args:
            cmd: The parsed ``fsAction`` command (``action``, ``path``,
                optional ``dest``, ``name``, ``query``, ``overwrite``,
                ``data``, ``workDir``, ``tabId``, ``token``).
            endpoint: The requesting WSS connection.
        """
        from kiss.server.fs_actions import FS_ACTIONS, fs_action

        work_dir = self._file_cmd_root(cmd)
        tab_id = self._cmd_str(cmd, "tabId")
        action = self._cmd_str(cmd, "action")
        raw_path = self._cmd_str(cmd, "path")
        raw_dest = self._cmd_str(cmd, "dest")
        reply: dict[str, Any] = {
            "type": "fsResult",
            "workDir": work_dir,
            "tabId": tab_id,
            "token": self._cmd_str(cmd, "token"),
            "action": action,
            "path": raw_path,
        }

        def _run() -> dict[str, Any]:
            if action not in FS_ACTIONS:
                return {"error": f"Unknown file action: {action}"}
            if not raw_path:
                return {"error": "No path given"}
            try:
                # Lexical paths: the Explorer names entries, and a
                # symlink entry must be acted on as the link, never
                # as its target (see _abs_cmd_path).  Every path an
                # action touches must lie under the Explorer's root:
                # the menu edits the workspace on screen, not the host.
                # By name first: nothing outside the root is looked at,
                # so no answer tells what exists elsewhere on the machine.
                path = self._abs_cmd_path(raw_path, work_dir)
                if not self._inside(path, work_dir):
                    return {"error": f"Not inside the workspace: {raw_path}"}
                if not os.path.lexists(path):
                    return {"error": f"Not found: {raw_path}"}
                # The entry is acted on as itself (delete / rename /
                # copy / move); a folder is entered (new entry, search)
                # and a compared file is read.
                acts_on_entry = action in ("delete", "rename", "copy", "move")
                if not self._confined(path, work_dir, follow=not acts_on_entry):
                    return {"error": f"Not inside the workspace: {raw_path}"}
                dest = raw_dest
                if action in ("copy", "move", "compare", "rename"):
                    if not raw_dest:
                        return {"error": "No destination given"}
                    dest = self._abs_cmd_path(raw_dest, work_dir)
                    if not self._inside(dest, work_dir):
                        return {"error": f"Not inside the workspace: {raw_dest}"}
                    if action != "rename" and not os.path.lexists(dest):
                        return {"error": f"Not found: {raw_dest}"}
                    # A paste destination folder is entered, a compared
                    # file read; a rename target is a new sibling name.
                    if not self._confined(dest, work_dir, follow=action != "rename"):
                        return {
                            "error": f"Not inside the workspace: {raw_dest}",
                        }
                if not cmd.get("localClient", True) and self._local_endpoint_file:
                    ep_real = os.path.realpath(str(self._local_endpoint_file))
                    probes = [os.path.realpath(path)]
                    if dest:
                        probes.append(os.path.realpath(dest))
                    name = self._cmd_str(cmd, "name")
                    if name and action in ("newFile", "upload"):
                        probes.append(os.path.realpath(os.path.join(path, name)))
                    if ep_real in probes:
                        return {"error": "The daemon's local endpoint file is private."}
                if not cmd.get("localClient", True) and action not in ("findInFolder", "compare"):
                    name = self._cmd_str(cmd, "name")
                    targets = [path]
                    if dest:
                        targets.append(dest)
                    if name:
                        targets.append(os.path.join(path, name))
                    for target in targets:
                        if (
                            ".git" in Path(target).parts
                            or ".git" in Path(os.path.normpath(target)).parts
                            or ".git" in Path(os.path.realpath(target)).parts
                        ):
                            return {"error": "Git metadata folders cannot be changed from here."}
                data = b""
                if action == "upload":
                    raw_data = cmd.get("data")
                    try:
                        if not isinstance(raw_data, str):
                            raise ValueError("no text")
                        # Strict: a character outside the alphabet is a damaged
                        # file, not one to write with the bytes it leaves.
                        data = base64.b64decode(raw_data, validate=True)
                    except ValueError:  # binascii.Error, or a character beyond ASCII
                        return {"error": "upload failed: the data is not base64"}
                    if len(data) > _UPLOAD_MAX_BYTES:
                        limit = _UPLOAD_MAX_BYTES // (1024 * 1024)
                        return {
                            "error": f"File too large to upload: {self._cmd_str(cmd, 'name')}"
                            f" (the limit is {limit} MB)",
                        }
                # The checks above and the action are two steps: the
                # action is given the workspace too, so a folder an
                # external writer swaps for a link in between is
                # refused there instead of followed out of it.
                result = fs_action(
                    action,
                    path,
                    dest=dest,
                    name=self._cmd_str(cmd, "name"),
                    query=self._cmd_str(cmd, "query"),
                    overwrite=cmd.get("overwrite") is True,
                    root=work_dir,
                    data=data,
                )
                result.setdefault("path", path)
                return result
            except guest.Refused as exc:
                return {"error": str(exc)}
            except Exception as exc:
                return {"error": f"{action} failed: {exc}"}

        reply.update(await asyncio.to_thread(_run))
        await self._reply_direct(endpoint, reply, "fsAction")

    def _tab_task_state(self, tab_id: str) -> Any:
        """Return the agent state of the task *tab_id* is running or viewing.

        The tab that launched a task owns its agent state
        (:func:`agent_state.find_by_tab`); a tab that merely views the
        task — the same chat open in another client — is only
        subscribed to its event stream (:meth:`JsonPrinter.tasks_for_tab`),
        so both lookups are combined.  A tab can be attached to more
        than one state at once (its own finished task's state lingers
        while its worktree is pending; a finished task's subscriber set
        lingers a few minutes), so a state whose task is active wins;
        otherwise the tab's own state, then the first subscribed one.

        Args:
            tab_id: The requesting client's tab id.

        Returns:
            The task's :class:`~kiss.server.agent_state.AgentState`, or
            ``None`` when the tab is attached to no task.
        """
        states: list[agent_state.AgentState] = []
        own = agent_state.find_by_tab(tab_id)
        if own is not None:
            states.append(own)
        for key in self._printer.tasks_for_tab(tab_id):
            state = agent_state.get(key)
            if state is not None and state not in states:
                states.append(state)
        for state in states:
            if state.is_task_active:
                return state
        return states[0] if states else None

    async def _handle_get_task_update(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None:
        """Send a client the task update for the task its tab shows.

        Handles the ``getTaskUpdate`` command polled by ``media/main.js``
        for the top of the chat's Task Info line, which shows
        the :mod:`~kiss.agents.seas.eta.eta_sea` agent's short answer
        to what the task RUNNING in the tab (:meth:`_tab_task_state`)
        has done so far, never a file the task left on disk.
        :class:`~kiss.server.task_update.TaskUpdateRunner` owns the updates: this poll makes it
        run the agent when the tab's task has no update yet (so from
        the task's start), when the update is no longer fresh
        (:attr:`~kiss.server.task_update.TaskUpdate.due_at`: as old as
        the task was when it was asked for, and
        :data:`~kiss.server.task_update.UPDATE_INTERVAL_S` old at most,
        :data:`~kiss.server.task_update.VISIBLE_UPDATE_INTERVAL_S`
        while a page has the task's chat on its screen), or when
        the poll carries ``refresh: true`` (the panel's refresh button,
        or the user putting the chat on screen in the place of another);
        the reply reflects the state right after that decision, so a
        poll that starts a run answers ``running: true`` at once and
        the answer itself arrives with a later poll, while a poll that
        finds the update the daemon's own sweep had run
        (:meth:`_sweep_task_estimates`) carries the answer at once.

        The reply is sent directly to the requesting *endpoint* — never
        broadcast — with the shape::

            {"type": "taskUpdate", "exists": <bool>, "sig": <str>,
             "content": <html>, "error": <str>, "running": <bool>,
             "cost": <usd>, "updatedAt": <epoch ms>,
             "dueAt": <epoch ms>,                # next unforced run
             "etaAt": <epoch ms>,                # estimated finish
             "etaLowAt": <epoch ms>, "etaHighAt": <epoch ms>,
             "etaAskedAt": <epoch ms>,           # they count from it
             "unchanged": true,                  # sig == cmd knownSig
             "tabId": <echo of cmd tabId>, "taskId": <task id>,
             "token": <echo of cmd token>}

        ``token`` is an opaque client request tag the page matches
        replies by.  ``sig`` fingerprints the update state; a poll whose
        ``knownSig`` matches it is answered with ``unchanged: true`` and
        no ``content``.  ``etaAt`` is when the update agent expects the
        task to finish and ``etaLowAt``..``etaHighAt`` the range it may
        fall in, as of ``etaAskedAt`` (the panel ages them from there
        while the task keeps running); all four are 0 when there is no
        estimate.  A task
        whose history row is not allocated yet, from its submit on
        (its worker thread is installed and still sets the run up), is
        answered as one whose first update is running, with no ``taskId``
        (:func:`~kiss.server.task_update.starting_update`): the first
        poll after the allocation runs that update.  So is a prompt
        between two of its ``<task>`` blocks: the block the run names
        is finished (its row has an end) and gets no further update.
        Nothing is prepared or run for a run that is over (its
        follow-up queue is closed): a poll is answered with the update
        its task has, if any
        (:meth:`~kiss.server.task_update.TaskUpdateRunner.kept`).  A
        tab attached to no running task, to a run that is over and has
        no update (it ended without a row, was never asked for one, or
        has lowered its active flag), or to a side channel
        (:func:`~kiss.server.task_update.is_side_channel`), replies
        ``exists: false`` with empty content
        and no estimate — the client renders that as an empty subpanel
        rather than an error.  So does the tab of somebody who may not
        read the task; ``refresh`` and ``visible: true`` count for those
        who may send the task a message (its own user, or ``full`` on it).

        ``visible`` is the page's word about its screen, for a task
        that runs and has its row
        (:meth:`~kiss.server.task_update.TaskUpdateRunner.seen`):
        ``true`` says that the tab's chat is on it, which the page
        repeats every minute, and the poll that carries it runs an
        update that is due by the shorter interval; ``false`` says
        that the chat has left it, which runs nothing, with a
        ``refresh`` or without, and is answered with the update the
        task has and the interval that holds without that page.  So is
        the ``true`` of somebody who may read the task and send it no
        message: each update is a call of the model that the task's
        user pays, so their word is not kept.  The word is kept under
        the connection it came in on and, where a daemon forwards the
        words of its pages over one link, under the page it names
        (``viewer``, of which :data:`_VIEWER_NAME_CHARS` characters
        count): a page ends no word but its own.

        Args:
            cmd: The parsed ``getTaskUpdate`` command (``tabId``,
                optional ``knownSig``, ``token``, ``refresh``,
                ``visible``, ``viewer``).
            endpoint: The requesting WSS connection.
        """
        from kiss.agents.sorcar.sorcar_agent import _persisted_task_id

        tab_id = self._cmd_str(cmd, "tabId")
        known_sig = self._cmd_str(cmd, "knownSig")
        token = self._cmd_str(cmd, "token")
        force = bool(cmd.get("refresh"))
        visible = cmd.get("visible")
        reply: dict[str, Any] = {
            "type": "taskUpdate",
            "tabId": tab_id,
            "token": token,
            "taskId": "",
            "exists": False,
            "sig": "",
            "content": "",
            "etaAt": 0,
            "etaLowAt": 0,
            "etaHighAt": 0,
            "etaAskedAt": 0,
        }
        state = self._tab_task_state(tab_id) if tab_id else None
        agent = state.agent if state is not None else None
        task_id = _persisted_task_id(agent) if agent is not None else ""
        agent_server = self._agent_server
        if (
            state is not None
            # A run counts from its submit on: the page asks when the run is
            # announced, which is before the worker has set the run up and
            # raised ``is_task_active``.
            and state.running()
            # An update's own run is no task to ask an update of.
            and not is_side_channel(agent)
            # Somebody who may not read the task learns nothing of it.
            and await asyncio.to_thread(agent_server._may_follow, tab_id, state)
        ):
            # The run names its task once it is active and has its history
            # row: the state is keyed by the persisted task id only then
            # (``agent_task_allocated`` re-keys it); until then a reused
            # tab's agent still reports the PREVIOUS task's id, which must
            # not be shown or re-run as this task's.
            named = state.is_task_active and bool(task_id) and state.task_id == task_id
            update: TaskUpdate | None
            if state.followup_queue_closed:
                # The run is over: nothing is prepared or run for it any
                # more.  The panel is told the update its task has, if
                # any; a run that ended without a row has none.
                update = (
                    await asyncio.to_thread(agent_server.task_updates.kept, task_id)
                    if named else None
                )
            elif named and not await asyncio.to_thread(task_end_ms, task_id):
                # The update is part of the task: its agent runs for the
                # user the task runs for (a guest's in that guest's
                # context, whoever asks), and only who may send the task
                # a message has it run ahead of its time or written more
                # often.  The refresh of anybody else is dropped, and
                # their word that the chat is on a screen is taken for
                # the word that it is on none of theirs.
                if force or visible is True:
                    refused = await asyncio.to_thread(
                        agent_server._drive_refusal, agent_server._sender(cmd), tab_id, state,
                    )
                    force = force and not refused
                    if refused and visible is True:
                        visible = False
                if isinstance(visible, bool):
                    page = self._cmd_str(cmd, "viewer")[:_VIEWER_NAME_CHARS]
                    viewer = f"{self._cmd_str(cmd, 'connId')}/{page}"
                    await asyncio.to_thread(
                        agent_server.task_updates.seen, task_id, viewer, visible,
                    )
                # Nothing is run for the word that the chat has left the
                # sender's screen.
                update = await asyncio.to_thread(
                    self._poll_task_update, state.tab_id, task_id, agent, force,
                    visible is not False,
                )
            else:
                # The task has no row yet, or the row named is finished: a
                # ``<task>`` block of a prompt that goes on, which the state
                # and the agent name until the next block has allocated its
                # own.  The first update is being prepared, for no task yet.
                update, task_id = starting_update(), ""
            if update is not None:
                reply["taskId"] = task_id
                reply.update(update.payload())
                if known_sig and known_sig == update.sig:
                    reply["unchanged"] = True
                    del reply["content"]
        await self._reply_direct(endpoint, reply, "getTaskUpdate")

    def _poll_task_update(
        self, tab_id: str, task_id: str, agent: Any, force: bool = False, start: bool = True,
    ) -> TaskUpdate:
        """Poll as the user running the task, whether or not a panel is open."""
        runner = self._agent_server._tab_viewer(tab_id)
        ctx = None if runner.owner else user_store.context(runner.user)
        with user_context.use(ctx):
            return self._agent_server.task_updates.poll(task_id, agent, force, start)

    async def _task_eta_sweep_loop(self) -> None:
        """Run :meth:`_sweep_task_estimates` every :data:`_TASK_ETA_SWEEP_S` seconds."""
        while True:
            await asyncio.sleep(_TASK_ETA_SWEEP_S)
            try:
                await asyncio.to_thread(self._sweep_task_estimates)
            except Exception:
                logger.warning("Task estimate sweep failed", exc_info=True)

    def _sweep_task_estimates(self) -> None:
        """Poll this server's top-level tasks. Only the shared runner starts due updates."""
        from kiss.agents.sorcar.sorcar_agent import _persisted_task_id

        for state in agent_state.snapshot():
            agent = state.agent
            if (
                state.admitted_by is not self._agent_server._admission
                or state.is_subagent
                or not state.is_task_active
                or state.followup_queue_closed
                or agent is None
                or is_side_channel(agent)
            ):
                continue
            # As in getTaskUpdate, a reused tab may still name its previous
            # task until the new one has a history row of its own.
            task_id = _persisted_task_id(agent)
            if not task_id or state.task_id != task_id or task_end_ms(task_id):
                continue
            self._poll_task_update(state.tab_id, task_id, agent)

    def _active_tabs_holding_runs(self, hold: object) -> list[str]:
        """Return the tasks in flight; with none, admit no new one for *hold* seconds.

        An installer stops or restarts this daemon right after an idle
        answer to its probe, and a task admitted in between was ended
        by that.  The idle verdict and the hold are one
        :data:`agent_state.STATE_LOCK` critical section, the lock
        ``_cmd_run`` admits a run under, as in
        :meth:`_arm_update_barrier_if_idle`.  The hold lapses by itself
        (after :data:`_MAX_RESTART_HOLD_S` at most), so a probe that no
        restart follows costs the user that wait and nothing else.

        Args:
            hold: The ``holdSeconds`` of the query; anything but a
                positive number asks for no hold.
        """
        seconds = hold if isinstance(hold, (int, float)) and not isinstance(hold, bool) else 0
        with agent_state.STATE_LOCK:
            active = _snapshot_active_tabs()
            if not active and seconds > 0:
                # Never ahead of a hold already armed (a "Reset Server"
                # under way): a short probe must not let a run in before
                # that restart.
                self._agent_server._restart_hold_until = max(
                    self._agent_server._restart_hold_until,
                    time.monotonic() + min(seconds, _MAX_RESTART_HOLD_S),
                )
            return active

    async def _handle_active_tasks_query(self, endpoint: Any, hold: object = None) -> None:
        """Report in-flight agent tasks back to a single client.

        Used by the installer (``scripts/check-kiss-web-active-tasks.py``)
        before it considers SIGTERMing the daemon: when any task is
        still active the restart is deferred so an in-progress agent
        run is not interrupted.

        The response is a single JSON object sent directly to the
        requesting *endpoint* — a :class:`ServerConnection`, via
        :meth:`_reply_direct` — i.e. not broadcast to other clients.
        It has the shape::

            {"type": "activeTasksResponse",
             "count": <int>,
             "tabs": ["<tabId>(task=<task_id>)", ...],
             "restartPendingFile": "<path>"}

        Inactive tabs are filtered out; ``tabs`` has the format emitted
        by the signal-handler log line above.  ``restartPendingFile``
        is where an installer that defers its restart records it, for
        :meth:`_deferred_restart_loop` to finish once the tasks are
        done; an installer that gets none from an older daemon tells
        the user to re-run it instead.

        ``tabs`` names the running tasks the asker may follow
        (``access.may_follow``): their own and those shared with them.
        For the owner and the programs of this machine ``count`` is
        every task that runs here, whoever it runs for, since a restart
        ends them all: a task of another user that was not shared with
        the owner is one more in ``count`` and has no entry in
        ``tabs`` (no tab, no task id).  With one user the two agree,
        and the answer is made here, without the history: only a
        machine that has or had guests, with a task in flight, asks
        which of them the owner may follow.  A guest's ``count`` is the
        length of the guest's ``tabs``, and a guest is told nothing
        about the machine's restart.

        Args:
            endpoint: The connection that asked.
            hold: The query's ``holdSeconds``: how long an idle daemon
                is to admit no new task, for the restart its asker is
                about to make (:meth:`_active_tabs_holding_runs`).  A
                guest's is ignored.
        """
        if user_context.current() is None:
            active_tabs = self._active_tabs_holding_runs(hold)
            count, pending = len(active_tabs), str(self._restart_pending_path())
            if active_tabs and access.viewer_of({}).others:
                followed = await asyncio.to_thread(self._agent_server._active_tabs)
                active_tabs = [tab for tab in active_tabs if tab in followed]
        else:
            active_tabs = await asyncio.to_thread(self._agent_server._active_tabs)
            count, pending = len(active_tabs), ""
        await self._reply_direct(endpoint, {
            "type": "activeTasksResponse",
            "count": count,
            "tabs": active_tabs,
            "restartPendingFile": pending,
        }, "activeTasksQuery")


    @property
    def _loopback_url(self) -> str:
        """The ``http://127.0.0.1:PORT`` URL for local-machine access.

        ``http://[::1]:PORT`` for a listener on the IPv6 loopback or
        wildcard address: asyncio binds an IPv6 socket IPv6-only, so
        ``127.0.0.1`` does not reach it.  Plain HTTP: loopback traffic
        never leaves the machine, so the browser needs no certificate
        trust (LAN and tunnel URLs stay ``https://``).
        """
        host = self.host
        ipv6_only = host == "::" or (":" in host and sorcar_api.is_loopback_ip(host))
        return f"http://{'[::1]' if ipv6_only else '127.0.0.1'}:{self.port}"

    @property
    def _serves_local_ca(self) -> bool:
        """True when the served certificate is signed by the auto-generated local CA."""
        return not self._ssl_certfile

    def _lan_urls(self) -> list[str]:
        """Return the ``https://<address>:PORT`` URLs LAN devices can dial.

        Returns ``[]`` when LAN clients cannot actually reach the
        webapp — the server is bound to a loopback-only host, or no
        ``remote_password`` is configured (``_process_request`` answers
        non-loopback peers 403 in that case) — so the UI never
        advertises a LAN URL that would be refused.  A listener on one
        address is reachable at that address alone; the IPv4 wildcard
        one at every LAN IP of the host; the IPv6 wildcard one (bound
        IPv6-only by asyncio) at none of them, the probe being IPv4.

        Uses only the cached :attr:`_last_ips` snapshot (seeded
        off-thread in :meth:`_bind_listeners` before the first URL-file
        write, refreshed by the watchdog), so callers on the event
        loop never block on the socket probes in
        :func:`_get_local_ips`.  Before that first probe completes —
        e.g. a client that connects during the listener/tunnel setup
        window and asks for welcome info — the snapshot is empty and no
        LAN URLs are advertised yet rather than probing on the loop.
        """
        host = self.host
        if host in ("localhost", "::") or sorcar_api.is_loopback_ip(host):
            return []
        if not self._stored_remote_password():
            return []
        if host in ("", "0.0.0.0"):
            return [f"https://{ip}:{self.port}" for ip in sorted(self._last_ips)]
        return [f"https://{f'[{host}]' if ':' in host else host}:{self.port}"]

    def _direct_url(self) -> str:
        """Return the ``https://<address>:PORT`` URL another machine's link dials without a tunnel.

        A listener on one address is dialled at that address (a
        loopback one: from this machine only); a wildcard one at the
        first LAN address of the host (the cached :attr:`_last_ips`,
        as :meth:`_lan_urls`), by the host's name while none is known.
        Unlike a LAN URL it is given whether or not a remote password
        is set: a link needs none.
        """
        host = self.host
        if host in ("", "0.0.0.0", "::"):
            host = min(self._last_ips, default=socket.gethostname())
        return f"https://{f'[{host}]' if ':' in host else host}:{self.port}"

    def _write_url_file_sync(self) -> None:
        """Write the URL file with local, loopback, LAN + tunnel URLs.

        Blocking (disk + possible LAN-IP probe); callers on the event
        loop must run it via an executor / ``asyncio.to_thread``.

        The tunnel URL is read from :attr:`_active_url` under
        :attr:`_url_file_lock`, not captured by the caller: the tunnel
        publication, the watchdog's LAN-IP republish and its
        missing-file repair all write from executor threads, and a
        snapshot taken when a write was *queued* could land after a
        newer publication's write and leave a dead tunnel URL on disk.
        Serialising the read with the write means the last write always
        reflects the newest state.  A tunnel that a Settings sheet
        asked to replace meanwhile is left out
        (:meth:`_advertised_tunnel_url`, asked last: the machine's own
        addresses take their time).

        Nothing is written once :meth:`stop_async` has begun (checked
        under the same lock): a republish still queued in the executor
        when the shutdown removed the file would otherwise recreate
        it, advertising the closed listener.  The write also holds the
        URL file's cross-process lock and records the file's stamp,
        the ownership witness :meth:`_remove_own_url_file` checks: a
        successor daemon that publishes its own file meanwhile must
        keep it.
        """
        with self._url_file_lock:
            if self._shutdown_initiated:
                return
            with exclusive_file_lock(_url_file_lock_path(self._url_file), timeout=5.0):
                lan_urls, direct_url = self._lan_urls(), self._direct_url()
                _save_url_file(
                    self._url_file, self._local_url, self._advertised_tunnel_url(),
                    self._loopback_url, lan_urls, self._serves_local_ca, direct_url,
                )
                self._url_file_stamp = file_stamp(self._url_file)

    def _remove_own_url_file(self) -> None:
        """Delete the URL file while it is still the one this server last wrote.

        The last step of :meth:`stop_async`, blocking (two lock waits,
        bounded): under :attr:`_url_file_lock`, so a republish admitted
        before the shutdown finishes its write first and is removed
        with the rest, and under the file's cross-process lock, so the
        stamp check and the unlink cannot interleave with a successor's
        publication.  A successor binds this server's port as soon as
        the listener closed, earlier in the shutdown, and publishes
        its own file; its stamp differs from the recorded one (an
        atomic replace moves the inode), so that file is left alone —
        the local endpoint's ``remove_endpoint_if_owned`` applied to
        the URL file.  A server that never wrote the file removes
        nothing.
        """
        with (
            self._url_file_lock,
            exclusive_file_lock(_url_file_lock_path(self._url_file), timeout=5.0),
        ):
            if self._url_file_stamp is not None and (
                file_stamp(self._url_file) == self._url_file_stamp
            ):
                _remove_url_file(self._url_file)

    def _write_url_file_logged(self) -> None:
        """Run :meth:`_write_url_file_sync`, logging any failure.

        Executor target for fire-and-forget URL-file re-writes whose
        exceptions would otherwise vanish with the unawaited future.
        """
        try:
            self._write_url_file_sync()
        except Exception:
            logger.warning("URL-file re-write failed", exc_info=True)

    def _republish_urls(self) -> None:
        """Re-write the URL file and re-broadcast ``remote_url``.

        Called on the event loop after the watchdog adopts a new
        LAN-IP baseline so the URL file's ``lan`` list and every open
        settings/welcome panel stop showing addresses the machine no
        longer holds.  The disk write runs in the default executor and
        the broadcast in a task (:meth:`_broadcast_remote_url` builds
        its message off-thread) to keep the loop responsive.
        """
        loop = asyncio.get_running_loop()
        loop.run_in_executor(None, self._write_url_file_logged)
        self._republish_task = loop.create_task(self._broadcast_remote_url(
            self._active_url or self._local_url,
        ))

    def _current_tunnel_url(self) -> str | None:
        """Return the active tunnel URL, or None when only the local URL is active."""
        if self._active_url and self._active_url != self._local_url:
            return self._active_url
        return None

    def _advertised_tunnel_url(self) -> str | None:
        """Return the tunnel URL that may be told: none once a switch to another tunnel is wanted.

        The tunnel in force is about to stop then.  A Settings sheet's
        request (:meth:`_switch_tunnel_from_thread`) arrives at any
        wait of a publication under way, so whatever tells the URL (the
        URL file, a ``remote_url`` event, the message board, a status)
        asks in the step in which it tells.  The request is read
        first: :meth:`_switch_tunnel` withdraws the URL before it
        clears the request.
        """
        return None if self._tunnel_switch_wanted else self._current_tunnel_url()

    def _webclip_url(self) -> str:
        """Return the URL a Home Screen web clip opens, ``''`` when no phone can reach the daemon.

        The tunnel URL when one is up and may be told
        (:meth:`_advertised_tunnel_url`: it reaches the phone anywhere),
        else the first LAN URL (same network only); never the local
        URL, which only this machine resolves.  The same preference
        as :func:`kiss.scripts.webclip.default_url` reading the URL
        file.  Blocking like :meth:`_lan_urls` (it reads the config
        file); callers on the event loop use ``asyncio.to_thread``.
        """
        return self._advertised_tunnel_url() or next(iter(self._lan_urls()), "")

    def _remote_url_message(self, url: str) -> dict[str, object]:
        """Build the ``remote_url`` event every connected client receives.

        Includes the ``ntfyUrl`` field only when both *url* is
        non-empty and an ntfy topic is configured, matching the
        contract pinned by the welcome-info and tunnel-restart tests:
        the topic's page is where a phone finds the address of
        ``cloudflared``'s quick tunnel, which changes with every start.
        The field is left out while the tunnel of another provider is
        up: its address stays the same, so the settings panel shows
        that address itself (the URLs it shows follow the tunneling
        mode).
        Always carries ``loopbackUrl`` (the ``http://127.0.0.1:PORT``
        address for the local machine) and ``lanUrls`` (the
        ``https://<lan-ip>:PORT`` addresses for other devices on the
        LAN) so the settings panel and the welcome page can show how
        to reach the webapp alongside the Cloudflare URL.  ``inDocker``
        says whether the daemon runs in a Docker container, where none
        of those URLs reaches it from outside (the container's ports
        are published by whoever ran it): the settings panel then shows
        no URL bars.

        Blocking (reads the stored ntfy topic and, via
        :meth:`_lan_urls`, the config file); callers on the event loop
        go through :meth:`_broadcast_remote_url`.

        Args:
            url: The active URL (``""`` when none is known).

        Returns:
            The event dict, ready for :meth:`WebPrinter.broadcast`.
        """
        stable_address = self._tunnel_backend is not None and url != self._local_url
        ntfy_url = _get_ntfy_url(self._ntfy_base_url) if url and not stable_address else ""
        msg: dict[str, object] = {
            "type": "remote_url",
            "url": url or "",
            "loopbackUrl": self._loopback_url,
            "lanUrls": self._lan_urls(),
            "localCa": self._serves_local_ca,
            "inDocker": in_docker(),
        }
        if ntfy_url:
            msg["ntfyUrl"] = ntfy_url
        return msg

    def _broadcast_remote_url(self, url: str) -> Coroutine[Any, Any, None]:
        """Publish a ``remote_url`` event to every connected client.

        Synchronous on purpose: it stamps the publication with a fresh
        :attr:`_url_publish_gen` *now*, while the caller still holds
        the loop and *url* is current, and returns the coroutine that
        delivers it.  A publication queued with ``create_task`` thus
        ranks by the state it captured, not by when it starts running,
        so a stale snapshot can never mint a newer generation than a
        publication made after it.  Callers ``await`` the result or
        hand it to ``create_task``.

        Args:
            url: The active URL (``""`` when none is known).

        Returns:
            The coroutine that builds the message and broadcasts it.
        """
        self._url_publish_gen += 1
        return self._deliver_remote_url(url, self._url_publish_gen)

    async def _deliver_remote_url(self, url: str, gen: int, conn_id: str = "") -> None:
        """Build the ``remote_url`` message off-thread and send it.

        To every client, or (*conn_id* non-empty) to that connection
        alone: a client's own ``ready``/``getWelcomeInfo`` asks for the
        URL it missed, not for a repaint of every other tab.  Dropped
        when a newer publication (a higher :attr:`_url_publish_gen`)
        was stamped while the message was being built, so clients never
        see a superseded URL land after its replacement (the
        requesting client got the newer one with everybody else).
        Dropped as well when *url* is a tunnel's and a switch to another
        tunnel was asked for by now (:meth:`_advertised_tunnel_url`):
        the withdrawal that :meth:`_switch_tunnel` broadcasts follows.
        """
        msg = await asyncio.to_thread(self._remote_url_message, url)
        superseded = self._tunnel_switch_wanted and url not in ("", self._local_url)
        if gen == self._url_publish_gen and not superseded:
            broadcast_to_conn(self._printer, msg, conn_id)

    async def _broadcast_update_available(self, conn_id: str = "") -> None:
        """Send the cached PyPI ``update_available`` state.

        To every client, or (*conn_id* non-empty) to that connection
        alone.  No-op until :meth:`_check_for_update` has cached a
        latest version on :attr:`_latest_version`.  ``_read_version``
        scans a directory on disk, so it runs off-thread (M10).

        A publication to every client stamps a fresh
        :attr:`_update_publish_gen` before its reads, like
        :meth:`_broadcast_remote_url`, and every publication is dropped
        when a newer one was stamped while it was reading: a
        "Remind me later" snooze that completed meanwhile must not be
        undone by an older read of the cache landing after it.  A
        connection's own catch-up stamps nothing: it reports the
        current state, and must not supersede a publication in
        flight for everybody.

        An update that :meth:`_handle_run_update` would refuse
        (:func:`_public_update_only`) is not available.
        """
        latest = self._latest_version
        if not latest:
            return
        if not conn_id:
            self._update_publish_gen += 1
        gen = self._update_publish_gen
        current = await asyncio.to_thread(_read_version)
        script = await asyncio.to_thread(_find_install_script, self._install_root)
        available = (
            bool(current) and _compare_versions(latest, current) > 0
            and not _public_update_only(script)
        )
        snoozed = available and await asyncio.to_thread(
            _is_update_snoozed, latest,
        )
        if gen != self._update_publish_gen:
            return
        broadcast_to_conn(self._printer, {
            "type": "update_available",
            "available": available,
            "latest": latest,
            "current": current,
            "snoozed": snoozed,
            "pendingIdle": self._update_when_idle_armed != 0,
        }, conn_id)

    def _update_in_progress(self) -> bool:
        """Return whether an installer is being spawned or still running."""
        return _proc_live(self._update_starting, self._update_proc)

    def _cancel_update_when_idle(self) -> bool:
        """Disarm an "Update when idle" still waiting for idle.

        Returns:
            Whether one was armed.  A poller that has already detected
            idle and is launching the installer is left alone: the
            update is under way and the single-flight guard in
            :meth:`_handle_run_update` covers any concurrent request.
            The armed generation is touched on the event loop only
            (here, the arming handler and the idle check
            :meth:`_arm_update_barrier_if_idle`), so a Cancel lands
            either while the poller sleeps (cancelled there, it never
            checks again) or after its verdict (the generation is
            consumed and this call stands down); no lock is needed.
        """
        was_armed = self._update_when_idle_armed != 0
        self._update_when_idle_armed = 0
        if not was_armed:
            return False
        task = self._update_when_idle_task
        if task is not None:
            task.cancel()
            self._update_when_idle_task = None
        return True

    async def _handle_update_when_idle(self, cancel: bool = False) -> None:
        """Arm (or cancel) an update that runs once no task is running.

        Server-side handler for the update toast's "Update when idle"
        and "Cancel" actions.  Arming starts :meth:`_run_update_when_idle`
        (idempotent while one is pending); either way the
        ``update_available`` state is rebroadcast with ``pendingIdle``
        so every chat window's toast shows the armed state.

        Args:
            cancel: ``True`` disarms a pending idle update instead of
                arming one.
        """
        if cancel:
            self._cancel_update_when_idle()
        elif (
            self._update_when_idle_task is None
            and not self._update_in_progress()
            and not self._shutdown_initiated
        ):
            # No poller at all — neither armed nor still finishing its
            # handoff after a fast installer exit — so a second one
            # cannot overwrite (and orphan) a live task.  Nor on a
            # server that stops: its stop cancelled the poller already,
            # and the sweep of the tasks leaves it never idle again.
            self._update_when_idle_gen += 1
            self._update_when_idle_armed = self._update_when_idle_gen
            self._update_when_idle_task = asyncio.create_task(
                self._run_update_when_idle(self._update_when_idle_gen),
            )
        await self._broadcast_update_available()

    async def _run_update_when_idle(self, gen: int) -> None:
        """Wait until no task is in flight, then launch the installer.

        Polls :meth:`_arm_update_barrier_if_idle` every
        :data:`_IDLE_UPDATE_POLL_S` seconds.  The idle verdict and the
        run-admission barrier are one atomic step, so no ``run`` can
        start between "no active tasks" and the installer spawn (the
        barrier makes ``_cmd_run`` refuse it).  That step also disarms
        the poller, so a Cancel arriving later finds nothing to cancel;
        in the same event-loop step it then enters
        :meth:`_handle_run_update` for every window
        (``conn_id=""``): the click that armed it may be long gone by
        the time the update starts, so its notices must not be confined
        to one connection.  The task stays tracked on
        :attr:`_update_when_idle_task` until it returns so
        :meth:`stop_async` can cancel it mid-handoff too.

        Args:
            gen: This poller's generation (:attr:`_update_when_idle_armed`
                while it is the armed one).
        """
        try:
            while not self._arm_update_barrier_if_idle(gen):
                await asyncio.sleep(_IDLE_UPDATE_POLL_S)
            await self._handle_run_update("")
            await self._broadcast_update_available()
        except asyncio.CancelledError:
            # Cancelled (toast "Cancel", a direct Update click, or
            # shutdown) after the barrier went up but before an
            # installer owned it: lower it, or the daemon would refuse
            # every task until restart.  With an installer running,
            # its exit watcher lowers the barrier instead.
            if not self._update_in_progress():
                self._set_update_barrier(False)
            raise
        finally:
            if self._update_when_idle_task is asyncio.current_task():
                self._update_when_idle_task = None

    def _restart_pending_path(self) -> Path:
        """Path of the record of a deferred restart (:mod:`kiss.server.deferred_restart`).

        Next to ``remote-url.json``, i.e. in ``$KISS_HOME`` where
        ``install.sh`` removes it after every restart, and in a test
        server's own directory when it has its own ``url_file=``.
        """
        return self._url_file.parent / deferred_restart.RESTART_PENDING_FILE

    async def _deferred_restart_loop(self) -> None:
        """Finish the restart an installer deferred, once no task is in flight.

        ``install.sh`` does not restart a daemon that reports tasks in
        flight; it records the restart in :meth:`_restart_pending_path`
        (the file :meth:`_handle_active_tasks_query` names to it) and
        exits.  Every :data:`_IDLE_UPDATE_POLL_S` seconds this loop
        looks for that record.  With one there, no installer being
        spawned or running and no task in flight, it raises the
        run-admission barrier and, in the same event-loop step, takes
        the single-flight guard of :meth:`_handle_run_update`, then runs
        the recorded installer with ``--restart-only``
        (:meth:`_spawn_deferred_restart`).  That run restarts this
        daemon onto the build the deferred install left on disk; when
        it does not, its exit watcher (:meth:`_watch_update_exit`, via
        :meth:`_update_spawned`) lowers the barrier and reports why.
        A record is finished however old it is: a daemon started another
        way since (a reboot) runs from the service definition the
        deferred run did not rewrite.  A failed check is logged and the
        next poll tries again, as in the daemon's other background
        loops.
        """
        loop = asyncio.get_running_loop()
        path = self._restart_pending_path()
        while True:
            await asyncio.sleep(_IDLE_UPDATE_POLL_S)
            try:
                if not await asyncio.to_thread(path.exists):
                    continue
                if self._update_in_progress() or not self._arm_update_barrier_if_idle():
                    continue
                self._update_starting = True
                try:
                    spawn = _submit_spawn(
                        loop, partial(self._update_spawned, "", time.time()),
                        self._spawn_deferred_restart, path,
                    )
                except BaseException:
                    # The submission was refused, so its job never spawns
                    # and no callback owns the guard and the barrier:
                    # both go, runs are admitted again and the next poll
                    # starts over.
                    self._update_starting = False
                    self._set_update_barrier(False)
                    raise
                await asyncio.shield(spawn)
            except Exception:  # noqa: BLE001 — the loop must outlive one bad poll
                logger.warning("Deferred restart check failed", exc_info=True)

    def _spawn_deferred_restart(
        self, path: Path,
    ) -> tuple[subprocess.Popen[bytes], int] | None:
        """Start the ``install.sh --restart-only`` run a deferred restart recorded.

        Claims the record at *path* (:func:`deferred_restart.claim`)
        and starts its command detached, logging to the update log, the
        way :meth:`_spawn_update_script` starts the Update button's
        installer.  Blocking: run it in the executor.

        Args:
            path: The deferred-restart record.

        Returns:
            The started process and the update log's size at that
            moment, or ``None`` when the record was unusable or the
            spawn failed.
        """
        command = deferred_restart.claim(path)
        if command is None:
            return None
        return self._spawn_detached(
            *command, self._update_log_path, "", f"{PRODUCT_NAME} restart", "runUpdate",
        )

    async def _handle_snooze_update(self, latest: str = "") -> None:
        """Record a 24h "Remind me later" snooze and rebroadcast.

        Writes the snooze into the ``.update-check.json`` cache (file
        I/O off-thread, M10), then rebroadcasts ``update_available``
        with ``snoozed: true`` so every connected client drops its
        sticky update toast at once.

        Args:
            latest: The release version being snoozed ("" falls back
                to the latest version the daemon last fetched).
        """
        await asyncio.to_thread(
            _record_update_snooze, latest or self._latest_version or "",
        )
        await self._broadcast_update_available()

    async def _post_url_if_changed(self) -> None:
        """Post :attr:`_active_url` to the ntfy message board once.

        Skips the post when tunneling is disabled or the URL is
        unchanged since the last post, so a watchdog restart that
        yields the same public hostname does not re-notify
        subscribers.  A post that failed is not recorded as made: the
        watchdog's tunnel check tries it again, on its next tick first
        and then :func:`_tunnel_backoff_delay` apart (recorded, the URL
        of a quick tunnel stayed unannounced until the tunnel's next
        restart).  Nothing is posted once a switch to another tunnel is
        asked for, and a post that one overtook is not recorded: the
        board is told that tunnel's URL, be it the same.
        """
        url = self._active_url
        if (
            not self.use_tunnel or url is None or url == self._last_posted_url
            or self._tunnel_switch_wanted
        ):
            return
        assert self._loop is not None
        posted = await self._loop.run_in_executor(
            None, _post_url_to_message_board, url, self._ntfy_base_url, self._tunnel_superseded,
        )
        if self._tunnel_superseded():
            return
        if posted:
            self._last_posted_url = url
            self._ntfy_failure_count = 0
        else:
            self._ntfy_next_retry = time.monotonic() + _tunnel_backoff_delay(
                self._ntfy_failure_count,
            )
            self._ntfy_failure_count += 1

    async def _send_welcome_info(self, conn_id: str = "") -> None:
        """Send the active remote URL (and the update state) to a client.

        Sends the ``remote_url`` event using the in-memory URL, with
        the URL file (the previous daemon's, until this one has decided
        its tunnel) as the fallback.  A ``ready`` or ``getWelcomeInfo``
        passes its *conn_id* so only the asking connection is
        answered: N tabs reconnecting after a daemon restart used to
        cost N broadcasts of each event to all N clients.  ``""``
        broadcasts to every client.

        No machine-wide cloudflared scan: it could find a FOREIGN
        process's tunnel (another daemon on this host, e.g. the
        production kiss-web next to a test server) whose URL routes to
        that other server.  A client that connects before this
        daemon's tunnel is up gets ``""`` here and the URL pushed by
        :meth:`_publish_tunnel_url` once the tunnel settles.
        """
        url: str | None = self._active_url
        loop = self._loop
        assert loop is not None
        if not url:
            url = await loop.run_in_executor(
                None, _read_url_from_file, self._url_file,
            )
        # Revalidate after the await: a tunnel (re)start or clear that
        # landed during the file read has published the current URL,
        # which must not be followed by the obsolete one the file held.
        url = self._active_url or url
        if conn_id:
            # Not a new publication (no generation bump: the URL did
            # not change), so a publication in flight for everybody is
            # not superseded by this one client's catch-up.
            await self._deliver_remote_url(url or "", self._url_publish_gen, conn_id)
        else:
            await self._broadcast_remote_url(url or "")
        await self._broadcast_update_available(conn_id)

    @staticmethod
    def _sanitized_restored_tabs(cmd: dict[str, Any]) -> list[dict[str, str]]:
        """Sanitize the ``restoredTabs`` field of a ``ready`` command.

        The M7 hardening, applied ONCE by the ``ready`` handler of the
        server API (:meth:`kiss.server.sorcar.ServerApi.ready`), which
        writes the cleaned list back into the command before
        :meth:`_handle_ready` reads it:

        * caps the list at ``_MAX_RESTORED_TABS`` so an
          authenticated-but-malicious or buggy client cannot flood the
          executor with thousands of ``resumeSession`` jobs;
        * skips malformed (non-dict) elements — an ``AttributeError``
          would propagate out of the command dispatch and tear
          down the whole authenticated connection over one bad field;
        * blanks non-str ``tabId`` / ``chatId`` values — a non-str
          ``chatId`` would flow into backend handlers that assume
          strings — and non-str ``title`` / ``workDir`` values.

        The cap, a non-dict element and a blanked ``tabId`` /
        ``chatId`` are logged with a ``warning``; a blanked ``title``
        or ``workDir`` is not.  The warning names the value that the
        owner's page sent, and of a guest's what type it is
        (:func:`kiss.core.user_context.log_value`).

        Args:
            cmd: The ``ready`` command dict.

        Returns:
            Cleaned entries, each ``{"tabId": str, "chatId": str,
            "title": str, "workDir": str}`` (fields blanked to ``""``
            when missing or malformed).
        """
        restored = cmd.get("restoredTabs") or []
        if not isinstance(restored, list):
            restored = []
        if len(restored) > _MAX_RESTORED_TABS:
            logger.warning(
                "restoredTabs count %d exceeds cap %d; truncating",
                len(restored), _MAX_RESTORED_TABS,
            )
            restored = restored[:_MAX_RESTORED_TABS]
        cleaned: list[dict[str, str]] = []
        for rt in restored:
            if not isinstance(rt, dict):
                logger.warning(
                    "ignoring non-dict restoredTabs entry: %r", user_context.log_value(rt),
                )
                continue
            rt_id = rt.get("tabId", "")
            if not isinstance(rt_id, str):
                logger.warning(
                    "ignoring non-str restoredTabs tabId: %r", user_context.log_value(rt_id),
                )
                rt_id = ""
            chat_id = rt.get("chatId", "")
            if not isinstance(chat_id, str):
                logger.warning(
                    "ignoring non-str restoredTabs chatId: %r",
                    user_context.log_value(chat_id),
                )
                chat_id = ""
            title = rt.get("title", "")
            if not isinstance(title, str):
                title = ""
            work_dir = rt.get("workDir", "")
            if not isinstance(work_dir, str):
                work_dir = ""
            cleaned.append({
                "tabId": rt_id, "chatId": chat_id,
                "title": title, "workDir": work_dir,
            })
        return cleaned

    async def _handle_ready(
        self, cmd: dict[str, Any], websocket: Any, user: str = "") -> None:
        """Initialize a (re)connecting client from canonical state.

        Fans the ``ready`` out into ``getModels`` / ``getInputHistory``
        / ``getConfig`` (each stamped with the sender's ``connId`` so
        the replies reach ONLY the window that just (re)connected),
        then synchronizes the client with the chat tabs of its user in
        the shared tab registry (the tabs of another user are neither
        seeded, replayed nor offered to it):
        the client's legacy ``restoredTabs`` are adopted only into an
        EMPTY registry (one-time migration), a canonical ``tabs_state``
        snapshot is broadcast, the tab the client shows (``tabId``) is
        replayed TO THIS CLIENT (``replayConnId``: the other windows
        have that transcript and must not rebuild it because a new
        panel connected), and every other chat-bound registry tab is
        deferred (``deferred: true`` → :meth:`AgentServer._defer_replay`):
        the client gets its running state and a ``replay_deferred``
        offer and fetches the transcript when the user opens the tab.
        Before any replay the client is told which machine every tab
        is on, and the run state of the tabs on no chat and no machine,
        which have no replay (``RemoteTabs.replay_bindings``).
        A ``ready`` whose legacy ``restoredTabs`` seed an EMPTY
        registry is the exception: those tabs are new to every client,
        so all of them are replayed to everyone (one connection-scoped
        replay per client, each a refresh of the registry as it is when
        it runs).  Tab state is server-canonical — clients never keep
        a tab set of their own.

        Args:
            cmd: The ``ready`` message from the client (already
                stamped with the connection's ``connId`` by
                :meth:`kiss.server.sorcar.ServerApi.dispatch`, its
                ``restoredTabs`` already sanitized by
                :meth:`kiss.server.sorcar.ServerApi.ready`).
            websocket: The client connection (for direct replies).
            user: Whose chat tabs the connection is told: the guest a
                session token admitted it for, ``""`` for the owner.
        """
        tab_id = self._cmd_str(cmd, "tabId")
        conn_id = cmd.get("connId", "")
        # The page's ``ready`` carries no ``workDir`` (``main.js`` sends
        # ``{tabId, restoredTabs}``): the fan-out resolves the daemon's
        # configured folder, which ``setWorkDir`` pins before ``ready``.
        # A page that reconnects with the composer history on hand
        # names its newest text (``inputHistorySince``) and gets only
        # what was typed since, not the whole list again.  The model
        # list echoes the ``generation`` the page stamped its ``ready``
        # with, as a ``getModels`` reply does: the page tells by it an
        # answer asked before the user's latest pick.  Every command
        # built here is its ``ready``'s sender's (``_sender_stamps``):
        # a guest is told their own models, history and settings.
        stamps = _sender_stamps(cmd)
        owner = stamps["isOwner"] is True
        # The CHATS page the client asked for right before this ready
        # goes out ahead of every reply below, as far as this daemon's
        # own rows go: the page handles its frames in the order they
        # arrive, and its list came last, behind the model list and
        # the settings.
        await self._server_api.await_own_history(conn_id)
        await self._run_cmd({
            "type": "getModels", "connId": conn_id,
            "generation": request_generation(cmd), **stamps,
        })
        await self._run_cmd({
            "type": "getInputHistory", "connId": conn_id,
            "since": cmd.get("inputHistorySince"), **stamps,
        })
        # ``getMyModels`` is the owner's alone (the custom models, with
        # their API keys): :meth:`_run_cmd` does not run it for a guest.
        for init_cmd in ("getConfig", "getMyModels", "getSeaCommands"):
            await self._run_cmd({"type": init_cmd, "connId": conn_id, **stamps})
        await self._reply_direct(websocket, {"type": "tasks_updated"}, "ready tasks_updated nudge")
        # A browser tab is open on every surface while its page lives
        # and on none once it closes: the snapshot lets this
        # (re)connecting client add the live ones and drop any it kept
        # from before a disconnect or a daemon restart.  The browser is
        # the machine's, and what it shows the owner's to see.
        if owner:
            self._agent_server.browser_tabs.send_snapshot(conn_id)
        await self._send_welcome_info(conn_id)
        # The Inject promptlets and the tips: the daemon owns both files
        # (and the opt-out marker), so every surface paints them from
        # these events (the page also embeds the tips and the bundled
        # promptlets at load; the user's own are sent only here, to a
        # client that has authenticated: ``_build_html``).  The
        # promptlets are read and sent by one worker call, like every
        # edit's list: read there and sent from here, they would follow
        # the list of an edit another window made meanwhile and leave
        # this page's panel without it.  A notice dismissed since the
        # worker read its markers is not sent: it would follow the
        # dismissal's ``close`` and put the toast back
        # (``ServerApi.dismiss_notice``).
        await asyncio.to_thread(broadcast_tricks_data, self._printer, conn_id)
        for bootstrap in await asyncio.to_thread(self._bootstrap_events, owner):
            if bootstrap.get("id") not in self._server_api.dismissed_notices:
                broadcast_to_conn(self._printer, bootstrap, conn_id)
        await self._reply_direct(
            websocket, {"type": "focusInput", "tabId": tab_id}, "ready focusInput",
        )
        try:
            bound, adopted = await asyncio.to_thread(
                self._agent_server.ready_tab_sync, cmd["restoredTabs"], user,
            )
        except Exception:
            logger.exception("ready tab-registry sync failed")
            bound, adopted = [], False
        # The CHATS page the client asked for before this ready goes
        # out before the transcript queued below: over a slow link the
        # rows are on screen while the transcript streams in.
        await self._server_api.await_history_reply(conn_id)
        if bound:
            # The bindings as they are NOW, not the snapshot from before
            # that wait (up to 3 s): a tab another surface closed or
            # rebound meanwhile was resumed from the stale snapshot, and
            # the replay's publication reopened or rebound it on every
            # surface (A22-1).
            bound = await asyncio.to_thread(self._agent_server.tab_registry.bound_tabs, user)
        # The machine every tab is on, before any transcript, and the run
        # state of the tabs that are in none of the replays below.
        await asyncio.to_thread(self._server_api.remote_tabs.replay_bindings, conn_id, user)
        # Only the tab the client is looking at (``tabId``) gets its
        # transcript now.  The other bound tabs are DEFERRED: the
        # client receives their
        # running state and a ``replay_deferred`` offer, and asks for
        # a transcript (a ``scoped`` ``resumeSession``) when the user
        # opens the tab.  Replaying every tab used to send a laptop
        # with twenty tabs hundreds of megabytes per reconnect and
        # stalled the daemon while it loaded and serialized them,
        # which in turn made the client reconnect again.
        for rt_id, rt_chat, rt_task in bound:
            # Tabs this ready just seeded the empty registry with
            # (legacy migration) are new to every other client too:
            # those clients adopt them from the ``tabs_state`` snapshot
            # without asking for their transcripts, so every connection
            # a broadcast would reach gets a replay of its own.  Each is
            # connection-scoped, i.e. a refresh of what the registry
            # binds when it runs (``_replay_session``): a tab another
            # surface closed or rebound between the snapshot above and
            # the replay stays closed, or keeps its newer chat, where a
            # broadcast replay republished the stale binding (V8-F1).
            # This connection first: it is the one painting its screen.
            targets = [conn_id]
            if adopted:
                targets = [
                    c for c in dict.fromkeys(
                        [conn_id, *self._printer.replay_conn_ids(rt_id)],
                    ) if c
                ]
            for target in targets:
                resume: dict[str, Any] = {
                    "type": "resumeSession", "chatId": rt_chat,
                    "tabId": rt_id, "replayConnId": target, **stamps,
                }
                if not adopted and rt_id != tab_id:
                    resume["deferred"] = True
                # Only the page that sent this ``ready`` said how it
                # loads transcripts (``lazy``: in pieces).
                if target == conn_id and cmd.get("lazy") is True:
                    resume["lazy"] = True
                # A tab pinned to a specific historical task replays THAT
                # task; without the taskId the replay would silently
                # switch every client's tab to the chat's latest task.
                if rt_task:
                    resume["taskId"] = rt_task
                await self._run_cmd(resume)
        # The brand's sign-in is the machine's: its window sends commands
        # that are refused a guest, who is not shown it.
        if owner:
            self._server_api._spawn_reply(self._send_signin(conn_id))

    async def _open_path_only_prompt(
        self, cmd: dict[str, Any], endpoint: Any, tab_id: str, work_dir: str,
    ) -> bool:
        """Open the file a path-only ``submit`` names; ``True`` when it did.

        A single-line prompt that is nothing but the path of an
        existing regular file, typed into a tab that is not running a
        task, is a request to open that file.  The submitting
        connection gets ``promptOpened`` (the page drops the prompt and
        the task claim it stamped on the tab, see ``main.js``
        ``handleEvent``) and then the file's ``fileContent`` through
        :meth:`_handle_open_file`.  No task starts.

        A tab whose task is running, or that views a task blocked in
        ``ask_user_question``, is skipped: there the prompt is a
        follow-up or an answer that ``_cmd_run`` routes to the worker.
        Directories are skipped too, so a one-word prompt that happens
        to name a folder (``src``, ``tmp``) is still a task.

        Args:
            cmd: The ``submit`` message from the client.
            endpoint: The submitting connection.
            tab_id: The submitting tab.
            work_dir: The tab's work dir (:meth:`_cmd_work_dir`).

        Returns:
            ``True`` when the prompt was answered with the file and the
            caller must not start a run, ``False`` to run as usual.
        """
        prompt = cmd.get("prompt", "")
        if not isinstance(prompt, str):
            return False
        trimmed = prompt.strip()
        if not trimmed or "\n" in trimmed:
            return False
        # Path stats (and possibly a slow filesystem) stay off the loop.
        try:
            path = await asyncio.to_thread(
                self._resolve_tab_file, trimmed, work_dir, tab_id, True,
            )
        except guest.Refused:
            # Outside what a guest may read (``/help`` is such a path):
            # no file to open, a prompt like any other.
            return False
        if path is None:
            return False
        # Checked after the thread hop, right before the reply: a run
        # that started on the tab meanwhile makes the prompt its
        # follow-up or answer, not a file to open.
        with agent_state.STATE_LOCK:
            prev = agent_state.find_by_tab(tab_id)
            if prev is not None and prev.task_thread is not None:
                return False
            if self._agent_server._viewer_awaiting_answer(tab_id) is not None:
                return False
        opened: dict[str, Any] = {"type": "promptOpened", "tabId": tab_id}
        if self._cmd_str(cmd, "promptId"):
            # A submit forwarded by another daemon for a tab bound to
            # this machine: the id lets that daemon tell which of the
            # tab's submits this answers (kiss/server/remote_tabs.py).
            opened["promptId"] = cmd["promptId"]
        await self._reply_direct(endpoint, opened, "submit")
        # Delegate with the submit's server stamps (localClient, authKind,
        # baseWorkDir) so openFile's non-local limits apply to this sender too.
        await self._handle_open_file(
            {
                **cmd,
                "type": "openFile",
                "path": str(path),
                "workDir": work_dir,
                "tabId": tab_id,
            },
            endpoint,
        )
        return True

    async def _handle_submit(
        self, cmd: dict[str, Any], endpoint: Any = None,
    ) -> None:
        """Translate a chat page's ``submit`` into a backend ``run``.

        The translation includes the path-only shortcut: a single-line
        prompt that is nothing but the path of an existing regular file
        (relative to the tab's work dir or its pending worktree) is a
        request to open that file, so it is answered through
        :meth:`_open_path_only_prompt` and no task starts.  Only
        regular files qualify: a one-word prompt that happens to name a
        directory (``src``, ``tmp``) is still a task.  A submit stamped
        ``voiceChat`` runs in the daemon's voice chat
        (:func:`~kiss.core.user_config.voice_chat_id`).

        Args:
            cmd: The ``submit`` message from the client.
            endpoint: The submitting connection, which receives a
                path-only prompt's ``promptOpened`` and file reply;
                ``None`` disables the shortcut.
        """
        tab_id = self._cmd_str(cmd, "tabId")
        work_dir = self._cmd_work_dir(cmd)
        if endpoint is not None and await self._open_path_only_prompt(
            cmd, endpoint, tab_id, work_dir,
        ):
            return
        if self._shutdown_initiated:
            # Shutdown admission gate (F4-06): a task submitted after
            # the shutdown sweep snapshotted the active workers would
            # be silently killed when the process exits.  A refusal
            # like any other: the composer keeps the draft.
            self._agent_server._refuse_run(
                tab_id, "Server is shutting down; task not started.", cmd=cmd,
            )
            return
        prompt = cmd.get("prompt", "")
        if not isinstance(prompt, str):
            self._agent_server._refuse_run(
                tab_id, "The prompt must be text; task not started.", cmd=cmd,
            )
            return
        # ``surrogatepass``: json.loads may yield lone surrogates
        # (``"\ud800"``), which strict UTF-8 refuses to encode.
        prompt_size = len(prompt.encode("utf-8", errors="surrogatepass"))
        if prompt_size > _MAX_PROMPT_BYTES:
            # Refuse rather than silently cut the prompt: the tab's
            # composer keeps the draft (only a ``status
            # running:false`` lowers its optimistic running state,
            # which ``_refuse_run`` sends first) and the user is
            # told the limit instead of the agent running on a
            # prompt with its end missing.
            logger.warning(
                "prompt size %d bytes exceeds cap %d bytes; refusing",
                prompt_size, _MAX_PROMPT_BYTES,
            )
            self._agent_server._refuse_run(
                tab_id,
                f"This prompt is too long to send: it is "
                f"{prompt_size / 1_000_000:.1f} MB and the limit is "
                f"{_MAX_PROMPT_BYTES / 1_000_000:.0f} MB. Shorten it, or "
                f"put the long part in a file and attach that.",
                cmd=cmd,
            )
            return
        attachments = cmd.get("attachments")
        notice = ""
        if isinstance(attachments, list) and len(attachments) > _MAX_ATTACHMENTS:
            dropped = len(attachments) - _MAX_ATTACHMENTS
            logger.warning(
                "attachments count %d exceeds cap %d; dropping %d",
                len(attachments), _MAX_ATTACHMENTS, dropped,
            )
            # Carried into the run (``_notice``) and broadcast by
            # ``_cmd_run`` right after the new task's ``clear``: sent
            # from here it would land before that reset and be wiped
            # from the transcript it is meant to explain.
            notice = (
                f"Only the first {_MAX_ATTACHMENTS} attachments were "
                f"sent (the limit per prompt); the last {dropped} "
                f"of your {len(attachments)} were left out."
            )
            attachments = attachments[:_MAX_ATTACHMENTS]
        # NOTE: no setTaskText here — the common run path (_cmd_run)
        # broadcasts it for every origin.
        run_cmd: dict[str, Any] = {
            "type": "run",
            "prompt": prompt,
            # The page's name for this prompt, echoed in every answer
            # about it (``task_runner._prompt_of``).
            "promptId": cmd.get("promptId"),
            "automatic": cmd.get("automatic", False),
            # Who sent it (``ServerApi.dispatch`` stamped the ``submit``):
            # the task, or the message to a running one, is recorded
            # with that user.
            "user": cmd.get("user", ""),
            "model": cmd.get("model", ""),
            # The submit's own folder: one that names none takes its
            # project's default, else the daemon's
            # (``TaskRunner._apply_project_defaults``).
            "workDir": self._cmd_str(cmd, "workDir"),
            "tabId": tab_id,
            # The file tab the user viewed last (the page's Monaco
            # editor), named in the run's system prompt.
            "activeFile": cmd.get("activeFile"),
            "attachments": attachments,
            "isParallel": cmd.get("isParallel", True),
            # Absent/non-bool means "no per-run override": the task
            # runner then falls back to the persisted "Use web tools"
            # setting (config key ``use_web_browser``).
            "useWebTools": cmd.get("useWebTools"),
            # Same contract for pre-run task classification: the task
            # runner falls back to the persisted config key
            # ``classify_tasks`` when no boolean override is carried.
            "classifyTasks": cmd.get("classifyTasks"),
            # Same contract for persistent memory: absent/non-bool
            # means "no per-run override" and the agent resolves the
            # persisted ``use_memory`` setting itself.
            "useMemory": cmd.get("useMemory"),
            # Same contract for context compaction: only an explicit
            # ``false`` turns it off for the run; the global Compaction
            # setting is read by the agent itself.
            "compaction": cmd.get("compaction"),
            # The task a CHATS click showed in the tab without asking
            # the daemon (the page only scrolled to it): the new task
            # continues it (``TaskRunner._take_continued_task``).
            "continueTaskId": cmd.get("continueTaskId"),
            # The project the page lists the chat in (``""``: none): the
            # run puts its chat there before it resolves its settings
            # (``TaskRunner._enter_project``).  Absent: the chat stays
            # where it is.
            "projectId": cmd.get("projectId"),
            "_notice": notice,
        }
        if cmd.get("voiceChat") is True:
            # The page's voice chat tab: every task spoken after the wake
            # word is sent from it (``media/voice.js``).  The run goes to
            # this daemon's voice chat also from a tab the page opened for
            # it a moment ago, which nothing has bound yet; a tab that
            # shows a chat keeps its own (``_cmd_run``).  While the voice
            # chat runs a task, the words are a message to that task,
            # whichever tab sends them (``_voice_chat_run_locked``).
            run_cmd["chatId"] = await asyncio.to_thread(voice_chat_id)
            run_cmd["voiceChat"] = True
        for stamp in ("isOwner", "userEpoch"):
            # The other stamps of ``ServerApi.dispatch``, next to ``user``:
            # whether the sender owns this machine, and the epoch a
            # server that stamps one marked the sender with.
            if stamp in cmd:
                run_cmd[stamp] = cmd[stamp]
        # The budget the user set in the tab's Task Info is the last word
        # on what the task may spend: marked as theirs, no project,
        # setting, SEA or cap replaces it (``run_config.user_budget``).
        budget = valid_budget(cmd.get("maxBudget"))
        if budget is not None:
            set_user_budget(run_cmd, budget)
        # The tab is shown running from here on, unless the prompt is not
        # its sender's to send where it goes (a chat shared read-only):
        # ``_cmd_run`` then gives it back, and nothing was announced.
        if not await asyncio.to_thread(self._agent_server._prompt_refusal, run_cmd):
            self._printer.broadcast({"type": "status", "running": True, "tabId": tab_id})
        await self._run_cmd(run_cmd)

    def _spawn_cloudflared(
        self,
        args: list[str],
        retries: int = 3,
        launch_prefix: list[str] | None = None,
    ) -> None:
        """Spawn ``cloudflared`` with *args* and a free ``--metrics`` port.

        Records the subprocess in :attr:`_tunnel_proc`, the metrics
        port in :attr:`_tunnel_metrics_port`, and the start time in
        :attr:`_tunnel_started_at`.  The full argv is
        ``cloudflared tunnel --metrics 127.0.0.1:PORT`` followed by
        *args* (e.g. ``["--url", LOCAL]`` for a
        quick tunnel or ``["run", "--token", TOKEN]`` for a named
        tunnel), optionally preceded by the
        :func:`_cloudflared_launch_prefix` ``systemd-run --scope``
        prefix so cloudflared escapes the ``kiss-web.service`` cgroup
        and survives ``systemctl restart`` (keeping the public tunnel
        URL stable across daemon restarts via pidfile adoption).

        The prefix is best-effort: if ``systemd-run`` is missing, the
        spawn falls back to launching cloudflared directly.  An
        immediate exit under the prefix is retried once more WITH the
        prefix on a fresh port (it may be the metrics-port TOCTOU
        below, and losing the cgroup escape would silently reintroduce
        URL rotation); a second immediate exit means ``systemd-run``
        itself is broken (no session D-Bus, cgroup delegation denied,
        …), so the prefix is dropped — a working tunnel that rotates
        on restart beats no tunnel.  Prefix-related failures do not
        consume *retries* attempts (they are bounded on their own), so
        the fallback works even with ``retries=1``.

        M5: there is a small TOCTOU window between
        :func:`_pick_free_local_port` releasing its probe socket and
        ``cloudflared`` binding the same port — another process could
        grab the port in between, causing ``cloudflared`` to exit
        immediately.  When that happens the spawn is retried up to
        *retries* times with a freshly-picked port.

        Args:
            args: Extra arguments after ``--metrics 127.0.0.1:PORT``.
            retries: Maximum number of bind-failure retries.
            launch_prefix: Argv prefix override for tests; ``None``
                computes it via :func:`_cloudflared_launch_prefix`.
        """
        prefix = (
            _cloudflared_launch_prefix() if launch_prefix is None
            else list(launch_prefix)
        )
        last_proc: subprocess.Popen[str] | None = None
        prefixed_failures = 0
        attempt = 0
        max_attempts = max(1, retries)
        while attempt < max_attempts:
            metrics_port = self._tunnel_metrics_port = _pick_free_local_port()
            base_argv = [
                "cloudflared", "tunnel",
                "--metrics",
                f"127.0.0.1:{metrics_port}",
                *args,
            ]
            try:
                proc = subprocess.Popen(
                    [*prefix, *base_argv],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    # One non-UTF-8 byte in a log line would otherwise
                    # raise ``UnicodeDecodeError`` inside the sole
                    # stderr drain thread and kill it, leaving the live
                    # cloudflared to block on a full pipe.
                    errors="replace",
                    start_new_session=True,
                )
            except FileNotFoundError:
                if not prefix:
                    # cloudflared itself is missing; caller handles.
                    # Release any failed prefixed proc retained above
                    # so its stderr pipe does not linger until GC.
                    if last_proc is not None:
                        _reap_proc(last_proc)
                    raise
                logger.warning(
                    "%s not found; spawning cloudflared inside the "
                    "service cgroup (tunnel URL will rotate on restart)",
                    prefix[0],
                )
                prefix = []
                continue  # Bounded: the prefix is now empty.
            try:
                proc.wait(timeout=_SPAWN_FAILFAST_WINDOW)
            except subprocess.TimeoutExpired:
                pass
            if proc.poll() is None:
                if last_proc is not None:
                    _reap_proc(last_proc)
                with self._tunnel_lock:
                    if self._tunnel_stopped:
                        # ``_stop_tunnel`` already ran (the watchdog
                        # tick that started us was cancelled by
                        # ``stop_async``); publishing now would leak
                        # a live cloudflared past shutdown.
                        _reap_proc(proc, kill=True)
                        raise RuntimeError(
                            "tunnel stopped while cloudflared was starting",
                        )
                    if self._tunnel_detached:
                        # ``_detach_tunnel`` already ran (graceful
                        # shutdown while this spawn was in flight) and
                        # reset the bookkeeping: the dying daemon must
                        # not own the child — its stderr pipe would die
                        # with the process — so hand it to the next
                        # daemon the way ``_detach_tunnel`` does:
                        # pidfile (the port of the argv) + drain shim.
                        _save_cloudflared_pidfile(proc.pid, metrics_port, None)
                        self._spawn_stderr_drain_shim(proc)
                        raise RuntimeError(
                            "tunnel detached while cloudflared was starting",
                        )
                    self._tunnel_proc = proc
                    self._tunnel_started_at = time.monotonic()
                    self._tunnel_adopted_pid = None
                    _save_cloudflared_pidfile(
                        proc.pid, self._tunnel_metrics_port, None,
                    )
                return
            if last_proc is not None:
                _reap_proc(last_proc)
            last_proc = proc
            if prefix:
                # Bounded: at most two prefixed failures before the
                # prefix is dropped, and neither consumes an attempt.
                prefixed_failures += 1
                if prefixed_failures >= 2:
                    logger.warning(
                        "cloudflared under %s exited immediately again "
                        "(rc=%s); dropping the cgroup-escape prefix "
                        "(tunnel URL will rotate on restart)",
                        prefix[0], proc.returncode,
                    )
                    prefix = []
                else:
                    logger.warning(
                        "cloudflared under %s exited immediately "
                        "(rc=%s); retrying once more with the prefix "
                        "on a fresh metrics port",
                        prefix[0], proc.returncode,
                    )
                continue
            logger.info(
                "cloudflared exited immediately on metrics port %d "
                "(attempt %d/%d, rc=%s); retrying with fresh port",
                self._tunnel_metrics_port, attempt + 1, max_attempts,
                proc.returncode,
            )
            attempt += 1
        # Same publish handshake as the success path above: after
        # ``_stop_tunnel`` has reset the tunnel state, this executor
        # thread must not overwrite it with a stale (dead) ``Popen``
        # whose stderr pipe would then outlive ``stop_async``.
        with self._tunnel_lock:
            if (self._tunnel_stopped or self._tunnel_detached) and last_proc is not None:
                _reap_proc(last_proc)
                raise RuntimeError(
                    "tunnel stopped while cloudflared was starting",
                )
            self._tunnel_proc = last_proc
            self._tunnel_started_at = time.monotonic()

    def _start_tunnel(self) -> str | None:
        """Start the tunnel and return the public URL.

        A provider other than cloudflared starts its own client
        (:meth:`_start_backend_tunnel`).  Otherwise ``cloudflared``:
        when :attr:`tunnel_token` is set, a **named tunnel** is started
        (fixed URL configured in the Cloudflare Zero Trust dashboard).
        Otherwise a **quick-tunnel** is started with a random
        ``*.trycloudflare.com`` URL.  The subprocess is stored in
        :attr:`_tunnel_proc` and must be terminated via
        :meth:`_stop_tunnel`.

        Returns:
            The public ``https://`` URL, or ``None`` if tunnel start
            fails (e.g. cloudflared missing, rate-limited, exited
            before registering).
        """
        try:
            if self._tunnel_backend is not None:
                return self._start_backend_tunnel(self._tunnel_backend)
            if self.tunnel_token:
                return self._start_named_tunnel()
            return self._start_quick_tunnel()
        except FileNotFoundError:
            logger.warning("cloudflared not found — tunnel not started")
        except Exception:
            logger.debug("Failed to start tunnel", exc_info=True)
        return None

    async def _start_tunnel_on_a_thread_of_its_own(self) -> str | None:
        """Run :meth:`_start_tunnel` on a thread started for it; return the public URL.

        The start waits for its client for minutes (a quarter of an
        hour more for a sign-in): on a worker of the loop's executor
        it kept whatever else needed one waiting behind it
        (:func:`_off_the_loops_executor`), once the :meth:`_stop_tunnel`
        that ends the wait.

        Returns:
            What :meth:`_start_tunnel` returned.  A caller that is
            cancelled is cancelled at once, and the start goes on by
            itself, to the end a stop gives it.
        """
        return await _off_the_loops_executor(self._start_tunnel)

    def _tunnel_superseded(self) -> bool:
        """Whether the tunnel a backend is about to bring up is wanted no more.

        Asked by the backend's start once it sees a stop by itself.
        The stop this tells of ran before that and found no client: the
        server's own (:meth:`_stop_tunnel`, :meth:`_detach_tunnel`), or
        that of a Settings sheet that asked for another tunnel
        (:meth:`_request_tunnel_switch`).  Each raises its flag before
        it stops the client, so the flags are read under no lock.
        """
        return self._tunnel_stopped or self._tunnel_detached or self._tunnel_switch_wanted

    def _tunnel_ended(self) -> bool:
        """Whether this server stopped or handed on its tunnel: it begins no sign-in then.

        Asked by :func:`tunnel_backends.start_login
        <kiss.server.tunnel_backends.start_login>` as it begins a login.
        :meth:`_stop_tunnel` and :meth:`_detach_tunnel` raise their flag
        before they cancel the login that waits, so the flags are read
        under no lock.
        """
        return self._tunnel_stopped or self._tunnel_detached

    def _start_backend_tunnel(self, backend: TunnelBackend) -> str | None:
        """Start the client of a provider other than cloudflared.

        The counterpart of :meth:`_spawn_cloudflared`'s publish
        handshake: nothing is started once :meth:`_stop_tunnel` or
        :meth:`_detach_tunnel` ran, and a client that came up while one
        of them ran (each stops the client it finds) is stopped here.

        Args:
            backend: The tunnel this server was given.

        Returns:
            The public ``https://`` URL, or ``None`` when the client
            did not come up (*backend* logs why).
        """
        with self._tunnel_lock:
            if self._tunnel_stopped or self._tunnel_detached:
                return None
        url = backend.start(self.port, self._tunnel_superseded)
        with self._tunnel_lock:
            if self._tunnel_stopped or self._tunnel_detached:
                backend.stop()
                return None
        return url

    def _post_tunnel_login(self, notice: str) -> None:
        """Tell the ntfy message board that the tunnel's client asks for a login.

        The ``notify`` of :attr:`_tunnel_backend`.  Blocking, on the
        thread that reads the client's output: one request of ten
        seconds at most, while the client waits for its user.

        Args:
            notice: What the board is told
                (:func:`_post_login_to_message_board`).
        """
        _post_login_to_message_board(notice, self._ntfy_base_url)

    def _tunnel_status(self) -> dict[str, Any]:
        """Build the ``tunnelStatus`` event of the Settings sheet.

        What its "Access my machine from the Internet" subpanel shows:
        the tunneling ``modes`` on offer, the ``mode`` in force,
        ``locked`` (why the sheet cannot change it; empty when it can)
        and the public ``url`` of the tunnel that runs (empty when
        none does, and from the moment a switch to another one is
        asked for: that tunnel is about to stop); the sign-in every
        mode needs: the tunnel ``server``'s address, the ``name``, the
        sign-in ``providers``, the ``account`` signed in, the
        ``provider`` that signed it in, how the sheet's sign-in stands
        (``login``, ``loginError``) and ``signInRequired``, true while
        this server runs with a tunnel and nobody is signed in (it
        then runs none, but for the free tunnel that its owner turned
        on with the remote password alone: ``passwordOnly``); of the
        named Cloudflare tunnel whether
        its token is configured (``tokenSet``, never the token) and
        its address (``tunnelUrl``).  ``isOwner`` says whether the
        receiver may change any of this: true here, and false in the
        copy a guest gets (``ServerApi.get_tunnel_status``).  Blocking
        (reads the settings); runs on a worker thread.
        """
        status = tunnel_backends.settings_status()
        if not self.use_tunnel:
            status["locked"] = _NO_TUNNEL
        status["signInRequired"] = self.use_tunnel and not status["account"]
        url = self._advertised_tunnel_url() or ""
        return {"type": "tunnelStatus", **status, "url": url, "isOwner": True}

    def _tunnel_status_with_switch(self) -> dict[str, Any]:
        """Ask for the running tunnel to be replaced; return the ``tunnelStatus`` of that moment.

        For a command of the Settings sheet, on its worker thread.
        The status is read before the switch is asked for, so the
        reply that carries it is on its way at once, ahead of the
        ``remote_url`` event that withdraws the tunnel's address.
        Like every status built once a switch is asked for
        (:meth:`_switch_tunnel_from_thread`) it names no URL.
        """
        status = self._tunnel_status()
        self._switch_tunnel_from_thread()
        status["url"] = ""
        return status

    def _set_tunnel_mode(
        self, mode: str, token: str = "", url: str = "", password_only: bool = False,
        remote_password: str | None = None,
    ) -> dict[str, Any]:
        """Store the tunneling mode a Settings sheet picked and switch to it.

        A mode that is in force already restarts nothing, unless it
        is the named Cloudflare tunnel with another token or address
        than the ones in force, or the free tunnel that nobody was
        signed in for and that its owner now turns on with the remote
        password alone (it ran for nobody): the address of a quick
        tunnel would change for no reason.  Blocking; runs on a
        worker thread.

        Args:
            mode: The ``id`` of one of the ``modes`` of :meth:`_tunnel_status`.
            token: For the named Cloudflare tunnel, its token; empty
                keeps the configured one.
            url: For the named Cloudflare tunnel, its public
                ``https://`` address; empty keeps the configured one.
            password_only: The owner's choice to run *mode*, the free
                Cloudflare tunnel, without a sign-in
                (:func:`tunnel_backends.set_mode
                <kiss.server.tunnel_backends.set_mode>`).
            remote_password: The remote password that choice is made
                for, ``None`` when it names none: the choice is refused
                for another one than the one stored.

        Returns:
            The ``tunnelStatus`` reply, with the ``error`` when *mode*
            was refused (the mode in force stays).
        """
        before = self._tunnel_status()
        named = _resolve_tunnel_settings()
        could = tunnel_backends.may_publish()
        # A mode that the environment fixes is ``set_mode``'s to refuse: it
        # stores the choice of the free tunnel where that is the fixed one.
        error = ("" if self.use_tunnel else _NO_TUNNEL) or _store_tunnel_mode(
            mode, token, url, password_only, remote_password,
        )
        replaced = mode != before["mode"] or _resolve_tunnel_settings() != named
        if not error and (replaced or tunnel_backends.may_publish() != could):
            return self._tunnel_status_with_switch()
        status = self._tunnel_status()
        if error:
            status["error"] = error
        return status

    def _start_tunnel_login(self, provider: str, server: str, name: str) -> dict[str, Any]:
        """Start the sign-in to the tunnel server that a Settings sheet asked for.

        Once the user approved it, the settings hold the sign-in, the
        pages are told who owns the machine now and the tunnel of the
        mode in force is (re)started with it
        (:meth:`_tunnel_signed_in`); the sheet learns that
        from :meth:`_tunnel_status`.  Blocking (the server's client may
        have to be downloaded, then asks the server); runs on a worker
        thread.

        Args:
            provider: Who signs the user in: ``google`` or ``okta``.
            server: The tunnel server's ``https://`` address; empty
                for the one this installation is set up for.
            name: The name to ask the server for; empty for the one
                this machine has there, else one made from its host name.

        Returns:
            The private ``tunnelLogin`` reply: a ``browserUrl`` to open,
            a legacy device prompt (``url``, ``code``, ``completeUrl``),
            or the ``error`` that kept the sign-in from starting.
        """
        if not self.use_tunnel:
            reply = {"error": _NO_TUNNEL}
        else:
            reply = tunnel_backends.start_login(
                provider, server, name, self._tunnel_signed_in, self._tunnel_ended
            )
        return {"type": "tunnelLogin", **reply}

    def _cancel_tunnel_login(self) -> dict[str, Any]:
        """Abandon the sign-in to the tunnel server that waits for a Settings sheet's user.

        The server's client that waits for the approval is stopped
        (:func:`tunnel_backends.cancel_login
        <kiss.server.tunnel_backends.cancel_login>`): the code the
        sheet showed signs nobody in any more.  A sign-in that was
        approved before stays, with its tunnel.  Blocking (the client
        is given a moment to stop); runs on a worker thread.

        Returns:
            The ``tunnelStatus`` reply, in which no sign-in waits.
        """
        tunnel_backends.cancel_login()
        return self._tunnel_status()

    def _tunnel_signed_in(self) -> None:
        """Follow the sign-in to the tunnel server that a Settings sheet started.

        The machine has an owner now (:meth:`_users_changed`), then
        the tunnel of the mode in force
        is (re)started with the sign-in
        (:meth:`_switch_tunnel_from_thread`).  Runs on the thread that
        waited for the sign-in.
        """
        self._users_changed()
        self._switch_tunnel_from_thread()

    def _tunnel_logout(self) -> dict[str, Any]:
        """Sign the Settings sheet's user out; the tunnel stops.

        The tunnel server's token leaves this machine
        (:func:`tunnel_backends.logout
        <kiss.server.tunnel_backends.logout>`) and the running tunnel
        is stopped at once (:meth:`_switch_tunnel_from_thread`; the
        tunnel check then starts none, because nobody is signed in).
        It is the sheet's "Stop" as well, for a free tunnel that ran
        on the remote password alone: that choice is taken back with
        the sign-in, so the tunnel stops whether or not there was one.
        The machine has no owner any more
        (:meth:`_users_changed`).  The remote password stays: devices
        that know it keep working on the LAN.  Blocking; runs on a
        worker thread.

        Returns:
            The ``tunnelStatus`` reply, with the ``error`` when the
            sign-in could not be deleted (the tunnel then stays).
        """
        try:
            tunnel_backends.logout()
        except OSError as exc:
            return {**self._tunnel_status(), "error": f"Could not sign out: {exc}"}
        self._users_changed()
        if self.use_tunnel:
            return self._tunnel_status_with_switch()
        return self._tunnel_status()

    def _start_quick_tunnel(self) -> str | None:
        """Start a quick-tunnel (random ``*.trycloudflare.com`` URL).

        Spawns ``cloudflared tunnel --url`` and parses its stderr for
        the assigned URL.  If the URL never appears in stderr (e.g.
        log format changed across cloudflared versions), falls back to
        polling the spawned process's own metrics ``/quicktunnel``
        endpoint.  Only that port is asked: a machine-wide scan of
        cloudflared metrics ports can answer with a FOREIGN daemon's
        tunnel while ours is still registering, and that URL would
        then be recorded under our pid and advertised as ours.

        Returns:
            The public ``https://`` URL, or ``None`` on failure.
        """
        self._spawn_cloudflared(
            ["--url", self._local_url],
        )
        assert self._tunnel_proc is not None
        assert self._tunnel_metrics_port is not None
        rate_limit_flag = [False]
        url = _read_url_from_stderr(
            self._tunnel_proc, _parse_quick_tunnel_url, timeout=30,
            rate_limit_flag=rate_limit_flag,
        )
        if not url:
            for _ in range(20):
                if self._tunnel_proc.poll() is not None:
                    break
                url = _query_quicktunnel_hostname(self._tunnel_metrics_port)
                if url:
                    break
                time.sleep(1)
        if url:
            _save_cloudflared_pidfile(
                self._tunnel_proc.pid, self._tunnel_metrics_port, url,
            )
            return url
        if rate_limit_flag[0]:
            self._tunnel_rate_limited = True
            logger.warning(
                "cloudflared reported HTTP 429 / Cloudflare error "
                "1015 — Cloudflare is rate-limiting "
                "trycloudflare.com quick-tunnels for this egress IP",
            )
        self._terminate_unadvertised_tunnel()
        return None

    def _terminate_unadvertised_tunnel(self) -> None:
        """Terminate a still-live cloudflared whose URL was not discovered.

        Left running (F4-11), the watchdog would see a healthy tunnel
        once it registers (now or later), whose public URL is never
        advertised (only the local URL is), and never retry discovery
        or restart it.  Terminated, the watchdog's next tick starts a
        fresh tunnel.  A cloudflared that already exited is left for
        the watchdog's dead-process branch.
        """
        if self._tunnel_proc is not None and self._tunnel_proc.poll() is None:
            logger.warning(
                "cloudflared started but its URL could not be "
                "discovered; terminating it so the watchdog can start "
                "a fresh tunnel",
            )
            self._terminate_tunnel_proc()

    def _start_named_tunnel(self) -> str | None:
        """Start a named tunnel using :attr:`tunnel_token`.

        The tunnel hostname is configured in the Cloudflare Zero Trust
        dashboard separately from the token.  Some ``cloudflared``
        builds echo the public hostname during startup (which
        :func:`_parse_named_tunnel_url` extracts) and some do not.
        When no hostname appears in logs but the tunnel reports a
        registered connection, :attr:`tunnel_url` is returned (or a
        sentinel string when no URL was pre-configured).

        Returns:
            The discovered or configured ``https://`` URL, the legacy
            sentinel string, or ``None`` if the subprocess exits, or
            stops logging, before registering (a still-live one is
            terminated, as in :meth:`_start_quick_tunnel`).
        """
        self._spawn_cloudflared(["run", "--token", self.tunnel_token or ""])
        assert self._tunnel_proc is not None
        url = _read_url_from_stderr(
            self._tunnel_proc,
            partial(_parse_named_tunnel_url, configured_url=self.tunnel_url),
            timeout=30,
        )
        if not url:
            self._terminate_unadvertised_tunnel()
            return None
        if self._tunnel_metrics_port is not None:
            _save_cloudflared_pidfile(
                self._tunnel_proc.pid, self._tunnel_metrics_port, url,
            )
        return url

    def _start_tunnel_check(self) -> None:
        """Run the tunnel check in the background unless one is in flight.

        The watchdog's tick, and a Settings sheet that changed the
        tunnel's settings (:meth:`_request_tunnel_switch`).
        """
        if self.use_tunnel and (
            self._tunnel_check_task is None or self._tunnel_check_task.done()
        ):
            self._tunnel_check_task = asyncio.create_task(_logged(
                self._tunnel_checks(), "Watchdog tunnel check error",
            ))

    async def _tunnel_checks(self) -> None:
        """Check the tunnel, and again while a switch was asked for meanwhile.

        A Settings sheet's request that arrives while a check runs is
        thus honoured as that check ends, not at the watchdog's next
        tick.  Each check clears the request it honours before it
        reads the settings (:meth:`_switch_tunnel`), so this ends.
        """
        await self._check_and_restart_tunnel()
        while self._tunnel_switch_wanted and not self._shutdown_initiated:
            await self._check_and_restart_tunnel()

    def _request_tunnel_switch(self) -> None:
        """Have the running tunnel replaced by the one the settings name, now.

        On the event loop, when a Settings sheet stored another
        tunneling mode or its user signed in to the tunnel server
        (:meth:`_switch_tunnel_from_thread` marked the request).  The
        tunnel check does the work (:meth:`_switch_tunnel`); it is
        started here once the watchdog runs (before that
        :meth:`_setup_server` is starting the first tunnel itself, and
        starts the check when that start has ended).  The client of
        another provider is stopped at once: the start that waits for
        it (a tunnel server's client waits a quarter of an hour for a
        sign-in that nobody gives it any more) then gives up now.
        """
        backend = self._tunnel_backend
        if backend is not None:
            asyncio.get_running_loop().run_in_executor(None, backend.stop)
        if self._watchdog_task is not None:
            self._start_tunnel_check()

    def _switch_tunnel_from_thread(self) -> None:
        """Ask for :meth:`_request_tunnel_switch` from a worker thread.

        The thread answers a command of the Settings sheet or follows a
        sign-in that one started, so the server has started.  The
        request is marked here, at once: no :meth:`_tunnel_status`
        built from now on names the tunnel that is to be replaced.
        """
        self._tunnel_switch_wanted = True
        loop = self._loop
        assert loop is not None
        with contextlib.suppress(RuntimeError):  # the loop closed meanwhile
            loop.call_soon_threadsafe(self._request_tunnel_switch)

    async def _switch_tunnel(self) -> None:
        """Stop the running tunnel and adopt the one the settings name.

        The public URL of the tunnel that runs is withdrawn from the
        pages and the URL file first: it is about to reach nothing.
        Only then is the request cleared (:meth:`_tunnel_status` goes
        on naming no URL), and before the settings are read: a request
        made from here on is one more switch (:meth:`_tunnel_checks`).
        The tunnel is then stopped, ``cloudflared`` (one adopted from
        an earlier daemon too) or the client of another provider, and
        the named tunnel's token and address are read anew with the
        mode (:meth:`_read_tunnel_settings`).  The tunnel check
        that called this starts the new tunnel as it restarts one
        that died, without the retry backoff the old one had earned.
        """
        await self._show_tunnel_url(None)
        self._tunnel_switch_wanted = False
        backend = self._tunnel_backend
        if backend is not None:
            await asyncio.to_thread(backend.stop)
        await asyncio.to_thread(self._terminate_tunnel_proc, True)
        self._reset_tunnel_backoff_state()
        await self._read_tunnel_settings()

    async def _read_tunnel_settings(self) -> None:
        """Hold the tunnel that the settings name now as the one this server runs.

        The named tunnel's token and address
        (:func:`_resolve_tunnel_settings`) and the client of another
        provider (:func:`_configured_tunnel_backend`) are read anew.
        No tunnel is stopped or started here: :meth:`_switch_tunnel`
        stopped the one that ran, and a server that starts
        (:meth:`_may_start_first_tunnel`) runs none yet.
        """
        self.tunnel_token, self.tunnel_url = await asyncio.to_thread(_resolve_tunnel_settings)
        backend = self._tunnel_backend = await asyncio.to_thread(_configured_tunnel_backend)
        if backend is not None:
            backend.notify = self._post_tunnel_login
        logger.info(
            "The tunnel's settings changed; switching to %s",
            "cloudflared" if backend is None else backend.provider,
        )

    def _runs_free_tunnel(self) -> bool:
        """Whether the tunnel this server runs is the free Cloudflare one, a quick tunnel.

        Of the settings as the server last read them
        (:meth:`_read_tunnel_settings`): it holds no client of another
        provider and no token of a named tunnel
        (:meth:`_start_tunnel`).  The free tunnel is the only one that
        runs while nobody is signed in (:func:`_tunnel_refusal`).
        """
        return self._tunnel_backend is None and not self.tunnel_token

    async def _may_start_first_tunnel(self) -> bool:
        """Whether the starting server, which has a remote password, may bring up its first tunnel.

        Somebody is signed in, or the tunnel is the free one that its
        owner turned on with the remote password alone
        (:func:`tunnel_backends.may_publish
        <kiss.server.tunnel_backends.may_publish>`).  A Settings sheet
        may have changed the tunnel's settings since the server was
        built, while it waited for the password that the same sheet
        then stored: they are read anew first
        (:meth:`_read_tunnel_settings`), so that the first tunnel is
        the one they name.  Started from the settings as they were
        (the user's own Cloudflare tunnel, say), it was up for nobody
        until the switch that the sheet had asked for replaced it by
        the free one its owner had chosen.  The choice is stored a
        moment before that switch is asked for
        (:meth:`_set_tunnel_mode`): settings that name another tunnel
        while the choice stands are older than it, and are read anew
        as well.
        """
        while True:
            if self._tunnel_switch_wanted:
                # Cleared before the settings are read, as by
                # ``_switch_tunnel``: a request made from here on is
                # one more switch, which the tunnel check makes.
                self._tunnel_switch_wanted = False
                await self._read_tunnel_settings()
            free = self._runs_free_tunnel()
            if await asyncio.to_thread(tunnel_backends.may_publish, free):
                return True
            if free or not await asyncio.to_thread(tunnel_backends.password_only):
                return False
            await self._read_tunnel_settings()

    async def _check_and_restart_tunnel(self) -> None:
        """Check tunnel health and restart if dead or deregistered.

        Called periodically by :meth:`_watchdog`.  Detects two failure
        modes:

        1. **Process dead** — ``cloudflared`` exited (e.g. macOS
           killed it during sleep).  Detected via ``poll()``.
        2. **Process alive but tunnel deregistered** — Cloudflare's
           edge dropped this tunnel's registration so the public
           hostname stops resolving (NXDOMAIN), but the local
           subprocess keeps retrying ``register_connection``.
           Detected by polling the ``/ready`` metrics endpoint for
           ``readyConnections > 0``; after
           :data:`_TUNNEL_UNHEALTHY_LIMIT_NAMED` (named tunnel) or
           :data:`_TUNNEL_UNHEALTHY_LIMIT_QUICK` (quick tunnel)
           consecutive zero-ticks the subprocess is force-terminated.

        During the first :data:`_TUNNEL_STARTUP_GRACE` seconds the
        metrics check is skipped (``readyConnections=0`` is expected
        while the tunnel is registering).  Failed (re)starts schedule
        an exponentially-growing backoff via :attr:`_tunnel_next_retry`
        so the watchdog stops hammering Cloudflare when rate-limited.
        """
        if self._shutdown_initiated:
            # The daemon is going down.  The SIGTERM path has already
            # detached the tunnel (bookkeeping says "no tunnel"), so a
            # watchdog tick landing in the shutdown window would
            # otherwise spawn a fresh cloudflared — orphaning it or
            # rotating the public URL for nothing.
            return
        if self._tunnel_switch_wanted:
            # The tunnel of the new settings is then started below, as
            # one that died is.
            await self._switch_tunnel()
        proc = self._tunnel_proc
        adopted_pid = self._tunnel_adopted_pid

        if proc is not None and proc.poll() is not None:
            logger.info(
                "cloudflared tunnel process died (rc=%s), restarting…",
                proc.returncode,
            )
            await asyncio.to_thread(self._terminate_tunnel_proc)
            proc = None

        if adopted_pid is not None and not _is_pid_alive(adopted_pid):
            logger.info(
                "Adopted cloudflared (pid=%d) is gone; restarting…",
                adopted_pid,
            )
            # An adopted tunnel never coexists with an own ``Popen``
            # (adoption happens only at start-up, a spawn clears the
            # adopted pid), so the full reset is exact here.
            self._reset_tunnel_proc_state()
            adopted_pid = None

        refusal = await asyncio.to_thread(_tunnel_refusal, self._runs_free_tunnel())
        if self._shutdown_initiated:
            # Shutdown may have started while the settings read was in
            # flight (the guard at the top of this method ran before
            # the flag was set) and detached the tunnel for the next
            # daemon to adopt.  Acting on the pre-read snapshot now
            # would wrongly withdraw the URL of a deliberately
            # surviving tunnel.
            return
        backend = self._tunnel_backend
        if refusal:
            if backend is not None and backend.is_alive():
                # The same reasoning as for cloudflared below.
                logger.warning(
                    "%s; stopping the %s "
                    "tunnel so the public URL stops reaching this server.",
                    refusal, backend.provider,
                )
                await asyncio.to_thread(backend.stop)
            if (
                self._tunnel_proc is not None
                or self._tunnel_adopted_pid is not None
            ):
                # The password was cleared (or the user signed out)
                # while a tunnel was live.
                # Refusing (re)starts is not enough: the running
                # cloudflared keeps the public URL resolving to this
                # server over loopback, where the empty password
                # authenticates — so the tunnel itself must go.
                logger.warning(
                    "%s; terminating the "
                    "live cloudflared tunnel so the public URL stops "
                    "reaching this server.",
                    refusal,
                )
                await asyncio.to_thread(self._terminate_tunnel_proc, True)
            if self._current_tunnel_url():
                # Also withdraw a stale public URL left behind by a
                # tunnel that died on its own (the dead-proc cleanup
                # above deliberately leaves the URL for a replacement
                # tunnel to overwrite — but with no password or no
                # sign-in there will never be a replacement).
                await self._publish_tunnel_url(None)
            return

        # Taken after the awaits above so the backoff, grace and cooldown
        # arithmetic does not use a clock reading that is seconds old.
        now = time.monotonic()
        # Another provider's tunnel is its client process: restarted
        # when that is not running, and none of the cloudflared probes
        # below apply to it (it has no metrics port).
        if proc is None and adopted_pid is None and (backend is None or not backend.is_alive()):
            if now >= self._tunnel_next_retry:
                await self._restart_tunnel_url()
            return

        if now >= self._ntfy_next_retry:
            # No-op unless the tunnel's URL is still to be announced; a
            # post takes its time, so the clock is read again after it.
            await self._post_url_if_changed()
            now = time.monotonic()
        if (
            self._tunnel_started_at is not None
            and now - self._tunnel_started_at < _TUNNEL_STARTUP_GRACE
        ):
            return
        if self._tunnel_metrics_port is None:
            return

        assert self._loop is not None
        healthy = await self._loop.run_in_executor(
            None, _probe_tunnel_ready, self._tunnel_metrics_port,
        )
        if healthy is None:
            return
        if healthy:
            self._tunnel_unhealthy_ticks = 0
            if (
                self._tunnel_force_restart_count > 0
                and self._tunnel_started_at is not None
                and now - self._tunnel_started_at
                    > _TUNNEL_FORCE_RESTART_RESET_AFTER_HEALTHY
            ):
                self._tunnel_force_restart_count = 0
                self._tunnel_force_restart_next_allowed = 0.0
            return

        self._tunnel_unhealthy_ticks += 1
        unhealthy_limit = (
            _TUNNEL_UNHEALTHY_LIMIT_NAMED
            if self.tunnel_token
            else _TUNNEL_UNHEALTHY_LIMIT_QUICK
        )
        logger.info(
            "cloudflared tunnel reports zero ready edge connections "
            "(tick %d/%d on metrics port %d)",
            self._tunnel_unhealthy_ticks,
            unhealthy_limit,
            self._tunnel_metrics_port,
        )
        if self._tunnel_unhealthy_ticks < unhealthy_limit:
            return

        if now < self._tunnel_force_restart_next_allowed:
            remaining = int(self._tunnel_force_restart_next_allowed - now)
            logger.info(
                "cloudflared tunnel still reports zero ready edge "
                "connections, but a force-restart was attempted "
                "recently; deferring the next force-restart for "
                "~%ds (consecutive force-restarts: %d)",
                remaining,
                self._tunnel_force_restart_count,
            )
            return

        logger.warning(
            "cloudflared tunnel appears deregistered from Cloudflare's "
            "edge (readyConnections=0 for %d ticks); force-restarting",
            self._tunnel_unhealthy_ticks,
        )
        await asyncio.to_thread(self._terminate_tunnel_proc, True)
        # The forced termination may have waited out the SIGTERM grace.
        now = time.monotonic()
        self._tunnel_force_restart_count += 1
        cooldown = min(
            _TUNNEL_FORCE_RESTART_COOLDOWN_INITIAL
                * (2 ** (self._tunnel_force_restart_count - 1)),
            _TUNNEL_FORCE_RESTART_COOLDOWN_MAX,
        )
        self._tunnel_force_restart_next_allowed = now + cooldown
        if now >= self._tunnel_next_retry:
            await self._restart_tunnel_url()

    async def _publish_tunnel_url(self, tunnel_url: str | None) -> None:
        """Advertise *tunnel_url* (``None``: the local URL only) everywhere.

        Sets :attr:`_active_url`, rewrites ``$KISS_HOME/remote-url.json``
        from it (see :meth:`_write_url_file_sync` for why the state is
        updated first), broadcasts ``remote_url`` to every connected
        client, has the registered machines told a tunnel URL
        (:meth:`_announce_tunnel_url`) and posts the URL to ntfy when
        it changed.  The one publication path of the start-up bind,
        the watchdog's tunnel restart and the withdrawal after the
        ``remote_password`` was cleared while a tunnel was live.

        Args:
            tunnel_url: The public tunnel URL, or ``None`` when there
                is no tunnel (the local URL is advertised instead).
        """
        await self._show_tunnel_url(tunnel_url)
        if tunnel_url:
            self._announce_tunnel_url()
        await self._post_url_if_changed()

    def _announce_tunnel_url(self) -> None:
        """Have the registered machines told the tunnel URL just published, in the background.

        They hold the address this machine had when they registered
        it, or none (:func:`kiss.agents.sorcar.machines.announce`).  A
        machine that is down answers no dial for seconds, so the
        publication does not wait for them.  One announcement runs at
        a time and names the URL that is published when it starts.
        When a URL is published while one runs, another follows it:
        the machines are told the newest URL last, and one that was
        replaced before its turn came is not announced.
        """
        self._announce_wanted = True
        if self._announce_task is None or self._announce_task.done():
            self._announce_task = asyncio.create_task(self._announce_tunnel_urls())

    async def _announce_tunnel_urls(self) -> None:
        """Announce the tunnel URL until none was published since the last announcement began."""
        while self._announce_wanted:
            self._announce_wanted = False
            try:
                told = await asyncio.to_thread(machines.announce)
            except (machines.MachineError, OSError) as exc:
                logger.info("The registered machines were not told the tunnel URL: %s", exc)
                continue
            if told:
                logger.info("Told the tunnel URL to the machines %s", ", ".join(told))

    async def _show_tunnel_url(self, tunnel_url: str | None) -> None:
        """Advertise *tunnel_url* to the pages and the URL file, not to ntfy.

        :meth:`_publish_tunnel_url` without the post.  Alone it
        withdraws the URL of a tunnel that :meth:`_switch_tunnel`
        stopped: the board is told the next tunnel's URL, not the
        local one in between.

        Args:
            tunnel_url: As for :meth:`_publish_tunnel_url`.
        """
        self._active_url = tunnel_url or self._local_url
        await asyncio.to_thread(self._write_url_file_sync)
        await self._broadcast_remote_url(self._active_url)

    async def _restart_tunnel_url(self) -> None:
        """Start a fresh tunnel and publish the outcome.

        Always publishes (even on failure, so a stale URL does not
        linger in the URL file): see :meth:`_publish_tunnel_url`.  On
        failure schedules an exponential backoff via
        :attr:`_tunnel_next_retry`.

        Nothing is started, and nothing that came up is published,
        once a Settings sheet asked for another tunnel
        (:attr:`_tunnel_switch_wanted`): the check that got here had
        read the settings before that, and the one that follows it
        (:meth:`_tunnel_checks`) stops this tunnel and starts the one
        asked for.  Started all the same, the old tunnel kept the
        switch waiting until it was up (a client that asks for a
        sign-in: a quarter of an hour) and had its URL told first.
        """
        if self._shutdown_initiated or self._tunnel_switch_wanted:
            # Closes the race where a watchdog tick already past its
            # own shutdown guard reaches here after the SIGTERM path
            # detached the tunnel: spawning a fresh cloudflared now
            # would orphan it or needlessly rotate the public URL.
            return
        tunnel_url = await self._start_tunnel_on_a_thread_of_its_own()
        if self._shutdown_initiated or self._tunnel_switch_wanted:
            # Shutdown began while the tunnel start was in flight (the
            # entry guard above ran before the flag was set): publish
            # nothing from a dying process.  The fresh cloudflared
            # stays in ``_tunnel_proc`` for the shutdown path that owns
            # the decision: the sigterm thread / ``start()``'s
            # ``finally`` detach it (a spawn landing after their detach
            # hands itself over under ``_tunnel_lock``), ``stop_async``
            # and ``start_async``'s rollback kill it.  Detaching here
            # hid it from ``stop_async``'s ``_stop_tunnel`` and leaked
            # it past the stopped server.
            return
        if tunnel_url:
            logger.info("Tunnel restarted: %s", tunnel_url)
            self._tunnel_failure_count = 0
            self._tunnel_next_retry = 0.0
            self._tunnel_rate_limited = False
        else:
            self._tunnel_failure_count += 1
            if self._tunnel_rate_limited:
                delay = _rate_limit_backoff_seconds()
                self._tunnel_rate_limited = False
                logger.warning(
                    "cloudflared rate-limited (HTTP 429 / error 1015) "
                    "on attempt %d; backing off %ds (long cooldown) "
                    "to let Cloudflare's per-IP quota clear",
                    self._tunnel_failure_count,
                    delay,
                )
            else:
                delay = _tunnel_backoff_delay(self._tunnel_failure_count)
                logger.warning(
                    "Failed to restart tunnel (attempt %d); "
                    "backing off %ds",
                    self._tunnel_failure_count,
                    delay,
                )
            self._tunnel_next_retry = time.monotonic() + delay
        await self._publish_tunnel_url(tunnel_url)

    def _terminate_tunnel_proc(self, kill_adopted: bool = False) -> None:
        """Terminate ``_tunnel_proc`` and reset per-process state.

        Resets :attr:`_tunnel_proc`, :attr:`_tunnel_metrics_port`,
        :attr:`_tunnel_started_at`, :attr:`_tunnel_unhealthy_ticks`,
        and :attr:`_tunnel_adopted_pid` (via
        :meth:`_reset_tunnel_proc_state`) so the next restart starts
        cleanly.  Leaves
        :attr:`_active_url` and the URL file alone so the file is not
        removed before a replacement tunnel writes its own URL.  The
        stderr pipe of the process is closed by its reader, at the EOF
        this brings about (:func:`_stderr_reader_loop`).

        When *kill_adopted* is False (default — used on graceful
        kiss-web shutdown) and the current tunnel was *adopted* from a
        previous kiss-web, this method leaves the adopted cloudflared
        running so the next kiss-web can re-adopt it (this is the core
        of how the public URL survives kiss-web restarts).

        When *kill_adopted* is True (used by the unhealthy-tunnel
        watchdog before respawning a replacement), the adopted pid is
        sent SIGTERM, then SIGKILL after a short grace period if it is
        still alive, and the pidfile is removed.
        """
        proc = self._tunnel_proc
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    # Keep shutdown bounded, but retain ownership until
                    # a delayed SIGKILL can take effect and be reaped.
                    threading.Thread(
                        target=proc.wait,
                        name=f"kiss-cloudflared-reaper-{proc.pid}",
                        daemon=True,
                    ).start()
            _unlink_cloudflared_pidfile(proc.pid)
        elif kill_adopted and self._tunnel_adopted_pid is not None:
            # An adopted pid came from the pidfile of a PREVIOUS
            # process, so unlike the self-spawned ``proc`` above it
            # may have been recycled for an unrelated process since
            # adoption: the helper verifies the identity before every
            # signal.  Off the loop (the watchdog's to_thread), so the
            # longer grace costs nothing.
            _terminate_declined_cloudflared(self._tunnel_adopted_pid, grace_s=5.0)
        self._reset_tunnel_proc_state()

    async def _ping_one_ws(self, ws: ServerConnection) -> None:
        """Send a ping to a single WebSocket client, closing if stale.

        A client that answers the protocol-level ping is then sent an
        application-level ``{"type": "heartbeat"}`` frame.  The browser
        answers pings inside its network stack, invisible to page
        JavaScript, so this frame is the only regular proof of life
        the webapp's WebSocket transport (``media/transport.js``) can
        observe: a page that sees no frame at all for 45 s treats its
        socket as half-open and reconnects.

        Every step is bounded.  ``Connection.ping`` waits for the
        transport to drain before it returns the pong waiter, so a
        peer that stopped reading (full socket buffers behind a
        half-open connection) held this coroutine, and with it the
        whole watchdog tick, until some other frame's
        :meth:`WebPrinter._timed_send` happened to abort the peer —
        forever on an idle daemon.  The ping frame gets the tolerance
        every frame gets (:attr:`WebPrinter._send_timeout`), the pong
        :data:`_WS_PING_TIMEOUT` — both as no-progress deadlines
        (:func:`_await_while_draining`): the ping sits in the TCP
        stream behind the transcript parts queued ahead of it and its
        pong cannot arrive before the peer has read those, so an
        absolute deadline dropped a peer on a slow link that was
        taking the transcript the whole time (audit 2026-11-01).  Nor
        does the pong's deadline run while the daemon itself is not
        reading the connection (:data:`_RECEIVE_QUEUE_FRAMES`): the
        pong waits in the socket then.  Any failure aborts the
        transport, which ends the connection's handler; ``close()``
        would wait for the same drain.

        The heartbeat is queued like any other frame
        (:meth:`WebPrinter._schedule_send`): it takes its place in the
        connection's send FIFO behind the frames already in flight and
        :meth:`WebPrinter._timed_send` drops the peer if its own send
        stalls.  Waiting for it here under :data:`_WS_PING_TIMEOUT`
        used to abort a live client that had just answered the ping
        whenever a large replay (one frame may be tens of megabytes)
        was still draining ahead of it.

        The heartbeat frame goes only to a socket the printer has
        registered (:meth:`WebPrinter.add_client`, which runs after
        ``auth_ok`` was written): a tick landing in the window between
        the WebSocket handshake and ``auth_ok`` used to queue a
        heartbeat ahead of the ``auth`` answer, which a client reading
        one frame took for a refusal.  The protocol-level ping still
        covers every connection, so an unauthenticated peer that went
        away is still closed.
        """
        transport = ws.transport
        try:
            pong = await _await_while_draining(
                transport, ws.ping(), self._printer._send_timeout,
            )
            await _await_while_draining(transport, pong, _WS_PING_TIMEOUT, reply=True)
            if ws in self._printer._pending_sends:
                self._printer._schedule_send(ws, _WS_HEARTBEAT_FRAME)
        except Exception:
            transport.abort()

    async def _check_for_update(self) -> None:
        """Poll PyPI and broadcast an ``update_available`` event.

        Fetches the latest ``kiss-agent-framework`` version (in a
        background executor so the blocking ``urllib`` call cannot
        stall the asyncio loop), caches it on ``self._latest_version``,
        and broadcasts an ``update_available`` event of the form
        ``{"type": "update_available", "available": bool,
            "latest": str, "current": str}`` to every connected client.

        Called both at startup and periodically by
        :meth:`_version_check_loop`.
        """
        loop = self._loop
        assert loop is not None
        latest = await loop.run_in_executor(None, _fetch_latest_version)
        if not latest:
            return
        self._latest_version = latest
        await self._broadcast_update_available()

    async def _version_check_loop(self) -> None:
        """Run :meth:`_check_for_update` every hour.

        The very first check runs immediately so clients learn about
        a pending upgrade as soon as the daemon starts, instead of
        waiting an entire hour for the first tick.
        """
        while True:
            try:
                await self._check_for_update()
            except Exception:
                logger.debug("Version check failed", exc_info=True)
            await asyncio.sleep(_VERSION_CHECK_INTERVAL)

    async def _history_archive_loop(self) -> None:
        """Move the chats nobody used for a month out of the history, once a day.

        ``history.db`` and ``events.db`` hold the chats of the last
        :data:`history_archive.LIVE_DAYS
        <kiss.agents.sorcar.history_archive.LIVE_DAYS>` days; the older
        ones go to ``history.old.db`` and ``events.old.db``
        (:func:`history_archive.run
        <kiss.agents.sorcar.history_archive.run>`), which only a search
        of the prompts reads.  The first look is made
        :data:`_HISTORY_ARCHIVE_FIRST_S` after the daemon started, not
        while its clients connect, and one every
        :data:`_HISTORY_ARCHIVE_CHECK_S` after: a look within a day of
        the last pass that archived what was due does nothing, so a
        daemon that is restarted often archives daily all the same,
        and so do several daemons on one history, one of them at a time.

        A pass moves the chats that became due since the last one, on
        a worker thread, a chat at a time; the server stopping ends it
        after the chat at hand (``_history_archive_stop``), and the
        next pass goes on from there.
        """
        delay = _HISTORY_ARCHIVE_FIRST_S
        while True:
            await asyncio.sleep(delay)
            delay = _HISTORY_ARCHIVE_CHECK_S
            try:
                await asyncio.to_thread(
                    history_archive.run, None, self._history_archive_stop,
                    history_archive.RUN_EVERY_S,
                )
            except Exception:
                logger.warning("History archive pass failed", exc_info=True)

    async def _machines_registry_watch(self) -> None:
        """Push the machine list to every client when the registry file changes.

        ``$KISS_HOME/machines.json`` is written by this daemon's own
        ``machineAction`` and, from other processes, by a ``/machine
        add`` task or the CLI.  Its size and mtime are read every
        :data:`MACHINES_REGISTRY_POLL_SECONDS`.  A change after the
        first look first retires this daemon's cached links to every
        machine whose entry changed or vanished
        (another process's write sweeps only that process's;
        :func:`~kiss.agents.sorcar.machines.close_links` may wait for a
        dial, so it runs on a worker thread) and shuts out the links
        of the machines that are no longer registered
        (:meth:`_drop_unregistered_links`), then sends a ``machines``
        reply (pinged anew) to every connection, so each surface's
        machine drop-down lists a new machine without waiting for its
        own poll (:meth:`_push_changed_registry`).  When that takes
        longer than :data:`MACHINES_LISTING_GRACE_SECONDS` (the ping of
        a machine that does not answer, a link that waits for its
        dial), the registry is first sent as it is, without the pings:
        the drop-downs do not wait for a machine that hangs.  Nor does
        the watch: it looks at the file again while the pings go on,
        and a change it finds then ends them (their list would be of
        the registry before it) and is pushed in turn.

        How soon the watch sends a change: after the poll and at most
        the grace.  It does not look at the file while it waits out
        the grace, so a second change made then is sent a poll and a
        grace after that wait.
        """
        seen = file_stamp(machines.machines_file())
        pinged: asyncio.Future[None] | None = None
        try:
            while True:
                await asyncio.sleep(MACHINES_REGISTRY_POLL_SECONDS)
                try:
                    stamp = file_stamp(machines.machines_file())
                    if stamp == seen:
                        continue
                    seen = stamp
                    if pinged is not None:
                        pinged.cancel()
                    pinged = asyncio.ensure_future(self._push_changed_registry())
                    done, _pending = await asyncio.wait(
                        {pinged}, timeout=MACHINES_LISTING_GRACE_SECONDS,
                    )
                    if not done:
                        await self._server_api.broadcast_machine_listing()
                except Exception:
                    logger.debug("machines registry watch failed", exc_info=True)
        finally:
            # A watch cancelled (the daemon stops) leaves no push
            # running behind it.
            if pinged is not None:
                pinged.cancel()

    async def _push_changed_registry(self) -> None:
        """Retire the links the registry no longer has and push the pinged list.

        Runs beside the registry watch, which does not wait for it:
        what fails here is logged here.
        """
        try:
            await asyncio.to_thread(_close_unregistered_links)
            await self._drop_unregistered_links()
            await self._server_api.broadcast_machines()
        except Exception:
            logger.debug("machines registry push failed", exc_info=True)

    async def _user_settings_watch(self) -> None:
        """Watch, while the daemon runs, who may use this machine besides its owner.

        Nobody may use the machine of this daemon but its owner: there
        is nothing to watch, and the watch ends at once.  A subclass
        that serves several users watches the settings that say who
        they are.
        """

    async def _watchdog(self) -> None:
        """Unified periodic watchdog (runs every :data:`TUNNEL_CHECK_INTERVAL`).

        Each tick performs nine checks:

        1. **Tunnel health** — if the ``cloudflared`` process died
           (e.g. macOS killed it during sleep), restart it.
        2. **URL-file presence** — re-write ``$KISS_HOME/remote-url.json``
           if it has been removed (e.g. by a developer's pytest run
           that touches the real file, or by an unrelated cleanup).
           Without this ``kiss-web --url`` cannot discover the active
           URL.
        3. **IP change** — if the host's network addresses changed
           (WiFi switch, DHCP renewal, VPN): in direct-LAN mode
           (``use_tunnel=False``) initiate a graceful shutdown so the
           daemon manager restarts the process on the new address; in
           tunnel mode only log the change — ``cloudflared``
           re-registers with the edge automatically, so no restart is
           needed.
        4. **Loopback alias** — on macOS, retry binding
           ``127.0.0.1:port`` while another process (typically a VS
           Code forwarded port) holds it; see
           :meth:`_bind_loopback_alias`.
        5. **WebSocket ping** — send a ping to every connected client
           and close connections that fail to respond within
           :data:`_WS_PING_TIMEOUT` seconds.
        6. **Windowless app** — on macOS, quit the standalone app's
           browser that has run for several ticks with neither its
           popup window connected nor a window on screen
           (:func:`standalone_app.sweep_windowless_app`): the popup
           closed while no daemon could see it, and a click on the
           app's icon would open an empty browser window.
        7. **Sleep** — drop the cached links to the
           registered machines once the host has slept
           (:func:`machines.forget_after_sleep`): they are dead, and a
           request would otherwise hang on one and back the machine
           off.
        8. **TLS certificate** — re-issue and hot-load the
           auto-generated server certificate when the LAN IPs changed
           or it is expiring (:meth:`_refresh_tls_cert`).
        9. **Guests** — what a daemon that serves guests keeps for
           them is looked after (:meth:`_watchdog_guests`).
        """
        while True:
            await asyncio.sleep(TUNNEL_CHECK_INTERVAL)
            # Single-flight background task, like the TLS refresh
            # below: a restart spawns cloudflared and waits up to 30 s
            # for its URL (longer when the edge rate-limits), and run
            # inline it held the tick, and the heartbeat ping at its
            # end, past the 45 s after which every idle page drops its
            # socket and reconnects.
            self._start_tunnel_check()
            try:
                await asyncio.to_thread(self._watchdog_check_url_file)
            except Exception:
                logger.debug("Watchdog URL-file check error", exc_info=True)
            try:
                ips = await asyncio.to_thread(_get_local_ips)
                if self._watchdog_check_ip_change(ips):
                    return
            except Exception:
                logger.debug("Watchdog IP check error", exc_info=True)
            try:
                await self._watchdog_reclaim_loopback()
            except Exception:
                logger.debug("Watchdog loopback reclaim error", exc_info=True)
            # A tick after a sleep drops the links to
            # the registered machines (dead since the sleep) before a
            # request hangs on one; see machines.forget_after_sleep.
            try:
                await asyncio.to_thread(machines.forget_after_sleep)
            except Exception:
                logger.debug("Watchdog sleep check error", exc_info=True)
            # Single-flight background task: re-issuing a certificate
            # (key generation, signing, lock wait) must not delay the
            # tick and the IP-change restart decision above.
            if self._tls_refresh_task is None or self._tls_refresh_task.done():
                self._tls_refresh_task = asyncio.create_task(_logged(
                    self._refresh_tls_cert(),
                    "Could not re-issue the TLS server certificate",
                    logging.WARNING,
                ))
            try:
                await self._watchdog_ping_clients()
            except Exception:
                logger.debug("Watchdog WS ping error", exc_info=True)
            try:
                await self._watchdog_guests()
            except Exception:
                logger.debug("Watchdog guests check error", exc_info=True)
            if sys.platform != "darwin":
                continue
            try:
                if await asyncio.to_thread(
                    standalone_app.sweep_windowless_app, standalone_app.macos_bundle_path(),
                ):
                    logger.info("Quit the standalone app's browser: its window is closed")
            except Exception:
                logger.debug("Watchdog app sweep error", exc_info=True)

    def _make_machine_inbox(self) -> Path | None:
        """Return the inbox of this daemon's home for machines, made when missing.

        That it is there tells a login that this daemon answers it, so
        it is made before the endpoint file that a login finds the
        daemon by (:meth:`_bind_listeners`).  A home that cannot have
        one is logged, and this daemon is then added by URL only.
        Blocking.

        Returns:
            The inbox, or ``None`` for a home that cannot have one.
        """
        try:
            return machine_inbox.inbox(machine_home())
        except OSError:
            logger.warning("This daemon has no inbox for machines", exc_info=True)
            return None

    async def _watch_machine_inbox(self, folder: Path) -> None:
        """Answer the enrolment requests that logins of this account leave in the inbox.

        A machine that adds this one over ssh (``/machine add
        user@host`` on the other daemon) logs in to this account, puts
        its request into the inbox of this daemon's home
        (:mod:`kiss.agents.sorcar.machine_inbox`) and waits there for
        the reply.  The inbox is looked at every
        :data:`MACHINE_INBOX_POLL` seconds, and again at once after a
        request was answered (:meth:`_answer_machine_inbox`).
        Polling rather than a signal from the login: a signal sent to a
        daemon that predates the handler, or to a pid reused since a
        stale endpoint file was written, would kill it.

        A request is one piece of work, which a stop of this daemon
        waits for once it listens no more and is no longer advertised:
        the request is out of the inbox, where no later daemon finds
        it, so it is answered first.  One request at most, however
        many wait (an enrolment waits up to a minute for the registry
        of machines, three times as long as a login waits for its
        reply): the others stay in the inbox for the next daemon, as
        does what a login leaves afterwards.  That minute is spent on a
        worker of the watcher's own.

        Args:
            folder: The inbox (:meth:`_make_machine_inbox`).
        """
        worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kiss-web-inbox")
        try:
            while True:
                if not await _off_loop_to_the_end(
                    self._answer_machine_inbox, folder, worker=worker,
                ):
                    await asyncio.sleep(MACHINE_INBOX_POLL)
        finally:
            worker.shutdown(wait=False)

    def _answer_machine_inbox(self, folder: Path) -> bool:
        """Carry out and answer the oldest request that waits in the inbox *folder*.  Blocking.

        A daemon that is stopping takes nothing out of the inbox.

        Returns:
            Whether a request was taken: another one may wait.
        """
        taken = None if self._shutdown_initiated else machine_inbox.take_request(folder)
        if taken is None:
            return False
        try:
            machine_inbox.put_reply(folder, taken[0], self._admit_enrolment(taken[1]))
        except Exception:
            logger.warning("Could not answer the inbox for machines", exc_info=True)
        return True

    async def _refresh_tls_cert(self) -> None:
        """Keep the live context's auto-generated certificate current.

        Called every watchdog tick.  The certificate must be re-issued
        when the machine's LAN IPs change (in tunnel mode an IP change
        does not restart the daemon, see :meth:`_watchdog_check_ip_change`,
        and the new ``https://<lan-ip>:PORT`` URL would fail hostname
        verification even on a browser that trusts the local CA) and
        when it is expiring (a daemon that stays up for years must not
        end up serving an expired certificate).  A sibling daemon may
        also have re-issued it.  All three cases reduce to: make the
        pair on disk current for :attr:`_last_ips`
        (:func:`_refresh_local_tls_pair`, off-thread, a no-op when it
        already is) and, when the certificate on disk differs from the
        one loaded, hot-load it (:func:`_reload_local_tls_pair_if_unlocked`,
        on the loop thread).  New handshakes then present the new
        certificate; existing connections are untouched.  Explicit
        ``certfile``/``keyfile`` pairs are never rewritten.
        """
        if self._ssl_certfile or self._ssl_context is None:
            return
        cert_pem = await asyncio.to_thread(_refresh_local_tls_pair, self._last_ips)
        if cert_pem == self._tls_loaded_cert:
            return
        if _reload_local_tls_pair_if_unlocked(self._ssl_context, cert_pem):
            first_load = not self._tls_loaded_cert
            self._tls_loaded_cert = cert_pem
            logger.log(
                logging.DEBUG if first_load else logging.INFO,
                "Reloaded the TLS server certificate (LAN IPs %s)",
                sorted(self._last_ips),
            )

    def _watchdog_check_url_file(self) -> None:
        """Re-write ``$KISS_HOME/remote-url.json`` if it went missing.

        A developer's pytest run that touches the real file, or an
        unrelated cleanup, can remove it; without a re-write the
        installer's ``wait-for-public-url.sh`` and another machine's
        ``machines.py`` probe cannot discover the active URL.
        """
        if not self._url_file.is_file():
            self._write_url_file_sync()
            logger.info(
                "Re-wrote missing URL file %s (tunnel=%s)",
                self._url_file, self._current_tunnel_url(),
            )

    def _watchdog_check_ip_change(self, current_ips: frozenset[str]) -> bool:
        """Detect a debounced local-IP change and initiate a restart.

        Args:
            current_ips: The :func:`_get_local_ips` result, fetched
                off-thread by the watchdog (the probe opens sockets).

        Compares the current :func:`_get_local_ips` result against the
        established baseline in :attr:`_last_ips`, requiring
        :data:`_IP_CHANGE_DEBOUNCE_TICKS` consecutive ticks observing
        the *same* new non-empty set before acting (see the module
        docstring of ``test_web_server_ip_watchdog_debounce.py``).

        Returns:
            True when a restart was initiated (the WSS listener has
            been closed and the watchdog loop must exit); False
            otherwise.
        """
        if not current_ips:
            self._pending_ip_change = None
            self._pending_ip_change_count = 0
        elif current_ips == self._last_ips:
            self._pending_ip_change = None
            self._pending_ip_change_count = 0
        elif not self._last_ips:
            self._last_ips = current_ips
            self._pending_ip_change = None
            self._pending_ip_change_count = 0
            self._republish_urls()
        else:
            if current_ips == self._pending_ip_change:
                self._pending_ip_change_count += 1
            else:
                self._pending_ip_change = current_ips
                self._pending_ip_change_count = 1
            if self._pending_ip_change_count >= _IP_CHANGE_DEBOUNCE_TICKS:
                prev_ips = self._last_ips
                self._last_ips = current_ips
                self._pending_ip_change = None
                self._pending_ip_change_count = 0
                if self.use_tunnel:
                    logger.info(
                        "IP address changed: %s → %s; tunnel "
                        "mode — cloudflared will re-register "
                        "automatically",
                        prev_ips,
                        current_ips,
                    )
                    self._republish_urls()
                else:
                    logger.info(
                        "IP address changed: %s → %s, "
                        "restarting server…",
                        prev_ips,
                        current_ips,
                    )
                    self._close_ws_listeners()
                    return True
        return False

    def _close_ws_listeners(self, remove_endpoint_file: bool = True) -> None:
        """Stop accepting on the wildcard and loopback WSS listeners.

        The listening sockets are closed at once (:func:`_close_listener`);
        callers that must wait for the connections to end
        (:meth:`stop_async`) await ``wait_closed()`` themselves.
        The wildcard server object is kept so its pending
        ``serve_forever()`` observes the close.  Connections still
        sniffing their first byte or in their TLS handshake are not the
        library's yet (``_HeadAwareServerConnection``): their raw
        transports are closed here.

        Args:
            remove_endpoint_file: Also withdraw the local endpoint file
                (inline; the sidecar flock wait is bounded by
                ``local_endpoint._LOCK_TIMEOUT``).  :meth:`stop_async`
                and the rollback of a start pass ``False`` and remove
                it off-loop instead (:meth:`_withdraw_endpoint`).
        """
        if self._ws_server is not None:
            _close_listener(self._ws_server)
        if self._ws_loopback_server is not None:
            _close_listener(self._ws_loopback_server)
        for transport in list(self._sniffing):
            transport.close()
        if remove_endpoint_file:
            # Nothing can connect any more: the endpoint file must not
            # keep advertising this daemon (a rebind publishes a fresh
            # one).
            local_endpoint.remove_endpoint_if_owned(
                self._local_endpoint_file, self._local_token,
            )

    async def _watchdog_ping_clients(self) -> None:
        """Ping every connected WSS client, closing unresponsive ones.

        Delegates the per-connection timeout/close logic to
        :meth:`_ping_one_ws`, run as one task per connection kept in
        :attr:`_ping_tasks`: a ping lasts as long as the peer keeps
        taking the frames queued ahead of it (a transcript of
        megabytes on a slow link), so the tick waits
        :data:`_WS_PING_TIMEOUT` at most and leaves a slower ping in
        flight, where the next tick finds it instead of pinging that
        peer again.  A task's exception stays in the task (every
        failure path of :meth:`_ping_one_ws` is caught there), so one
        bad client cannot skip the rest.
        """
        self._ping_tasks = {
            ws: task for ws, task in self._ping_tasks.items() if not task.done()
        }
        for server in (self._ws_server, self._ws_loopback_server):
            for ws in (server.connections if server is not None else ()):
                if ws not in self._ping_tasks:
                    self._ping_tasks[ws] = asyncio.create_task(self._ping_one_ws(ws))
        if self._ping_tasks:
            await asyncio.wait(list(self._ping_tasks.values()), timeout=_WS_PING_TIMEOUT)

    def _reset_tunnel_proc_state(self) -> None:
        """Reset per-process tunnel bookkeeping.

        Shared by :meth:`_terminate_tunnel_proc` and
        :meth:`_detach_tunnel` so the next tunnel (re)start begins
        from a clean slate.
        """
        self._tunnel_proc = None
        self._tunnel_adopted_pid = None
        self._tunnel_metrics_port = None
        self._tunnel_started_at = None
        self._tunnel_unhealthy_ticks = 0

    def _reset_tunnel_backoff_state(self) -> None:
        """Reset tunnel backoff counters and clear the active URL.

        Shared by :meth:`_stop_tunnel` and :meth:`_detach_tunnel`.
        """
        self._tunnel_failure_count = 0
        self._tunnel_next_retry = 0.0
        self._tunnel_rate_limited = False
        self._active_url = None

    def _stop_tunnel(self) -> None:
        """Terminate the tunnel process and reset all tunnel state.

        Calls :meth:`_terminate_tunnel_proc` (which resets per-process
        state), then clears the backoff counters and active URL.  Does
        not delete ``$KISS_HOME/remote-url.json`` because a replacement
        daemon may have already overwritten it; removing it would
        race with the new instance's ``_save_url_file`` and leave
        ``kiss-web --url`` with no URL.

        Sets :attr:`_tunnel_stopped` under :attr:`_tunnel_lock` so a
        :meth:`_start_tunnel` in flight on its thread (whose watchdog task
        was cancelled, not stopped) kills its own cloudflared instead
        of publishing it after this method has already returned.  The
        client of another provider is stopped the same way, and the
        sign-in that a Settings sheet of this server began
        (:meth:`_start_tunnel_login`) is abandoned; one that another
        server of the process began stays.
        """
        with self._tunnel_lock:
            self._tunnel_stopped = True
            self._terminate_tunnel_proc()
            if self._tunnel_backend is not None:
                self._tunnel_backend.stop()
        tunnel_backends.cancel_login(self._tunnel_signed_in)
        self._reset_tunnel_backoff_state()

    def _detach_tunnel(self) -> None:
        """Reset tunnel bookkeeping without killing ``cloudflared``.

        Used by :meth:`start`'s shutdown ``finally`` so that a
        ``kiss-web`` exit (SIGTERM / KeyboardInterrupt / launchd
        restart / the installer's ``pkill kiss-web``) does **not**
        take the public Cloudflare tunnel down with it.  The spawned
        ``cloudflared`` was launched with ``start_new_session=True``
        and its pid + metrics port were persisted to
        ``$KISS_HOME/cloudflared.pid`` by :meth:`_spawn_cloudflared`, so
        the next ``kiss-web`` instance re-adopts it via
        :func:`_try_adopt_existing_cloudflared` and keeps serving on
        the same ``*.trycloudflare.com`` (or named-tunnel) hostname.

        This is the difference between :meth:`_stop_tunnel` (kills
        the spawned ``cloudflared`` immediately — used by
        :meth:`stop_async`, whose embedders and tests own the whole
        server lifecycle; the watchdog replaces an unhealthy tunnel
        with :meth:`_terminate_tunnel_proc` instead) and
        :meth:`_detach_tunnel` (leaves the spawned ``cloudflared``
        running — used on graceful kiss-web shutdown so the public
        URL survives the restart).

        Critical detail: ``cloudflared`` was spawned with
        ``stderr=PIPE``.  When this ``kiss-web`` process exits, the
        pipe's read end (held only by this process) is closed by the
        kernel; ``cloudflared``'s next stderr write then returns
        ``EPIPE``, which the Go runtime turns into a fatal
        ``SIGPIPE`` for writes to fd 1/2.  Without a workaround, the
        spawned ``cloudflared`` would therefore die within seconds of
        this ``kiss-web`` exit — defeating the whole adoption design.
        To prevent that, ``_detach_tunnel`` hands the pipe's read end
        off to a tiny detached ``cat`` shim (its own session via
        ``start_new_session=True``) that drains the pipe forever.
        The shim survives this ``kiss-web``'s exit, so the read end
        stays open and ``cloudflared`` keeps writing happily until
        the next ``kiss-web`` adopts it or it is intentionally
        replaced.

        Like :meth:`_stop_tunnel`, this method does not delete
        ``$KISS_HOME/remote-url.json``: a sibling kiss-web that has
        already taken over may have overwritten it, and removing it
        would briefly leave ``kiss-web --url`` with no URL.

        Sets :attr:`_tunnel_detached` under :attr:`_tunnel_lock` (the
        counterpart of :meth:`_stop_tunnel`'s ``_tunnel_stopped``): a
        :meth:`_spawn_cloudflared` still in flight on an executor
        thread then hands its child to the pidfile and a drain shim
        itself instead of publishing it into this dying daemon, where
        no later detach would find it.

        Only cloudflared is left running.  The client of another
        provider is stopped: the next daemon starts its own.  So is
        the sign-in this server began, as in :meth:`_stop_tunnel`.
        """
        with self._tunnel_lock:
            self._tunnel_detached = True
            proc = self._tunnel_proc
            if proc is not None and proc.poll() is None:
                self._spawn_stderr_drain_shim(proc)
            self._reset_tunnel_proc_state()
            if self._tunnel_backend is not None:
                self._tunnel_backend.stop()
        tunnel_backends.cancel_login(self._tunnel_signed_in)
        self._reset_tunnel_backoff_state()

    @staticmethod
    def _spawn_stderr_drain_shim(
        proc: subprocess.Popen[str],
        launch_prefix: list[str] | None = None,
    ) -> subprocess.Popen[bytes] | None:
        """Hand off *proc*'s stderr pipe to a detached drain shim.

        Spawns ``cat`` with ``proc.stderr`` as its stdin and detaches
        it into its own session so it survives the current
        ``kiss-web`` exit.  The shim continuously reads (and
        discards) every byte ``cloudflared`` writes to its stderr,
        keeping the pipe's read end open and preventing the
        ``SIGPIPE``-on-next-write that would otherwise kill the
        adopted ``cloudflared`` shortly after this ``kiss-web``
        exits.  When ``cloudflared`` itself eventually dies, the
        pipe closes from the write side and ``cat`` exits cleanly.

        Under systemd the shim must escape the service cgroup exactly
        like cloudflared itself (:func:`_cloudflared_launch_prefix`):
        a ``systemctl restart`` kills every cgroup member, and killing
        the shim closes the pipe's last read end — the very
        ``SIGPIPE`` this shim exists to prevent would then take down
        the escaped cloudflared indirectly.  A prefixed shim that
        exits within 0.2s (broken user manager) falls back to a plain
        ``cat``, which at worst restores the pre-fix behaviour.

        Best-effort: a ``cat`` spawn failure (missing binary, EMFILE,
        permission error) is logged at DEBUG and otherwise ignored.
        The worst case is a return to the pre-fix behaviour for that
        particular shutdown — ``cloudflared`` may die from
        ``SIGPIPE`` and the next ``kiss-web`` will mint a fresh
        public URL — which is still no worse than no detach at all.

        Args:
            proc: The ``cloudflared`` subprocess; must have been
                started with ``stderr=PIPE``.
            launch_prefix: Argv prefix override for tests; ``None``
                computes it via :func:`_cloudflared_launch_prefix`.

        Returns:
            The detached shim's ``Popen`` handle on success, or
            ``None`` if no stderr pipe was available or the shim
            spawn failed.
        """
        stderr = proc.stderr
        if stderr is None:
            return None
        prefix = (
            _cloudflared_launch_prefix() if launch_prefix is None
            else list(launch_prefix)
        )
        candidates: list[list[str]] = [["cat"]]
        if prefix:
            candidates.insert(0, [*prefix, "cat"])
        for argv in candidates:
            try:
                shim = subprocess.Popen(
                    argv,
                    stdin=stderr.fileno(),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                    close_fds=True,
                )
            except (OSError, ValueError):
                logger.debug(
                    "Failed to spawn stderr drain shim via %r",
                    argv,
                    exc_info=True,
                )
                continue
            if len(argv) > 1:
                # Prefixed spawn: confirm systemd-run did not fail
                # outright before trusting the shim with the pipe.
                try:
                    shim.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    return shim
                logger.debug(
                    "Prefixed stderr drain shim exited immediately "
                    "(rc=%s); falling back to a plain cat",
                    shim.returncode,
                )
                continue
            return shim
        return None


    def _attach_loop(self) -> None:
        """Bind this server and its printer to the running event loop."""
        self._loop = asyncio.get_running_loop()
        self._printer._loop = self._loop

    def _new_agent_server(self) -> AgentServer:
        """Return the backend server of this daemon: what runs its tasks and their commands.

        That of a daemon that serves one user.  A subclass that serves
        more returns the backend that shares between them as well.
        """
        return AgentServer(printer=self._printer)

    def _new_api(self) -> sorcar_api.ServerApi:
        """Return the server API of this daemon: the commands it takes and their handlers.

        That of a daemon that serves one user.  A subclass that serves
        more returns the API that has their commands as well.
        """
        return sorcar_api.ServerApi(self)

    def _setup_users(self) -> None:
        """Create what this daemon keeps of its users, while it is built.

        Of one user, the owner, nothing is kept.  A subclass that
        serves several creates here what it keeps of them: this runs
        once the printer, the agent server and the API are there.
        """

    def _viewer_gone(self, conn_id: str, left: bool) -> None:
        """Forget the closed connection *conn_id* in what this daemon runs between its users.

        One user has nobody to talk to: nothing is kept of a connection here.

        Args:
            conn_id: The id of the connection that closed.
            left: Whether the browser said, as it closed the connection,
                that its page is going away: closed, loaded anew, or
                gone to another address.
        """

    def _start_user_services(self) -> None:
        """Start what this daemon runs between its users, once its listeners are bound.

        One user has nobody to talk to: nothing starts here.  Must not
        wait: the setup that calls it is done when it returns.
        """

    def _stop_user_services(self) -> None:
        """Stop what :meth:`_start_user_services` started.  Blocking and idempotent."""

    def _start_guest_services(self) -> None:
        """Make this daemon ready for guests, before it serves a connection.

        The owner is the one user of this daemon and it has no guests:
        nothing starts here.  Blocking in a subclass that serves
        guests: callers run it off the event loop.
        """

    def _stop_guest_services(self) -> None:
        """End what :meth:`_start_guest_services` started.  Blocking and idempotent.

        Called once everything that works for a user has stopped (the
        tasks, the shells, the browsers).
        """

    async def _watchdog_guests(self) -> None:
        """Look after what this daemon keeps for its guests: a step of :meth:`_watchdog`.

        It has no guests: nothing to look after.
        """

    async def _extra_route(
        self, connection: ServerConnection, request: Request, path: str,
    ) -> Response | None:
        """Answer the HTTP request for *path* where a subclass serves that route.

        A subclass that serves several users answers the routes they
        sign in through, before any authentication.

        Args:
            connection: The connection the request arrived on.
            request: The HTTP request.
            path: Its path.

        Returns:
            The answer; ``None`` for a path that is no such route, as
            every path is for this daemon.
        """
        return None

    def _user_session(self, credential: str) -> str:
        """Return the digest of the session token *credential* while it gets a client in.

        A session token is what a guest signs in with.  This daemon has
        no guests and gives out none: always empty.
        """
        return ""

    def _session_user(self, token: str) -> str:
        """Return the user whose session has the token digest *token*; empty once it ended.

        This daemon gives out no session tokens (:meth:`_user_session`): always empty.
        """
        return ""

    def _admitted_by_session(self, conn_state: dict[str, Any]) -> bool:
        """Whether a session admitted the connection of *conn_state*, and not the remote password.

        The browser of such a connection holds that session and no
        password, and is sent none (``WebPrinter.session_conns``).
        This daemon gives out no session tokens
        (:meth:`_user_session`): never.
        """
        return False

    def _user_of(self, token: str) -> str:
        """Return whose the commands of a connection are, as of now.

        Args:
            token: The digest of the session token that admitted the
                connection; empty for one that a password, the local
                token or a machine's key admitted, as every connection
                of this daemon is.

        Returns:
            The address of the owner of this machine; empty while the
            machine is signed in nowhere.
        """
        return users.owner_now()

    def _page_opened(self, conn_id: str, token: str) -> None:
        """Note that a browser's page connected: its user is online while it stays.

        The owner is the one user of this daemon, and nobody is told
        who is online: nothing is kept.

        Args:
            conn_id: The id of the page's connection.
            token: The digest of the session token that admitted it, or empty.
        """

    def _page_closed(self, conn_id: str) -> None:
        """Note that the page of the connection *conn_id* is gone (:meth:`_page_opened`)."""

    def _guest_connected(self, conn_id: str, user: str, token: str) -> None:
        """Note that the connection *conn_id* of the guest *user* is being served.

        *token* is the digest of the session token that admitted it.
        For a subclass that serves guests: this daemon admits none.
        Must not wait: the connection's handler calls it on the event loop.
        An error ends the connection, and :meth:`_guest_disconnected`
        is called all the same.
        """

    def _guest_disconnected(self, conn_id: str) -> None:
        """Note that the guest's connection *conn_id* ended (:meth:`_guest_connected`)."""

    def _users_changed(self) -> None:
        """Follow a change of who uses this machine: its owner signed in or out, a machine enrolled.

        The owner is the one user of this daemon and every page is the
        owner's: nobody is told.  Thread-safe.
        """

    def _let_in(
        self, emails: list[Any], adder_owner: object, providers: object = None,
    ) -> tuple[list[str], list[str]]:
        """Let the users *emails* of a machine that adds this one sign in to it.

        Nobody signs in to the machine of this daemon but its owner.
        The owner's own address is passed over, and where this machine
        is signed in nowhere the address of the adding machine's owner,
        *adder_owner*: the commands that owner sends over the link are
        taken for this machine's owner's (``ServerApi._names_owner``).
        Every other address is refused.  An address is compared as a
        daemon stamps a command with it: lower-cased, and the name an
        account was granted where its login has no e-mail address.
        Who vouches for each address on the adding machine
        (*providers*) is of no use here: this daemon lets nobody in.
        Blocking (reads the settings).

        Returns:
            The addresses added (none), and ``"address: reason"`` for
            each one that was refused.
        """
        served = users.owner() or (adder_owner if isinstance(adder_owner, str) else "")
        served = served.strip().lower()
        return [], [
            f"{str(email)[:80]}: {users.ONE_USER}" for email in emails
            if not (served and isinstance(email, str) and email.strip().lower() == served)
        ]

    async def _setup_server(self) -> None:
        """Shared setup for both blocking and async server start.

        Binds the WebSocket server, starts the tunnel (if enabled),
        saves the URL file, and starts watchdog tasks.  Before the bind
        it makes the daemon ready for guests
        (:meth:`_start_guest_services`): a connection is served as soon
        as a listener is bound.  Once all of it is up, what the daemon
        runs between its users starts (:meth:`_start_user_services`).
        Only here: a server that is merely built, or that serves the
        programs of its own process alone (:meth:`start_private_async`),
        starts none of it.
        """
        self._attach_loop()
        # No database write may run here: the legacy side-channel stamp
        # and the orphan sweep live on AgentServer's background thread
        # so a locked history.db never delays binding the listeners.
        try:
            await asyncio.to_thread(self._start_guest_services)
            await self._bind_listeners()
            # Last, and waiting for nothing: a setup that fails leaves no thread of it.
            self._start_user_services()
        except BaseException:
            # The instance is done for from here on, before the first
            # wait of the rollback below (stopping a helper takes
            # seconds): a restart or an idle update a page asked for
            # since the listener was bound would run during it.
            self._enter_shutdown()
            # Rollback (F4-04): a TLS/WSS/tunnel failure or a
            # cancellation must not leave a half-bound WSS listener
            # live in an embedder that catches the exception.
            self._close_partial_setup()
            # The rest waits, so off the loop, and as one step, which a
            # cancellation that lands meanwhile does not cut short.
            await _off_loop_to_the_end(self._undo_setup)
            raise

    def _undo_setup(self) -> None:
        """Undo what a failed or cancelled :meth:`_setup_server` left besides its listeners.

        Blocking.  The endpoint file first (its lock is waited for,
        ``local_endpoint._LOCK_TIMEOUT``).  Then the services.d helpers
        and the SEA-registry watcher :meth:`_bind_listeners` started:
        stopping a helper that ignores SIGTERM waits
        STOP_GRACE_SECONDS before the SIGKILL, and the watcher stop
        joins its poller.  The guests' stores go last (a start
        cancelled while it sealed is waited for, then undone), and
        here only when no listener was bound: one that was took
        commands, and the caller stops the tasks they started before
        it seals the stores they write (:meth:`_shutdown_children`).
        """
        local_endpoint.remove_endpoint_if_owned(self._local_endpoint_file, self._local_token)
        self._services.stop()
        self._hosted_sync.set()
        self._stop_sea_command_watcher()
        if not self._listened:
            self._stop_guest_services()

    def _enter_shutdown(self) -> None:
        """Enter the stopping state: this server restarts and updates nothing from here on.

        Runs on the event loop, in the step in which the server is found
        done for (:meth:`stop_async`, a :meth:`_setup_server` that
        failed) and before that waits for anything.  The restart a page
        asked for (:meth:`_handle_server_reset`) is called off: fired
        during those waits, its ``SIGTERM`` went to the process of an
        embedder, which has no handler for it.  So is an "Update when
        idle" still waiting for the tasks to end: they end in those
        waits, and its installer would restart a daemon that is
        stopping.
        """
        self._shutdown_initiated = True
        self._history_archive_stop.set()
        if self._server_reset_handle is not None:
            self._server_reset_handle.cancel()
            self._server_reset_handle = None
        self._cancel_update_when_idle()

    async def _withdraw_endpoint(self) -> None:
        """Remove the local endpoint file while it is this server's.

        Off the loop, which an embedder's own tasks share: the lock of
        the file is waited for (``local_endpoint._LOCK_TIMEOUT``).
        """
        await _off_loop_to_the_end(
            local_endpoint.remove_endpoint_if_owned, self._local_endpoint_file, self._local_token,
        )

    def _close_partial_setup(self) -> None:
        """Tear down listeners and loops armed by a failed/cancelled ``_setup_server``.

        The endpoint file is left to the caller, which removes it off
        the loop next (:meth:`_undo_setup`, :meth:`_withdraw_endpoint`).
        """
        # No surfaces will ever attach to this server: neither sign-in
        # pages nor the user's Chrome tabs must be sent to its Browser tab.
        self._uninstall_browser_handoffs()
        # Every loop _bind_listeners armed before it failed (a failure
        # after the five watchdog-era loops are created — the SEA
        # watcher's thread start, the reset flag's claim — used to
        # leave them running in an embedder that caught the error).
        for task in (
            self._machine_inbox_task, self._watchdog_task, self._version_check_task,
            self._history_archive_task,
            self._task_eta_sweep_task, self._machines_watch_task,
            self._user_settings_watch_task, self._deferred_restart_task,
        ):
            if task is not None:
                task.cancel()
        self._machine_inbox_task = self._watchdog_task = None
        self._version_check_task = self._machines_watch_task = None
        self._history_archive_task = None
        self._task_eta_sweep_task = None
        self._user_settings_watch_task = self._deferred_restart_task = None
        self._close_ws_listeners(remove_endpoint_file=False)
        self._ws_server = None
        self._ws_loopback_server = None

    def _uninstall_browser_handoffs(self) -> None:
        """Unregister the browser hand-offs :meth:`_bind_listeners` registered, while they are its.

        The sign-in opener, the Chrome relay, the Browser-tab opener and
        the mirrors are the process's.  A server whose own they are not
        (one that serves the programs of its own process alone, one
        that was never started or bound no port, one whose port the
        process's next daemon bound while it stopped) leaves them
        alone: they are those of the daemon that serves, whose sign-in
        pages would otherwise go to the default browser from then on.
        """
        global _browser_handoffs_server
        with _browser_handoffs_lock:
            if _browser_handoffs_server is not self:
                return
            _browser_handoffs_server = None
            self.user_browser.uninstall()
            set_browser_tab_opener(None)
            tab_mirror.unset_mirrors(self._agent_server.browser_tabs)

    def _join_live_servers(self) -> None:
        """Count this server among the process's that listen, and keep the guests from its port.

        Called before the first connection is served (the caller has
        not yielded since the bind), and again by a server that moved
        to another port.  No guest's program may connect to a port a
        server of this process listens on, whatever the owner setting
        ``guest_tcp_ports`` lets through: over loopback it would be
        taken for the owner.  The ports of all of them are named
        together, so that a server which binds opens no other one's
        port to the guests, and each server names the port of every
        socket of its listener: one that left the choice to the system
        got a port per address family, and :attr:`port` is one of them
        (the loopback alias binds that one too).
        """
        ports = frozenset(sock.getsockname()[1] for sock in self._ws_server.sockets)
        with _live_servers_lock:
            self._listening_ports = ports
            _live_servers.add(self)
            _block_live_ports()

    def _leave_live_servers(self) -> None:
        """Count this server out: the guests are kept from the ports of the others alone."""
        with _live_servers_lock:
            _live_servers.discard(self)
            _block_live_ports()

    async def _serve_wss(self, host: str) -> WebSocketServer:
        """Start a WSS listener for this server on ``host:self.port``.

        Every listener (the wildcard one and the loopback alias of
        :meth:`_bind_loopback_alias`) is created here so they share the
        handler, TLS context and connection limits.  Raises ``OSError``
        when the address cannot be bound.

        The bind is shielded: ``loop.create_server`` has a cancellation
        point after the sockets are listening, so a cancel landing
        there (a cancelled startup, or the watchdog's loopback reclaim
        cancelled by :meth:`stop_async`) would otherwise drop the
        ``Server`` object and leave the port bound until process exit.
        On cancellation the listener is closed as soon as it exists.

        The library's keep-alive is off because the daemon runs its
        own: the watchdog pings every connection every
        :data:`TUNNEL_CHECK_INTERVAL` seconds and closes one that does
        not answer within :data:`_WS_PING_TIMEOUT`
        (:meth:`_ping_one_ws`), then sends the ``heartbeat`` frame
        ``media/transport.js`` watches.

        The receive queue holds :data:`_RECEIVE_QUEUE_FRAMES` frames,
        not the library's default of 16.
        """
        bind = asyncio.ensure_future(serve(
            self._handle_connection,
            host,
            self.port,
            process_request=self._process_request,
            # gzip for text bodies, a year of caching for hashed media.
            process_response=speed_up_response,
            extensions=[_DEFLATE],
            # Enforced by _HeadAwareServerConnection.handshake so it can
            # stop counting once a slow HTTP reader starts taking the body.
            open_timeout=None,
            ping_interval=None,
            ping_timeout=None,
            max_size=_MAX_LINE_BYTES,
            max_queue=_RECEIVE_QUEUE_FRAMES,
            # Each connection sniffs its first byte and speaks TLS or
            # plain HTTP accordingly (``_HeadAwareServerConnection``),
            # so the listener itself is created without ``ssl``.
            create_connection=cast(
                "type[ServerConnection]",
                partial(
                    _HeadAwareServerConnection,
                    ssl_context=self._ssl_context,
                    sniffing=self._sniffing,
                    remote_password=self._stored_remote_password,
                ),
            ),
        ))
        try:
            return await asyncio.shield(bind)
        except asyncio.CancelledError:
            bind.add_done_callback(_close_orphaned_listener)
            raise

    def _wants_loopback_alias(self) -> bool:
        """Whether this server should also bind ``127.0.0.1`` explicitly.

        A wildcard listener on a BSD-derived kernel (macOS) needs it:
        there another process may bind the specific loopback address of
        the same port beside our ``0.0.0.0`` socket and take over every
        ``127.0.0.1`` connection.  Linux refuses that bind while the
        wildcard listener exists.  A listener on a single non-loopback
        address (``host="192.168.1.5"``) needs it on every platform:
        same-machine clients prove they are local by connecting from a
        loopback address, which that listener cannot accept.
        """
        if self.host in ("", "0.0.0.0", "::"):
            return sys.platform == "darwin"
        return self.host != "localhost" and not sorcar_api.is_loopback_ip(self.host)

    async def _bind_loopback_alias(self) -> bool:
        """Bind ``127.0.0.1:port`` beside the wildcard listener (macOS).

        On macOS a ``0.0.0.0:8787`` listener does not stop another
        process from binding ``127.0.0.1:8787`` with ``SO_REUSEADDR``,
        and loopback connections then go to that more specific socket.
        VS Code's Remote-SSH port forwarding does exactly this when the
        remote machine also runs kiss-web on 8787: the forward binds
        ``127.0.0.1:8787`` on the laptop and ``http://127.0.0.1:8787``
        silently reaches the remote daemon, whose certificate the
        laptop does not trust.  Holding ``127.0.0.1`` ourselves makes
        that bind fail with ``EADDRINUSE``, so VS Code maps the forward
        to another local port instead.

        When another process already holds the loopback address, a
        warning names it (``lsof``) and the watchdog retries every
        :data:`TUNNEL_CHECK_INTERVAL` seconds so the address is
        reclaimed as soon as it is released.  Returns True when this
        server holds ``127.0.0.1:port`` (or does not need it).
        """
        if self._ws_loopback_server is not None or not self._wants_loopback_alias():
            return True
        try:
            self._ws_loopback_server = await self._serve_wss("127.0.0.1")
        except OSError as exc:
            holders = await asyncio.to_thread(_describe_port_listeners, self.port)
            logger.warning(
                "127.0.0.1:%d is bound by another process (%s): %s. "
                "http://127.0.0.1:%d reaches that process, not this "
                "server, until it releases the port (a VS Code forwarded "
                "port: Ports view → Stop Forwarding Port); retrying every "
                "%ds. Meanwhile use https://%s.local:%d",
                self.port, holders or "unknown", exc, self.port,
                TUNNEL_CHECK_INTERVAL, platform.node().split(".")[0],
                self.port,
            )
            return False
        return True

    async def _bind_loopback_alias_or_repick_port(self, ephemeral: bool) -> None:
        """Bind the loopback alias; for an OS-picked port, move to one it can share.

        The OS picks an ephemeral port that is free on :attr:`host`
        only, so ``127.0.0.1`` of that port may already belong to some
        other process's socket.  When the caller asked for port 0 any
        port will do: rebind :attr:`host` on a fresh ephemeral port
        (at most :data:`_BIND_RETRY_ATTEMPTS` times) instead of leaving
        the daemon without its loopback alias.  A port the caller chose
        keeps the warn-and-reclaim behaviour of :meth:`_bind_loopback_alias`.

        The listener given up is closed as :meth:`stop_async` closes
        one: the peers still being sniffed go with it, and the wait for
        its connections is bounded (the next bind is on another port,
        so nothing waits for this one to be released).
        """
        for attempt in range(_BIND_RETRY_ATTEMPTS):
            bound = await self._bind_loopback_alias()
            if bound or not ephemeral or attempt + 1 == _BIND_RETRY_ATTEMPTS:
                return
            self._close_ws_listeners(remove_endpoint_file=False)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._ws_server.wait_closed(), timeout=2)
            self.port = 0
            self._ws_server = await self._serve_wss(self.host)
            self.port = _bound_loopback(self._ws_server)[1]
            self._local_url = f"http://localhost:{self.port}"
            self._join_live_servers()

    async def _watchdog_reclaim_loopback(self) -> None:
        """Retry :meth:`_bind_loopback_alias` while another process holds ``127.0.0.1``.

        The bind and the endpoint publication run under
        :attr:`_lifecycle_lock`, like a start: :meth:`stop_async`
        holds it for the whole shutdown, so a shutdown waits for a
        publication in flight instead of cancelling its awaiter —
        cancelling ``to_thread`` does not stop the worker, which
        used to write the stopped listener's endpoint back after
        ``stop_async`` had removed it (audit 2026-11-01).

        A write that failed (the endpoint lock was another's for
        longer than it waits) is made again at the next tick, until
        one succeeded (:attr:`_endpoint_published`): the alias is
        bound by then, and a tick that looked at the alias alone left
        the daemon unpublished for good.
        """
        if not self._wants_loopback_alias() or (
            self._ws_loopback_server is not None and self._endpoint_published
        ):
            return
        async with self._lifecycle_lock:
            if self._shutdown_initiated:
                return
            if self._ws_loopback_server is None:
                if not await self._bind_loopback_alias():
                    return
                logger.info(
                    "Reclaimed 127.0.0.1:%d: http://127.0.0.1:%d reaches this "
                    "server again",
                    self.port, self.port,
                )
            # No endpoint was published while the alias was missing
            # (``_write_local_endpoint_file``): publish it now.  Off the
            # loop: the endpoint lock may be waited for (bounded, 5 s).
            await asyncio.to_thread(self._write_local_endpoint_file)

    def _write_local_endpoint_file(self) -> None:
        """Publish this daemon's URL and local token for same-machine clients.

        Called once the WSS listener is bound.  ``ca`` names the PEM
        file a local client must trust.  With auto-generated
        certificates that is the local CA under the TLS dir; with a
        custom ``--certfile`` it is the ``ca.pem`` beside it when one
        exists (where :func:`tls_certs.ensure_local_ca` keeps the CA),
        else the certificate itself (a self-signed certificate is its
        own trust anchor).

        Publishes nothing while no listener is reachable over loopback
        (a LAN-only listener whose ``127.0.0.1`` alias another process
        holds): a same-machine client is a non-loopback peer on the LAN
        address, where plaintext is refused and the token never
        honoured, so that endpoint could only fail.  Nor is a wildcard
        listener reached at ``127.0.0.1`` while it wants that alias
        and another process holds it (macOS): the endpoint would send
        this machine's clients, with the token, to that process.  Its
        IPv6 socket is published instead when it has one.
        :meth:`_watchdog_reclaim_loopback` publishes once the alias is
        bound.  Blocking (the endpoint lock, bounded).
        """
        self._endpoint_published = False
        host, port = _bound_loopback(
            self._ws_loopback_server, self._ws_server,
            wildcard_v4=not self._wants_loopback_alias(),
        )
        if not sorcar_api.is_loopback_ip(host.strip("[]")):
            logger.warning(
                "No loopback listener: local clients cannot reach this daemon "
                "until 127.0.0.1:%d is reclaimed; the endpoint file is not written",
                port,
            )
            return
        if self._ssl_certfile and self._ssl_keyfile:
            sibling_ca = Path(self._ssl_certfile).parent / tls_certs.CA_CERT_FILE
            ca_path = str(sibling_ca) if sibling_ca.is_file() else self._ssl_certfile
        else:
            ca_path = str(_tls_dir() / tls_certs.CA_CERT_FILE)
        local_endpoint.write_endpoint(
            self._local_endpoint_file,
            local_endpoint.LocalEndpoint(
                url=f"ws://{host}:{port}/ws",
                token=self._local_token,
                ca=ca_path,
                pid=os.getpid(),
            ),
        )
        self._endpoint_published = True

    async def _bind_listeners(self) -> None:
        """Bind the WSS listener(s), publish the local endpoint, start the tunnel."""
        if self._ssl_context is None:
            lan_ips = await asyncio.to_thread(_get_local_ips)
            self._ssl_context = await asyncio.to_thread(
                _create_ssl_context,
                self._ssl_certfile,
                self._ssl_keyfile,
                lan_ips,
            )
            # ``_tls_loaded_cert`` stays empty: the first watchdog tick
            # loads the on-disk certificate under the lock
            # (:meth:`_refresh_tls_cert`), which is race-free — reading
            # the file here, after the lock was released, could record a
            # sibling's newer certificate the context is not serving.

        last_err: OSError | None = None
        ephemeral = self.port == 0
        for attempt in range(_BIND_RETRY_ATTEMPTS):
            try:
                self._ws_server = await self._serve_wss(self.host)
                if self.port == 0:
                    # An ephemeral port (tests, embedders): record the
                    # one the OS picked so the URL file, the endpoint
                    # file and the loopback alias name the real port.
                    self.port = _bound_loopback(self._ws_server)[1]
                    self._local_url = f"http://localhost:{self.port}"
                break
            except OSError as exc:
                if exc.errno not in _BIND_RETRYABLE_ERRNOS:
                    logger.error(
                        "WSS bind to %s:%d failed with non-retryable "
                        "errno %s: %s",
                        self.host, self.port, exc.errno, exc,
                    )
                    print(
                        f"Error: cannot bind to {self.host}:{self.port}: "
                        f"{exc}",
                        file=sys.stderr,
                    )
                    raise SystemExit(2) from exc
                last_err = exc
                if attempt + 1 >= _BIND_RETRY_ATTEMPTS:
                    break
                delay = _BIND_RETRY_BACKOFF[
                    min(attempt, len(_BIND_RETRY_BACKOFF) - 1)
                ]
                logger.warning(
                    "WSS bind to %s:%d failed (attempt %d/%d, "
                    "errno=%s): %s — retrying in %.1fs",
                    self.host, self.port, attempt + 1,
                    _BIND_RETRY_ATTEMPTS, exc.errno, exc, delay,
                )
                await asyncio.sleep(delay)
        if self._ws_server is None:
            logger.error(
                "WSS bind to %s:%d failed after %d attempts: %s — exiting",
                self.host, self.port, _BIND_RETRY_ATTEMPTS, last_err,
            )
            print(
                f"Error: cannot bind to {self.host}:{self.port} after "
                f"{_BIND_RETRY_ATTEMPTS} attempts: {last_err}",
                file=sys.stderr,
            )
            raise SystemExit(2)
        self._listened = True
        # Sign-in pages that connectors hand to the user open in the
        # user's own browser while this daemon is up: on the machine
        # the task's user sits at (another daemon's, for a chat tab
        # shown through one), in their Chrome through the extension,
        # which the agent then drives (kiss.server.user_browser);
        # else the machine's default browser; and as the last resort
        # the streamed Browser tab, focused on every surface
        # (kiss.core.browser_handoff.open_for_user).  The Browser tab
        # service also shows the tabs an agent drives in the user's
        # own Chrome (attach_to_chrome, use_my_chrome).  Registered
        # once the port is this server's: a start that binds none (the
        # port is that of a daemon serving in this process) leaves
        # that daemon's registrations alone.  A setup that fails or is
        # cancelled from here on unregisters them again in
        # _close_partial_setup.
        global _browser_handoffs_server
        with _browser_handoffs_lock:
            _browser_handoffs_server = self
            self.user_browser.install()
            browser_tabs = self._agent_server.browser_tabs
            set_browser_tab_opener(browser_tabs.open_for_user, browser_tabs.waits_for_user)
            tab_mirror.set_mirrors(browser_tabs)
        # Before the first connection is served (this task has not
        # yielded since the bind): this server is one of the process's
        # that listen, and no guest's program may connect to its port.
        self._join_live_servers()
        # Nor may a command be taken while a server of this process
        # that stopped ends the MCP connections and the talk player, or
        # on the tabs read when this server was built: the daemon it
        # replaces took commands until its listener closed, and gets
        # the time a shutdown may take to stop its tasks and write the
        # tabs a last time.  Both are waited for off the loop, which an
        # embedder's own tasks share; the requests that arrive
        # meanwhile wait for them (:meth:`_process_request`).  A start
        # cancelled here ends once the takeover has: the registry it
        # took is then there for the rollback to let go.
        self._may_answer.clear()
        try:
            await asyncio.to_thread(_await_process_teardown)
            await _off_loop_to_the_end(
                self._agent_server.take_over_tabs, _SHUTDOWN_EXIT_FAILSAFE,
            )
        finally:
            self._may_answer.set()
        await self._bind_loopback_alias_or_repick_port(ephemeral)
        # A machine that adds this one over ssh finds this daemon by
        # the endpoint file written next, and takes a daemon without
        # an inbox for one too old to have it: the inbox comes first.
        inbox = await asyncio.to_thread(self._make_machine_inbox)
        # Local clients (``run_agent`` and other ``daemon_client``
        # runs) may connect from here on: the endpoint file is written before
        # the tunnel wait below so they need not wait out the
        # password/tunnel startup.  Off the loop (the endpoint lock may
        # be waited for), and to its end when this startup is
        # cancelled: the rollback then removes what was published,
        # where a writer left behind would publish after it.
        await _off_loop_to_the_end(self._write_local_endpoint_file)
        # The services.d helpers find this daemon through the endpoint
        # file, so they start now, not after the tunnel wait below.
        self._services.start()
        # The SDLC app (singularity.sdlc) carries on the builds, deploys
        # and health watches the last daemon was stopped in.  A machine
        # that never used the app has no store and loads none of it.
        if sdlc is not None:
            asyncio.get_running_loop().run_in_executor(_SDLC_EXECUTOR, sdlc.resume)
        # The owner's connectors follow the accounts the owner has at KISS
        # Connect (singularity.connect.hosted_client) while this daemon runs.
        if connect_hosted is not None:
            self._hosted_sync = connect_hosted.start()
        # A machine that adds this one over ssh finds the endpoint file
        # from here on, so its request must be answered from here on
        # too, not after the tunnel wait below (cancelled with the
        # listeners by _close_partial_setup).
        if inbox is not None:
            self._machine_inbox_task = asyncio.create_task(self._watch_machine_inbox(inbox))

        tunnel_url: str | None = None
        if self.use_tunnel:
            # Close the empty-password startup window FIRST: the WSS
            # listener is already up, so an orphaned cloudflared left
            # by the previous instance is already relaying internet
            # visitors to it as loopback peers — whom an empty
            # password would authenticate.  Waiting up to 30 s for a
            # password before acting (below) would leave that tunnel
            # publicly usable for the whole wait, so when the password
            # is empty RIGHT NOW the orphan is terminated immediately.
            # Cost of the eager kill: a password saved during the wait
            # rotates the public URL instead of re-adopting it.
            initial_cfg = await asyncio.to_thread(load_config)
            if not initial_cfg.get("remote_password", ""):
                await asyncio.to_thread(
                    _terminate_orphan_cloudflared, self.port,
                )
            password = await _wait_for_remote_password(30.0)
            # A tunnel needs somebody signed in as well, whatever its
            # mode, but for the free one that its owner turned on with
            # the password alone.  Not waited for: a sign-in (or that
            # choice) is the user's own act in the Settings sheet, and
            # starts the tunnel when it comes (``_start_tunnel_login``,
            # ``_set_tunnel_mode``).  Asked of the tunnel the settings
            # name by now: a sheet may have changed them during the wait.
            signed_in = bool(password) and await self._may_start_first_tunnel()
            own_tunnel_pid: int | None = None
            if signed_in and self._tunnel_backend is None:
                adopted = await asyncio.to_thread(
                    _try_adopt_existing_cloudflared, self.port, self.tunnel_token,
                )
                if adopted is not None:
                    adopted_pid, adopted_port, adopted_url = adopted
                    own_tunnel_pid = adopted_pid
                    self._tunnel_adopted_pid = adopted_pid
                    self._tunnel_metrics_port = adopted_port
                    self._tunnel_started_at = time.monotonic()
                    tunnel_url = adopted_url
                    _save_cloudflared_pidfile(
                        adopted_pid, adopted_port, adopted_url,
                    )
            if not password:
                await asyncio.to_thread(
                    _terminate_orphan_cloudflared, self.port,
                )
                logger.warning(
                    "remote_password is not set in ~/%s/config.json; "
                    "refusing to start the tunnel and "
                    "refusing non-localhost connections.  Set a "
                    "password in Settings > Remote password (or run "
                    "install.sh) to enable remote access.",
                    HOME_DIR,
                )
                print(
                    "Warning: no remote password is set; "
                    "tunnel disabled and non-localhost connections "
                    "refused.  Set one in Settings > Remote password "
                    "or run install.sh.",
                    file=sys.stderr,
                )
            elif not signed_in:
                # A cloudflared left by a daemon that was signed in (or
                # by a release that asked for no sign-in) must not go
                # on publishing this machine.
                await asyncio.to_thread(
                    _terminate_orphan_cloudflared, self.port, _SIGN_IN_FIRST,
                )
                logger.warning(
                    "%s; refusing to start the tunnel.  The machine is "
                    "reachable on this network only until one or the other "
                    "is done.",
                    _SIGN_IN_FIRST,
                )
                print(
                    "Warning: nobody is signed in; tunnel disabled.  Sign in "
                    "with Google or Okta, or turn the free Cloudflare tunnel "
                    "on with the remote password, in Settings > \"Access my "
                    "machine from the Internet\".",
                    file=sys.stderr,
                )
            elif tunnel_url is None:
                if self._tunnel_backend is not None:
                    # Another provider's client replaces cloudflared:
                    # one left by an earlier daemon is not adopted, and
                    # must not keep relaying visitors unsupervised.
                    await asyncio.to_thread(
                        _terminate_orphan_cloudflared, self.port,
                        f"the tunnel provider is {self._tunnel_backend.provider}",
                    )
                tunnel_url = await self._start_tunnel_on_a_thread_of_its_own()
                spawned = self._tunnel_proc
                if spawned is not None:
                    own_tunnel_pid = spawned.pid
            if own_tunnel_pid is not None:
                # Our tunnel is settled (adopted or spawned); any OTHER
                # cloudflared still forwarding to this port is a
                # leftover from a daemon that lost its pidfile or ran
                # from another home directory — unmonitored, yet its
                # public URL reaches this server.  Only when our own
                # pid is positively known: a SIGTERM landing during
                # startup runs ``_detach_tunnel`` on another thread,
                # which clears ``_tunnel_proc``/``_tunnel_adopted_pid``
                # while leaving the tunnel alive for the next daemon —
                # a cleanup with ``keep_pid=None`` would kill exactly
                # that tunnel.
                await asyncio.to_thread(
                    _terminate_stray_cloudflared, self.port, own_tunnel_pid,
                )

        self._last_ips = await asyncio.to_thread(_get_local_ips)
        # The broadcast reaches the clients that connected while the
        # tunnel was starting (the listeners are up by then; their
        # welcome info reported no URL yet).  A tunnel that came up
        # after a Settings sheet asked for another one is about to be
        # replaced (below): its URL is told to nobody.
        if self._tunnel_switch_wanted:
            await self._show_tunnel_url(None)
        else:
            await self._publish_tunnel_url(tunnel_url)
        self._watchdog_task = asyncio.create_task(self._watchdog())
        if self._tunnel_switch_wanted:
            # A Settings sheet changed the tunnel's settings while the
            # first tunnel was starting above (``_request_tunnel_switch``).
            self._start_tunnel_check()
        self._version_check_task = asyncio.create_task(
            self._version_check_loop(),
        )
        self._history_archive_task = asyncio.create_task(self._history_archive_loop())
        self._task_eta_sweep_task = asyncio.create_task(self._task_eta_sweep_loop())
        self._machines_watch_task = asyncio.create_task(
            self._machines_registry_watch(),
        )
        self._user_settings_watch_task = asyncio.create_task(self._user_settings_watch())
        self._deferred_restart_task = asyncio.create_task(
            self._deferred_restart_loop(),
        )

        self._start_sea_command_watcher()
        self._maybe_schedule_server_reset_complete()

    def _start_sea_command_watcher(self) -> None:
        """Start the SEA slash-command registry watcher.

        Registers a subscriber that broadcasts a ``seaCommands`` event
        to every connected client on any registry change (a SEA added
        or removed from a watched folder, or ``SEAS.md`` edited), then
        launches the background poller.  Idempotent per server
        instance: the ``_sea_command_subscribed`` guard prevents a
        second call from stacking duplicate subscribers, so a rebound
        listener or a test-time re-setup cannot fan a single rescan
        out twice.  Called on the event loop with the listeners up:
        nothing here reads a SEA folder (the poller's first rescan
        does).
        """
        if self._sea_command_subscribed:
            return
        self._sea_command_subscribed = True
        from kiss.agents.sorcar import sea_commands

        sea_commands.subscribe(self._on_sea_commands_changed)
        sea_commands.start_registry_watcher()

    def _on_sea_commands_changed(self, commands: list[str]) -> None:
        """Send the new SEA slash-command list to every connected user.

        Building the event reads the command usage from history.db,
        which a write-locked database stalls for its busy timeout.  A
        rescan made on the event loop notifies there (the watcher's
        own, the first one included, are made on its poller thread),
        so that notification is built on a worker thread, from the
        registry as it is by then rather than an older snapshot.

        The rescan may be a guest's (a task of theirs that names a
        command the registry has not seen): what goes to every user
        is built outside that guest's context, on a thread started
        for nobody (:meth:`_send_sea_commands`).

        Args:
            commands: The sorted command names after a registry change.
        """
        with user_context.use(None):
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                self._send_sea_commands(commands)
                return
            threading.Thread(
                target=self._broadcast_current_sea_commands,
                name="kiss-sea-commands-broadcast",
                daemon=True,
            ).start()

    def _send_sea_commands(self, names: list[str]) -> None:
        """Send each connected user the SEA slash-command list *names*.

        The commands a user ran lately and often come first in the
        composer's ``/`` popup: each user's event ranks them by that
        user's own runs, as the reply to their ``getSeaCommands`` does.

        Args:
            names: The registered command names.
        """
        for user, viewer in self._printer.connected_viewers().items():
            self._printer.broadcast_to_user(user, sea_commands_event(names, viewer))

    def _broadcast_current_sea_commands(self) -> None:
        """Send the registry's current SEA slash-command list to every user (worker thread).

        The registry is re-read after every send and the event rebuilt
        and re-sent while it changed: a rescan published during the slow
        usage read, or between the last check and the send, has
        broadcast the newer list inline, and the older one sent after
        it must not be the last word.  The check comes after the send
        so no publish can slip in between them.
        """
        from kiss.agents.sorcar import sea_commands

        names = sea_commands.list_commands()
        while True:
            self._send_sea_commands(names)
            current = sea_commands.list_commands()
            if current == names:
                return
            names = current

    def _stop_sea_command_watcher(self) -> None:
        """Unsubscribe from the SEA registry and stop its poller.

        Shared by both shutdown paths (the blocking ``start()``
        cleanup and :meth:`stop_async`) so a fresh server rebound in
        the same process never inherits a dead subscriber bound to the
        old printer.  Blocking: the poller join waits up to 5 s.
        Nothing for a server that never subscribed (one that serves
        the programs of its own process alone): the poller is the
        process's, started for the daemon that serves.  It goes on
        for another server of the process that is subscribed by now
        (the next daemon, started while this one stops).
        """
        from kiss.agents.sorcar import sea_commands

        if self._sea_command_subscribed:
            sea_commands.unsubscribe(self._on_sea_commands_changed)
            self._sea_command_subscribed = False
            sea_commands.stop_registry_watcher(unless_subscribed=True)

    async def _serve_async(self) -> None:
        """Internal async entry point for the server.

        Serves until either the WSS listener stops on its own (its
        exception is re-raised) or :meth:`_request_loop_shutdown`
        resolves :attr:`_shutdown_future` — the deterministic
        SIGTERM/"Reset Server" shutdown path, which cannot be swallowed
        by whatever coroutine the loop happens to be executing (unlike
        an injected ``KeyboardInterrupt``).

        The listeners serve from the setup on, so whatever ends this
        coroutine after it closes them and withdraws the endpoint
        file: a stop that lands while the cron store is waited for,
        before that future exists, cancels this coroutine there (the
        ``KeyboardInterrupt`` of :meth:`_request_loop_shutdown`).

        The loop is this daemon's own (:meth:`start` creates it for this
        coroutine), so it gets the daemon's executor.
        """
        use_daemon_executor(asyncio.get_running_loop())
        await self._setup_server()
        serve_task: asyncio.Task[None] = asyncio.ensure_future(
            self._ws_server.serve_forever(),  # type: ignore[union-attr]
        )
        cron_stop = None
        loop_watchdog = None
        try:
            print(f"{PRODUCT_NAME} remote access: {self._local_url}", file=sys.stderr)
            print(f"Local machine:             {self._loopback_url}", file=sys.stderr)
            for lan_url in self._lan_urls():
                print(f"LAN:                       {lan_url}", file=sys.stderr)
            if self.use_tunnel and self._active_url != self._local_url:
                print(f"Cloudflare tunnel:         {self._active_url}", file=sys.stderr)
            elif self.use_tunnel:
                print("Warning: cloudflared tunnel failed to start", file=sys.stderr)
            # Scheduled automations (cron) run in a background daemon
            # thread for the daemon's whole lifetime; prompt jobs are
            # submitted back to this daemon through its own local WSS
            # endpoint.  Only this blocking lifecycle (the real `kiss-web`
            # daemon) owns the scheduler: `start_async()` embedders —
            # in-process helper daemons and tests — must not fire the
            # user's scheduled jobs.  The jobs of the home the previous
            # daemon ran from (a brand install or an rsorcar deploy moves
            # the daemon between ~/.kiss and a brand's ~/.<brand>) are
            # carried over first, then the default jobs every installation
            # gets (the 6-hourly /recommendations run) are seeded, once per
            # home.  Both take the cron store's blocking ``flock``, so they
            # run off the loop: a concurrent ``kiss-web cron`` CLI or the
            # previous daemon's scheduler mid-save must not freeze the
            # already-published listeners (and the SIGTERM handler, which
            # is delivered through the loop) while the lock is held.
            # A daemon started with ``scheduler=False`` does none of
            # this: its home never ticks, adopts or seeds a job.
            if self._scheduler:
                await asyncio.to_thread(cron_agent.adopt_previous_home_jobs)
                await asyncio.to_thread(cron_agent.seed_default_jobs)
                cron_stop = cron_agent.start_scheduler_thread(
                    endpoint_file=str(self._local_endpoint_file),
                )
            logger.info("daemon ready: cron scheduler %s", "on" if cron_stop else "off")
            loop = asyncio.get_running_loop()
            # A loop that falls behind (its thread waits for a lock or a
            # busy database, or is kept from the GIL by busy workers)
            # answers no page and no machine while the workers run on:
            # where its thread is then is logged.
            loop_watchdog = start_loop_watchdog()
            self._shutdown_future = loop.create_future()
            await asyncio.wait(
                {serve_task, self._shutdown_future},
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            if loop_watchdog is not None:
                loop_watchdog.stop()
            # Joins the scheduler thread (up to 30 s when a tick is
            # stuck on a slow disk): off the loop, which is still
            # delivering the final frames to connected clients.
            if cron_stop is not None:
                await asyncio.to_thread(cron_agent.stop_scheduler_thread, cron_stop)
            self._close_ws_listeners()
            if not serve_task.done():
                serve_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await serve_task
        if serve_task.done() and not serve_task.cancelled():
            exc = serve_task.exception()
            if exc is not None:
                raise exc

    def _handle_shutdown_signal(
        self, signum: int, _frame: Any = None,
    ) -> None:
        """React to a catchable termination signal (SIGTERM / SIGHUP).

        Logs the signal and current memory.  The in-flight tasks are
        NOT listed here: the handler runs on the event-loop thread,
        which may be inside a ``WebPrinter._ws_lock`` section, while a
        worker holding ``agent_state.STATE_LOCK`` (a status broadcast
        under the server's state lock) waits for that same lock — a
        registry snapshot taken here would wait for the worker, the
        worker for this thread, and the daemon would never shut down.
        :meth:`_stop_active_agent_tasks` logs the swept tasks instead,
        off this thread.  For ``SIGTERM`` the *first* invocation starts
        the :meth:`_shutdown_on_sigterm` thread, which stops the
        in-flight agent worker threads and then unwinds the event loop
        deterministically (via :meth:`_request_loop_shutdown`) so
        ``asyncio.run`` in :meth:`start` returns and its ``finally``
        cleanup runs.  Only when the loop is not running yet does the
        handler fall back to raising :class:`KeyboardInterrupt`
        (raising it mid-loop is unreliable — a busy loop can swallow
        it inside foreign ``except``/``finally`` frames, leaving the
        daemon and its agents running while every later SIGTERM is
        ignored).

        A subsequent SIGTERM that arrives *while shutdown is already in
        progress* must NOT raise again.  During the ``finally`` cleanup
        of :meth:`start` (:meth:`_detach_tunnel`, the children shutdown,
        the file-index and watchdog stops) a second SIGTERM — e.g. by
        an impatient ``pkill``/supervisor restart loop — would otherwise
        re-raise ``KeyboardInterrupt`` inside that cleanup, escape the
        ``finally`` block uncaught, and crash the process with an
        unhandled traceback (abruptly killing any running agent task).
        Once :attr:`_shutdown_initiated` is set we therefore only log
        and return so the cleanup runs to completion.

        Args:
            signum: The signal number delivered by the OS.
            _frame: The interrupted stack frame (unused; present so
                the method can be registered with ``signal.signal``
                directly).
        """
        sig_name = signal.Signals(signum).name
        logger.warning(
            "Signal %s received: pid=%d rss=%.1fMB",
            sig_name,
            os.getpid(),
            _rss_mb(),
        )
        if signum in _SHUTDOWN_SIGNALS:
            if self._shutdown_initiated:
                logger.info(
                    "%s during shutdown ignored: pid=%d "
                    "(cleanup already in progress)",
                    sig_name,
                    os.getpid(),
                )
                return
            self._shutdown_initiated = True
            loop = self._loop
            if loop is not None and loop.is_running():
                try:
                    # The signal lands in whatever the main thread is
                    # doing, a guest's command included: the shutdown
                    # is the machine's, its thread started for nobody.
                    with user_context.use(None):
                        threading.Thread(
                            target=self._shutdown_on_sigterm,
                            name="kiss-sigterm-shutdown",
                            daemon=True,
                        ).start()
                    return
                except Exception:
                    # Thread exhaustion is exactly when an operator
                    # sends SIGTERM.  The latch above is already set,
                    # so without a fallback every later SIGTERM would
                    # be ignored and nothing would ever shut down.
                    logger.exception(
                        "%s: could not start the shutdown thread; "
                        "unwinding the event loop directly", sig_name,
                    )
                try:
                    loop.call_soon_threadsafe(self._request_loop_shutdown)
                    return
                except RuntimeError:
                    pass  # Loop already closed: fall through.
            if loop is not None:
                # The loop already unwound (the Ctrl-C path): start()'s
                # ``finally`` is running the cleanup, so there is
                # nothing left to interrupt.
                return
            raise KeyboardInterrupt(f"Received {sig_name}")

    def _request_loop_shutdown(self) -> None:
        """Make :meth:`_serve_async` return (runs ON the event loop).

        Scheduled by :meth:`_shutdown_on_sigterm` via
        ``call_soon_threadsafe``.  Resolving :attr:`_shutdown_future`
        completes the ``asyncio.wait`` in :meth:`_serve_async`, so
        ``asyncio.run`` unwinds and :meth:`start` runs its shutdown
        ``finally``.  If the future does not exist yet (SIGTERM landed
        while :meth:`_setup_server` was still binding listeners, or
        while the cron store was waited for) raise
        ``KeyboardInterrupt`` instead: from a plain loop callback the
        exception is re-raised by ``Handle._run`` straight out of
        ``run_forever`` — no foreign coroutine frame can swallow it.
        """
        fut = self._shutdown_future
        if fut is not None and not fut.done():
            fut.set_result(None)
            return
        raise KeyboardInterrupt("SIGTERM received before serve loop started")

    def _shutdown_on_sigterm(self) -> None:
        """Drive the SIGTERM graceful shutdown off the main thread.

        Runs in a dedicated daemon thread started by
        :meth:`_handle_shutdown_signal` so the event loop stays live
        (flushing the "Restarting…" notification, answering pings)
        while the in-flight agent worker threads are cooperatively
        stopped and joined.  New repository work is refused from the
        first instant (:meth:`ServerApi.stop_admitting`): a Merge, a
        Git Commit or a Create PR pressed during the waits below would
        start behind them.  Ordering matters:

        0. :meth:`_detach_tunnel` FIRST — spawn the stderr drain shim
           that keeps the detached ``cloudflared`` alive, before any
           cleanup that can outlive an impatient supervisor's
           SIGTERM→SIGKILL escalation.  Everything after this point
           may be cut short by SIGKILL without costing the public
           tunnel URL.
        1. :meth:`_stop_active_agent_tasks` — the user-visible
           point of "Reset Server" is that running agents stop, and
           this must not depend on the event loop being able to unwind
           (a wedged loop previously left agents running forever).
        2. Unwind the loop via :meth:`_request_loop_shutdown` so
           ``asyncio.run`` returns and :meth:`start`'s ``finally``
           performs the remaining cleanup (its second
           ``_stop_active_agent_tasks`` call is then a no-op).
        3. Failsafe: if the loop still has not stopped after
           ``_SHUTDOWN_EXIT_FAILSAFE`` seconds — e.g. ``asyncio.run``'s
           cancellation phase is stuck on a task swallowing
           ``CancelledError`` — run :meth:`_shutdown_children` from this
           thread (``start()``'s ``finally`` never will) and force-exit
           so the supervisor respawns a fresh daemon instead of leaving
           a zombie that ignores every further SIGTERM.
        """
        # Detach the tunnel FIRST — before any slow cleanup (agent-task
        # joins, merge waits, MCP disconnects).  This spawns the stderr
        # drain shim that keeps the detached cloudflared alive after
        # this process dies.  A supervisor (the installer, launchd)
        # escalates its SIGTERM to SIGKILL after only a few seconds;
        # when that SIGKILL landed mid-cleanup the shim was never spawned (the
        # detach used to run only in ``start()``'s ``finally``), the
        # detached cloudflared died of SIGPIPE on its next stderr
        # write, and the next kiss-web found "pidfile points to dead
        # pid" and minted a fresh public URL.  A healthy tunnel must
        # survive this daemon's death no matter how the daemon dies.
        self._server_api.stop_admitting()
        try:
            self._detach_tunnel()
        except Exception:  # noqa: BLE001 — shutdown must proceed regardless
            logger.exception("SIGTERM shutdown: tunnel detach failed")
        try:
            self._stop_active_agent_tasks()
        except Exception:  # noqa: BLE001 — shutdown must proceed regardless
            logger.exception(
                "SIGTERM shutdown: stopping in-flight agent tasks failed",
            )
        self._await_active_merges()
        self._disconnect_mcp_servers()
        loop = self._loop
        if loop is not None and loop.is_running():
            try:
                loop.call_soon_threadsafe(self._request_loop_shutdown)
            except RuntimeError:
                pass
        deadline = time.monotonic() + _SHUTDOWN_EXIT_FAILSAFE
        while time.monotonic() < deadline:
            loop = self._loop
            if loop is None or not loop.is_running():
                return
            time.sleep(0.25)
        logger.error(
            "Shutdown failsafe: event loop did not unwind within %.0fs "
            "of SIGTERM (agent tasks already stopped); forcing exit "
            "so the supervisor can respawn: pid=%d",
            _SHUTDOWN_EXIT_FAILSAFE,
            os.getpid(),
        )
        self._detach_tunnel()
        # ``start()``'s ``finally`` will not run: hang up the terminal
        # shells, close the streamed Browser tab and the remote tabs,
        # and flush the tab registry from here (idempotent, bounded).
        try:
            self._shutdown_children()
        except Exception:  # noqa: BLE001 — the exit must proceed regardless
            logger.exception("Shutdown failsafe: stopping the daemon's children failed")
        logging.shutdown()
        os._exit(0)

    def _disconnect_mcp_servers(self) -> None:
        """Reap the MCP server children agents left behind.

        :class:`~kiss.agents.sorcar.mcp_servers.MCPManager` keeps one
        long-lived connection per configured MCP server, and a stdio
        server is a **child process** of this daemon.  The manager only
        tears those children down from an ``atexit`` hook, which does
        not run when the daemon is killed, and the daemon itself never
        referenced MCP at all — so every shutdown that was not a clean
        interpreter exit orphaned them.

        Called from every shutdown path (SIGTERM, the blocking
        ``start()`` cleanup, and the embedder/test ``stop_async()``)
        right after the in-flight agent tasks have been joined, so no
        agent can open a fresh connection afterwards.  The managers
        are the process's: :meth:`_shutdown_children` leaves them to a
        server of this process that still serves, and SIGTERM, which
        ends the process, to none.
        ``disconnect_all`` is idempotent, so the repeated calls a
        single shutdown makes are harmless no-ops, and it leaves the
        manager usable for an embedder that starts another server in
        the same process.  A process that never used an MCP server has
        no manager and gets none built here (``disconnect_existing``).
        """
        try:
            from kiss.agents.sorcar.mcp_servers import MCPManager

            MCPManager.disconnect_existing()
        except Exception:  # noqa: BLE001 — shutdown must proceed regardless
            logger.debug("MCP server disconnect failed", exc_info=True)

    def _await_active_merges(self, timeout: float = 30.0) -> None:
        """Wait for interactive merge/discard work to finish.

        The "Auto-commit and merge" / "Discard" action arrives as a
        forwarded command and therefore runs in the event loop's
        default executor.  By then the task that produced the worktree
        has ended, so ``AgentState.task_thread`` is ``None`` and
        :meth:`_stop_active_agent_tasks` — which requires a thread —
        skips the state even though ``busy()`` is true.  Cancelling the
        asyncio handler does not help either: cancelling a future that
        awaits ``run_in_executor`` never stops the running function.

        Unlike an agent task, a merge must not be *stopped*: it stashes,
        commits, checks out and merges, and interrupting it half way
        leaves the user's repository in a state they did not ask for.
        Shutdown therefore *waits* for it, bounded by *timeout* so a
        wedged git invocation cannot hang the process forever.

        The wait is on the merge CLAIM (``AgentState.merge_in_progress``,
        released in the merge's ``finally``), not on the claiming
        thread: the executor worker that runs a merge is a pooled
        thread that outlives the merge, so joining it waited the whole
        grace period after the repository was already merged.

        A merge that already outlived one grace period (the SIGTERM
        handler waits, then :meth:`start`'s ``finally`` waits again)
        is not waited for a second time.

        Args:
            timeout: Maximum wall-clock seconds to wait, in aggregate,
                for all in-flight merges.
        """
        admission = self._agent_server._admission
        tabs = [t for t in _merging_tab_ids(admission) if t not in self._merges_given_up]
        if not tabs:
            return
        logger.warning(
            "Shutdown: waiting up to %.0fs for %d interactive merge(s) "
            "to finish rewriting the repository",
            timeout, len(tabs),
        )
        deadline = time.monotonic() + timeout
        while tabs and time.monotonic() < deadline:
            time.sleep(0.05)
            tabs = [t for t in _merging_tab_ids(admission) if t not in self._merges_given_up]
        if tabs:
            self._merges_given_up.update(tabs)
            logger.error(
                "Shutdown: merge(s) on tab(s) %s did not finish within the "
                "grace period; proceeding without them",
                ", ".join(tabs),
            )

    def _stop_active_agent_tasks(self, timeout: float = 12.0) -> None:
        """Stop in-flight agent worker threads so they unwind cleanly.

        Each task runs in a daemon worker thread spawned by
        :meth:`AgentServer._run_task`.  On process exit those daemon
        threads are killed abruptly, skipping the cleanup ``finally``
        that persists a meaningful ``task_history.result`` and
        broadcasts the outcome.  The row is then left at the
        ``"Agent Failed Abruptly"`` sentinel and the next startup's
        orphan sweep rewrites it to ``"Task terminated unexpectedly
        (process killed)"`` — a *silent* failure the user never sees in
        real time.

        This method reproduces what the user-facing "stop" button does
        (set the cooperative stop event, then inject a
        ``KeyboardInterrupt`` into the worker thread via
        ``PyThreadState_SetAsyncExc``) but, crucially, **joins** each
        worker synchronously so its cleanup ``finally`` runs to
        completion (persisting ``"Task stopped by user"`` and
        broadcasting a final result) before the process exits.  Every
        running worker gets the same cooperative second and then its
        interrupt before any is joined, and before the sweep waits for
        one that ``_cmd_run`` has not started yet: neither that one nor
        a worker that swallows its interrupt takes time from the others.

        The total time spent is bounded by *timeout* seconds across all
        workers so a thread wedged in uninterruptible C code cannot hang
        shutdown indefinitely.  A worker an earlier sweep already
        flagged (``interrupted_by_shutdown``) and gave its grace period
        to is not waited for again: the SIGTERM handler sweeps, then
        :meth:`start`'s ``finally`` sweeps once more.

        Args:
            timeout: Maximum wall-clock seconds to wait, in aggregate,
                for all active worker threads to unwind.
        """
        from kiss.server.task_runner import (
            _state_owns_thread,
            inject_if_owned,
            wait_for_thread_start,
        )

        active: list[
            tuple[str, agent_state.AgentState, threading.Event | None, threading.Thread]
        ] = []
        with agent_state.STATE_LOCK:
            # New runs observed after this point pre-cancel instead of
            # starting: ``_cmd_run``'s start/cancel handshake checks
            # this flag — and each swept state's
            # ``interrupted_by_shutdown`` below — under this same lock
            # immediately before ``thread.start()``, so no run can
            # start AFTER this sweep (audit0903 F1).
            self._agent_server._shutdown_stopping = True
            for task_id, state in agent_state.agent_states.items():
                # The registry is the process's: the runs another
                # server of it admitted are that server's to stop.
                if _admitted_by_locked(state) not in (None, self._agent_server._admission):
                    continue
                thread = state.task_thread
                # Liveness is AgentState.busy(), not is_task_active
                # alone: the worker raises that flag only after
                # _cmd_run has started it, and a task swept in that
                # window is abandoned outright — no stop event, no
                # join, no cleanup finally — leaving its history row
                # stranded at the abrupt-failure sentinel (F08-2).
                if (
                    thread is not None
                    and state.busy()
                    and not state.interrupted_by_shutdown
                ):
                    state.interrupted_by_shutdown = True
                    active.append((task_id, state, state.stop_event, thread))
            # The workers already running come first.  One ``_cmd_run``
            # registered and has not started is waited for below, until
            # the deadline when the registry write that holds its start
            # is slow: a running worker behind it got its interrupt only
            # then, and its cleanup was cut off by the exit.
            active.sort(key=_shutdown_worker_unstarted)

        if not active:
            return

        deadline = time.monotonic() + timeout
        for _tab_id, _state, stop_event, _thread in active:
            if stop_event is not None:
                stop_event.set()

        # The pre-emptive persistence runs beside the joins, on a thread
        # of its own: it waits for the history write lock (no bound)
        # and, behind another writer, for SQLite's busy timeout, and
        # inline it kept the whole shutdown behind a stuck writer, the
        # deadline not even started.  Its rewrite touches only rows
        # still at the creation sentinel, so a worker that finishes its
        # cleanup first is never clobbered.  Where that thread cannot
        # start (thread exhaustion is exactly when an operator sends
        # SIGTERM) the sweep goes on without it: the tasks are flagged
        # as swept by now, so a later sweep skips them all, and raising
        # here left the workers neither interrupted nor joined.
        task_ids = {task_id for task_id, _, _, _ in active}
        persist = _start_shutdown_persistence(task_ids)

        logger.warning(
            "Shutdown: stopping %d in-flight agent task(s) before exit: %s",
            len(active),
            ", ".join(tab_id for tab_id, _, _, _ in active),
        )

        # Every worker gets the same cooperative second and then its
        # interrupt, before any is joined against the deadline.
        # Joined one after another, a worker that swallowed its
        # interrupt held the sweep until the deadline, and the ones
        # behind it were interrupted only then: their cleanup was cut
        # off by the exit.
        cooperative = min(deadline, time.monotonic() + 1.0)
        started: list[tuple[str, threading.Thread]] = []
        for tab_id, state, _stop_event, thread in active:
            # A worker registered by ``_cmd_run`` but not yet started
            # cannot be joined (``Thread.join`` raises before start).
            # Wait for the start — or for ``_cmd_run``'s pre-start
            # handshake to cancel the run, whose terminal cleanup
            # clears ``state.task_thread`` and drops ownership — via
            # the same primitive the Stop watchdog uses (audit0903 F1).
            if not wait_for_thread_start(
                thread,
                partial(_shutdown_state_owns_thread, state, thread),
                deadline=deadline,
            ):
                continue
            started.append((tab_id, thread))
            thread.join(timeout=max(0.0, cooperative - time.monotonic()))
            if thread.is_alive():
                # Ownership is re-checked under STATE_LOCK immediately
                # before injecting, exactly like the Stop watchdog.
                # "Still alive" does not mean "still ignoring the
                # stop": the worker may have honoured the cooperative
                # event already and be inside its legitimate cleanup
                # ``finally`` (persisting the interrupted row can wait
                # out SQLite's busy timeout), which this sweep exists
                # to let finish — injecting there aborted the very
                # persistence/broadcast it wants.  The predicate also
                # refuses while the thread performs the state's own
                # post-task worktree merge (a merge is awaited, never
                # stopped).  Unlike the watchdog, the sweep keeps
                # joining after a refusal: the cleanup must finish
                # before the process exits.
                inject_if_owned(thread, partial(_state_owns_thread, state, thread))
        for tab_id, thread in started:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
            if thread.is_alive():
                self._stuck_workers.append((tab_id, thread))
                logger.warning(
                    "Shutdown: agent task %s did not stop within timeout; "
                    "it may be persisted as a process-killed task",
                    tab_id,
                )
        if persist is None:
            # The workers that ended have given their threads back: the
            # rewrite gets one more start.  Without a thread there is
            # no rewrite (made here, nothing bounds its wait for the
            # history write lock), and a task whose worker did not
            # stop is persisted as process-killed by the next start.
            persist = _start_shutdown_persistence(task_ids)
        if persist is not None:
            persist.join(max(0.0, deadline - time.monotonic()))

    def _install_signal_handlers(self) -> None:
        """Register handlers for catchable termination signals.

        SIGKILL cannot be caught, but SIGTERM (``pkill``, ``systemd
        stop``) and SIGHUP (terminal closed) can — and are the most
        common non-OOM kill causes.  Both are routed through
        :meth:`_handle_shutdown_signal`.  Registration is best-effort:
        it silently no-ops when not on the main thread or when the
        signal is unsupported on the current platform.  What handled a
        signal before is noted first (a signal that lands right after
        the registration ends :meth:`start` at once), for
        :meth:`_restore_signal_handlers`; a handler that Python did not
        install cannot be given back and counts as the default.
        """
        for sig in _SHUTDOWN_SIGNALS:
            before = signal.getsignal(sig)
            self._signals_before[sig] = signal.SIG_DFL if before is None else before
            try:
                signal.signal(sig, self._handle_shutdown_signal)
            except (OSError, ValueError):
                del self._signals_before[sig]

    def _restore_signal_handlers(self) -> None:
        """Give each signal still routed to this server back to what handled it before.

        The last of :meth:`start`'s cleanup, which the signals do not
        interrupt (:meth:`_handle_shutdown_signal`).  Left with the
        stopped server they were ignored for the rest of the process's
        life: its handler only logs once the shutdown began.
        """
        while self._signals_before:
            sig, before = self._signals_before.popitem()
            if signal.getsignal(sig) == self._handle_shutdown_signal:
                signal.signal(sig, before)

    def start(self) -> None:
        """Start the server (blocks until interrupted).

        Call this from the main thread.  Press Ctrl-C to stop.
        """
        _raise_open_file_limit()
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        pid = os.getpid()
        logger.info(
            "Server starting: pid=%d python=%s platform=%s "
            "work_dir=%s host=%s port=%d",
            pid,
            sys.version.split()[0],
            platform.platform(),
            self.work_dir,
            self.host,
            self.port,
        )
        logger.info("Initial memory: rss=%.1fMB pid=%d", _rss_mb(), pid)
        stall_watchdog = None
        switch_interval = sys.getswitchinterval()
        # The preparation is inside the ``try``: a signal that lands in
        # it finds no loop and raises ``KeyboardInterrupt`` right here
        # (:meth:`_handle_shutdown_signal`), which gets the cleanup of
        # the ``finally`` like one that lands in the loop.
        try:
            # A GIL-holding stall (2026-09-12: a quadratic regex over a
            # 5.8 MB tool result) freezes every thread, including logging;
            # the C-level watchdog still dumps all thread stacks to stderr.
            # Disarmed at the end of the ``finally`` below so an in-process
            # restart (or a test) does not leave a heartbeat thread behind.
            stall_watchdog = start_stall_watchdog()

            self._install_signal_handlers()
            # Index the home directory for the ``@``-mention picker now, on
            # the registry's worker thread, so the first ``@`` in any tab
            # below it answers from a warm index instead of waiting on a
            # scan (a restart reloads the persisted listings in well under
            # a second).
            file_index = self._agent_server._file_index
            file_index.ensure(file_index.home)
            # The daemon owns the Chrome extension bridge whenever the
            # ``chrome_bridge`` setting is on (``saveConfig`` starts it too).
            chrome_bridge.start_if_enabled()

            # The loop's thread must not wait for the GIL behind every
            # busy agent thread for 5 ms each (:data:`_SWITCH_INTERVAL`).
            sys.setswitchinterval(_SWITCH_INTERVAL)
            logger.info(
                "Thread switch interval: %gms (the interpreter's own: %gms)",
                _SWITCH_INTERVAL * 1000, switch_interval * 1000,
            )
            asyncio.run(self._serve_async())
            if self._shutdown_initiated:
                logger.info("Server shutting down: pid=%d (SIGTERM)", pid)
        except KeyboardInterrupt:
            logger.info("Server shutting down: pid=%d (KeyboardInterrupt)", pid)
        finally:
            self._shutdown_initiated = True
            # The interpreter's own interval again, for a process that
            # outlives the server (a test's).  Half a microsecond more:
            # the interval is kept in whole microseconds, cut off.
            sys.setswitchinterval(switch_interval + 5e-7)
            # Detach the tunnel FIRST (mirrors _shutdown_on_sigterm's
            # step 0).  This ``finally`` also serves the
            # KeyboardInterrupt / pre-loop-SIGTERM paths, which never
            # ran the sigterm thread's early detach; running the slow
            # cleanups below first would reopen the window where an
            # impatient supervisor's SIGKILL leaves the spawned
            # cloudflared without its stderr drain shim (SIGPIPE
            # death -> rotated public URL).  A no-op when the sigterm
            # thread already detached.
            try:
                self._detach_tunnel()
                self._shutdown_children()
                chrome_bridge.ChromeBridge.shutdown()
            finally:
                if stall_watchdog is not None:
                    stall_watchdog.stop()
                self._restore_signal_handlers()
            logger.info("Server stopped: pid=%d", pid)
            self._force_exit_if_worker_stuck()

    def _force_exit_if_worker_stuck(self) -> None:
        """Force-exit when an agent worker outlived the shutdown sweep; :meth:`start`'s last step.

        The sweep (:meth:`_stop_active_agent_tasks`) cannot end a worker
        that waits outside Python: an injected interrupt is raised only
        once the thread runs bytecode again, and a wait on a lock, a
        child process or a socket runs none.  Returning from
        :meth:`start` with such a worker began the interpreter's exit,
        which joins every non-daemon thread with no bound (the pool
        threads the worker waits for among them) while every further
        SIGTERM is ignored (:attr:`_shutdown_initiated`).  On 2026-11-22
        a sync blocked on ssh left the daemon like that, neither serving
        nor exiting, its supervisor unable to respawn it, until the
        machine was rebooted.

        Everything :meth:`start` cleans up is done by now; the exit
        skips the interpreter's exit hooks, as the failsafe of
        :meth:`_shutdown_on_sigterm` does.  A worker that ended after
        the sweep gave up on it forces nothing.  Only on the main
        thread, where :meth:`start` is the process's last call: on any
        other (a test, an embedding) the process is the caller's to end.
        """
        stuck = [tab_id for tab_id, thread in self._stuck_workers if thread.is_alive()]
        if not stuck or threading.current_thread() is not threading.main_thread():
            return
        logger.error(
            "Shutdown: the worker thread of agent task(s) %s is still running; "
            "forcing exit so the supervisor can respawn: pid=%d",
            ", ".join(stuck),
            os.getpid(),
        )
        logging.shutdown()
        os._exit(0)

    def _shutdown_children(self) -> None:
        """Stop everything the daemon owns besides its listeners and tunnel.

        The one shutdown sequence shared by :meth:`start`'s ``finally``
        (called inline, the loop is gone) and :meth:`stop_async` (run
        through ``asyncio.to_thread``, the loop is still serving the
        final frames).  Blocking, with bounded waits: in-flight agent
        worker threads (12 s aggregate), interactive merges/discards
        running in the default executor (30 s aggregate — they rewrite
        the repository, so nothing else is torn down before them),
        MCP servers (the process's, like the talk player below: both
        are left to the tasks of a server of this process that still
        serves, :data:`_live_servers`, and end with the one that stops
        last), the tab registry's deferred re-save (a no-op when
        the last save succeeded, and left out by a server that never
        listened) before its file is let go for the next daemon
        (:meth:`TabRegistry.release`), the streamed Browser tab (unregistered
        as the hand-off target first, so a later hand-off in this process
        falls back to the default browser, then closed rather than
        killed by the driver at process exit), terminal-tab shells (hung
        up, killed when they ignore it), what the daemon runs between its
        users (:meth:`_stop_user_services`), the streams of tabs running on
        remote machines, the brand's sign-in hook (SIGTERM, killed when
        it ignores it: its kill thread would not survive the interpreter's
        exit), the brand's ``services.d`` helpers (the same), the talk
        clip playing on this machine's speakers (its player has a session
        of its own, and the failsafe's ``os._exit`` skips the exit hook
        that would end it), the
        SEA-registry watcher, the ``@``-picker's file-index worker
        (joined after its queue is closed: ``stop_async`` used to leave
        it blocked on the queue, retaining the server, L2-2), the
        ghost-text autocomplete worker (the same, L2-1) and, last, once
        nothing works in a guest's store any more, the stores: each is
        sealed (:meth:`_stop_guest_services`).  Every step is
        idempotent: the SIGTERM thread runs the first three early.
        """
        from kiss.server import talk_player

        self._stop_active_agent_tasks()
        self._await_active_merges()
        self._leave_live_servers()
        _end_for_the_process(self._disconnect_mcp_servers)
        # A daemon that never listened holds the tabs it read when it was
        # built, and the one serving the home has changed them since.
        if self._listened:
            self._agent_server.tab_registry.flush()
        self._agent_server.tab_registry.release()
        self._uninstall_browser_handoffs()
        self._agent_server.browser_tabs.shutdown()
        self._agent_server.terminals.shutdown()
        self._stop_user_services()
        self._server_api.remote_tabs.close_all()
        self._server_api.remote_views.close_all()
        self._server_api.signin.shutdown()
        self._services.stop()
        self._hosted_sync.set()
        _end_for_the_process(talk_player.shutdown)
        self._stop_sea_command_watcher()
        self._agent_server._file_index.stop()
        self._agent_server._stop_complete_worker()
        self._stop_guest_services()

    async def start_async(self) -> None:
        """Start the server asynchronously (for use in existing event loops).

        Returns after the server is listening.  The caller must keep
        the event loop running.

        Serialised against :meth:`stop_async` with
        :attr:`_lifecycle_lock` (F4-05): without it a concurrent stop
        could tear down the fields bound so far and return while this
        still-running setup binds the remaining listeners afterwards,
        resurrecting the server after shutdown completed.

        A setup that fails or is cancelled after it started the tunnel
        stops that tunnel too (:meth:`_stop_tunnel`, off the loop, on
        top of :meth:`_setup_server`'s own rollback): with no listener
        and no watchdog nothing would ever supervise or adopt the
        spawned ``cloudflared``, and a spawn still in flight on its
        thread reaps its child instead of installing it
        (:attr:`_tunnel_stopped`).  The URL file it published, which
        now advertises a closed listener, goes the same way
        (:meth:`_remove_own_url_file`, after the write still in flight
        when the cancel landed), and publication is closed first
        (:meth:`_enter_shutdown`, the first step of the setup's
        rollback, as it is of :meth:`stop_async`): the
        write queued in the executor but not yet at its lock would
        otherwise publish the file after the removal.  The instance is
        done for, as after a stop, so once its listener was bound
        (:attr:`_listened`) its children are stopped as a stop does
        (:meth:`_shutdown_children`): it took commands from then on,
        and an agent task started since would otherwise run on with
        nothing left to stop it.  A setup that never listened admitted
        none: the tasks in the process's registry are another server's
        and are left alone.  The blocking :meth:`start` keeps its
        tunnel on purpose, for the next daemon to adopt.

        A server that serves already is left as it is, whichever start
        made it serve: a second one bound listeners of its own, and a
        stop closes those of the last start alone.
        """
        _raise_open_file_limit()
        _shorten_switch_interval()
        async with self._lifecycle_lock:
            if self._shutdown_initiated or self._ws_server is not None:
                return
            try:
                await self._setup_server()
            except BaseException:
                await _off_loop_to_the_end(self._undo_start)
                raise

    def _undo_start(self) -> None:
        """Stop what the rollback of its setup leaves to a failed :meth:`start_async`.  Blocking."""
        if self._listened:
            self._shutdown_children()
        self._stop_tunnel()
        self._remove_own_url_file()

    async def start_private_async(self) -> None:
        """Serve local clients only: loopback WSS on an ephemeral port.

        The channel-agent launcher's in-process daemon
        (``_kiss_web_launcher._ensure_api_server``) needs the command
        API without any of the public daemon's duties: no tunnel, no
        URL file, no watchdogs, no cron scheduler.  Binds
        ``127.0.0.1:0`` (the OS picks the port), records the port in
        :attr:`port` and publishes the endpoint file so
        :func:`kiss.agents.sorcar.local_endpoint.connect` finds it.
        Serialised against :meth:`stop_async` like :meth:`start_async`,
        and like it leaves a server that serves already as it is.
        """
        async with self._lifecycle_lock:
            if self._shutdown_initiated or self._ws_server is not None:
                return
            self._attach_loop()
            if self._ssl_context is None:
                self._ssl_context = await asyncio.to_thread(
                    _create_ssl_context, self._ssl_certfile, self._ssl_keyfile, [],
                )
            self._local_only = True
            self.port = 0
            try:
                self._ws_server = await self._serve_wss("127.0.0.1")
                self._listened = True
                self.port = _bound_loopback(self._ws_server)[1]
                self._join_live_servers()
                # As in _bind_listeners: no request is answered while a
                # server of this process ends what the process has one of,
                # and the endpoint file is written off the loop, to its
                # end when this start is cancelled.
                self._may_answer.clear()
                try:
                    await asyncio.to_thread(_await_process_teardown)
                    await _off_loop_to_the_end(self._write_local_endpoint_file)
                finally:
                    self._may_answer.set()
            except BaseException:
                # A cancelled or failed start must not leave a listener
                # (or an endpoint file pointing at one) behind.  It
                # served no connection: it has no children to stop.
                # Counted out before the wait for the endpoint file: a
                # cancellation that lands during it lets nothing after
                # it run.
                self._close_partial_setup()
                self._leave_live_servers()
                await self._withdraw_endpoint()
                raise

    async def stop_async(self) -> None:
        """Stop the server gracefully.

        Mirrors the blocking ``start()`` shutdown path for in-flight
        agent tasks: :meth:`_stop_active_agent_tasks` cooperatively
        stops and **joins** each worker thread (off-loop, since the
        join blocks) so its cleanup ``finally`` persists a real
        result instead of abandoning the row at the "Agent Failed
        Abruptly" sentinel when an embedder shuts down.

        Unlike ``start()`` — which *detaches* the spawned cloudflared
        so the next daemon can adopt it and keep the public URL —
        this path deliberately calls :meth:`_stop_tunnel` to kill the
        tunnel: embedders and tests own their server's full lifecycle
        and must not leak a background cloudflared process.

        Ordering: command ingress is quiesced FIRST — the WSS
        listeners are closed, which also closes every established
        client connection (F4-02) — and only then are the in-flight agent
        worker threads stopped, so a surviving peer cannot launch
        fresh work after the worker sweep (F4-06).  The whole method
        is serialised against :meth:`start_async` with
        :attr:`_lifecycle_lock` (F4-05) so a suspended setup cannot
        resurrect the server after this returns.  A start that holds
        the lock while it waits for its tunnel (a client that asks its
        user to sign in is given a quarter of an hour) has that wait
        ended first: the tunnel is stopped before the lock is waited
        for, as well as after.

        The shutdown itself (:meth:`_stop`) is one task, which this
        call and every call made while it runs wait for behind a
        shield: a caller that is cancelled (an embedder's timeout) is
        cancelled, and the shutdown finishes all the same.  Half of it
        left the listeners serving and the endpoint file advertised
        with the watchdog gone, on a server latched as stopped that
        nothing could start again.
        """
        self._enter_shutdown()
        if self._stop_task is None or self._stop_task.done():
            # Started eagerly: inside the ``try`` of ``_stop`` before
            # anything can cancel it.
            self._stop_task = asyncio.Task(
                self._stop(), loop=asyncio.get_running_loop(), eager_start=True,
            )
        await asyncio.shield(self._stop_task)

    async def _stop(self) -> None:
        """Shut the server down, cancellations notwithstanding: the task of :meth:`stop_async`.

        Only the end of its loop cancels this task: ``asyncio.run``
        cancels every task once its main has returned (an embedder
        whose own wait for the stop was cancelled or timed out), and
        waits for them; an embedder that had cancelled them all itself
        has them cancelled twice.  Each time the steps are gone through
        again, each a no-op where it was done, so that the loop does
        not close on a server that listens and is advertised.
        """
        cancelled = False
        while True:
            try:
                await self._shut_down()
                break
            except asyncio.CancelledError:
                cancelled = True
        if cancelled:
            raise asyncio.CancelledError

    async def _shut_down(self) -> None:
        """Go through the steps of the shutdown (:meth:`stop_async`).

        Each is a no-op where it was done.  The blocking ones are
        waited for to their end, a cancellation included
        (:func:`_off_loop_to_the_end`): the next round of a cancelled
        shutdown (:meth:`_stop`) starts none while the one before is
        still at work.
        """
        if self._lifecycle_lock.locked():
            await _off_loop_to_the_end(self._stop_tunnel)
        async with self._lifecycle_lock:
            await _cancel_task(self._watchdog_task)
            self._watchdog_task = None
            for ping in self._ping_tasks.values():
                await _cancel_task(ping)
            self._ping_tasks.clear()
            await _cancel_task(self._tunnel_check_task)
            self._tunnel_check_task = None
            await _cancel_task(self._tls_refresh_task)
            self._tls_refresh_task = None
            await _cancel_task(self._version_check_task)
            self._version_check_task = None
            await _cancel_task(self._history_archive_task)
            self._history_archive_task = None
            await _cancel_task(self._task_eta_sweep_task)
            self._task_eta_sweep_task = None
            await _cancel_task(self._machines_watch_task)
            self._machines_watch_task = None
            await _cancel_task(self._user_settings_watch_task)
            self._user_settings_watch_task = None
            await _cancel_task(self._deferred_restart_task)
            self._deferred_restart_task = None
            await _cancel_task(self._update_watch_task)
            self._update_watch_task = None
            # The poller that found the server idle before the stop
            # began and is starting its installer (one still waiting
            # was cancelled as the stop began).
            await _cancel_task(self._update_when_idle_task)
            self._update_when_idle_task = None
            await _cancel_task(self._update_models_watch_task)
            self._update_models_watch_task = None
            await _cancel_task(self._republish_task)
            self._republish_task = None
            await _cancel_task(self._announce_task)
            self._announce_task = None
            await self._server_api.cancel_background_replies()
            ws_servers = [
                s for s in (self._ws_server, self._ws_loopback_server)
                if s is not None
            ]
            self._close_ws_listeners(remove_endpoint_file=False)
            for ws_server in ws_servers:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(ws_server.wait_closed(), timeout=2)
            self._ws_server = self._ws_loopback_server = None
            # No page is left to dictate: the sessions of the utterances
            # they were dictating end here, not after the loop.
            await self._dictation.close()
            await self._withdraw_endpoint()
            # The request the inbox watcher is carrying out is answered
            # first (:meth:`_answer_machine_inbox`): only now, when no
            # page and no login reaches this server any more.
            await _cancel_task(self._machine_inbox_task)
            self._machine_inbox_task = None
            # Every child of this daemon (worker threads, merges, MCP,
            # the streamed browser, terminal shells, remote streams):
            # the same sequence as ``start()``'s ``finally``, off the
            # loop so the final frames to connected clients (and any
            # embedder's own tasks) are not frozen by its bounded waits.
            await _off_loop_to_the_end(self._shutdown_children)
            # ``_stop_tunnel`` blocks in ``Popen.wait(timeout=5)`` while
            # cloudflared shuts down; off the loop for the same reason.
            await _off_loop_to_the_end(self._stop_tunnel)
            # Only a URL file this server wrote: a private (loopback-
            # only) daemon shares the home with the canonical kiss-web
            # daemon and never writes the file, so removing it here
            # unlinked the live daemon's URL until its watchdog rewrote
            # it (conc1018 I2-F2); a successor that published its own
            # file while this shutdown ran keeps it.  Off the loop: it
            # waits for a republish still writing.
            if not self._local_only:
                await _off_loop_to_the_end(self._remove_own_url_file)


def _proc_live(starting: bool, proc: subprocess.Popen[bytes] | None) -> bool:
    """Whether a child is being spawned (*starting*) or *proc* is still running."""
    return starting or (proc is not None and proc.poll() is None)


def _submit_spawn[T](
    loop: asyncio.AbstractEventLoop,
    spawned: Callable[[asyncio.Future[Any]], object],  # ``Any``: *spawn* alone decides ``T``
    spawn: Callable[..., T],
    *args: Any,
) -> asyncio.Future[T | None]:
    """Run ``spawn(*args)`` in the default executor, handing its future to *spawned*.

    A submission that raises can leave its job queued all the same: the
    executor queues the job before it starts the thread that then cannot
    be started, and runs it later with no future and nothing watching
    the process.  So the job waits for the verdict given here and spawns
    only when *spawned* is the done-callback of its future.  When this
    raises, the job never spawns and the caller releases its guards.

    Args:
        loop: The server's event loop.
        spawned: Done-callback of the spawn; it owns the caller's guards
            once this has returned.
        spawn: The blocking function that starts the process.
        *args: Its arguments.

    Returns:
        The future of ``spawn(*args)``.
    """
    verdict: ConcurrentFuture[bool] = ConcurrentFuture()
    accepted = False
    try:
        future = loop.run_in_executor(None, _spawn_if_accepted, verdict, spawn, *args)
        future.add_done_callback(spawned)
        accepted = True
    finally:
        # In a ``finally``: no path leaves the job waiting.
        verdict.set_result(accepted)
    return future


def _spawn_if_accepted[T](
    verdict: ConcurrentFuture[bool], spawn: Callable[..., T], *args: Any,
) -> T | None:
    """Executor job of :func:`_submit_spawn`: ``spawn(*args)``, or nothing when refused."""
    return spawn(*args) if verdict.result() else None


async def _wait_exit(proc: subprocess.Popen[bytes]) -> None:
    """Poll until *proc* exits without blocking the event loop."""
    while proc.poll() is None:
        await asyncio.sleep(0.2)


def _resolve_tunnel_settings() -> tuple[str | None, str | None]:
    """Resolve the token and the public URL of the named tunnel to run.

    The Cloudflare tunnel token of the ``CLOUDFLARE_TUNNEL_TOKEN`` env
    var, else of the ``tunnel_token`` key in ``$KISS_HOME/config.json``,
    and the public URL likewise from ``CLOUDFLARE_TUNNEL_URL`` /
    ``tunnel_url`` (:func:`tunnel_backends.named_tunnel
    <kiss.server.tunnel_backends.named_tunnel>`).  They apply in the
    tunneling mode ``cloudflare-named`` only, which is also the mode of
    an installation that has a token and names no mode: in every other
    mode the daemon runs no named tunnel, whatever token is stored.

    Returns:
        A ``(token, url)`` pair where each element is the resolved
        string, or ``None`` when neither env var nor config provides
        that setting or the mode in force is another one.
    """
    if tunnel_backends.resolve_provider() != tunnel_backends.CLOUDFLARE_NAMED:
        return None, None
    token, url = tunnel_backends.named_tunnel()
    return token or None, url or None


def _configured_tunnel_backend() -> TunnelBackend | None:
    """Return the tunnel the user's settings put in place of ``cloudflared``.

    Returns:
        None for the two modes that are ``cloudflared``'s, else the
        tunnel of the mode in force (:mod:`kiss.server.tunnel_backends`).
    """
    return tunnel_backends.create(tunnel_backends.resolve_provider())


_NO_TUNNEL = "This server runs without a tunnel."
"""Why the Settings sheet of a server started without a tunnel changes no tunnel setting."""

_SIGN_IN_FIRST = (
    "nobody is signed in (Settings > \"Access my machine from the Internet\" "
    "signs in with Google or Okta, or turns the free Cloudflare tunnel on "
    "with the remote password)"
)
"""Why a daemon with a remote password still runs no tunnel, for the log."""


def _tunnel_refusal(free: bool) -> str:
    """Return why the daemon must not run its tunnel right now; empty when it may run it.

    A tunnel, of whatever mode, needs a remote password (without one
    the visitors it relays over loopback would be let in) and somebody
    signed in (:func:`tunnel_backends.account
    <kiss.server.tunnel_backends.account>`), but for the free tunnel
    that its owner turned on with that password alone
    (:func:`tunnel_backends.may_publish
    <kiss.server.tunnel_backends.may_publish>`).  The watchdog asks at
    every tick and stops a tunnel that lost either.

    Args:
        free: Whether the tunnel the daemon would run is the free one
            (:meth:`RemoteAccessServer._runs_free_tunnel`).  The daemon
            holds the tunnel's settings as it last read them, and a
            Settings sheet stores them a moment before it has them read
            again: the choice of the free tunnel, once it is in the
            settings, does not let the tunnel of another mode run for
            nobody meanwhile.
    """
    if not load_config().get("remote_password", ""):
        return "the remote password was cleared"
    if not tunnel_backends.may_publish(free):
        return _SIGN_IN_FIRST
    return ""


def _store_tunnel_mode(
    mode: str, token: str, url: str, password_only: bool = False,
    remote_password: str | None = None,
) -> str:
    """Store *mode* as the tunneling mode; return why not, empty when it is stored.

    *token* and *url* are the named tunnel's, *password_only* the
    choice of the free one without a sign-in and *remote_password* the
    remote password that choice is made for, as
    :func:`tunnel_backends.set_mode <kiss.server.tunnel_backends.set_mode>`
    takes them.
    """
    try:
        return tunnel_backends.set_mode(mode, token, url, password_only, remote_password)
    except OSError as exc:  # a TimeoutError on the settings' lock too
        return f"Could not save the settings: {exc}"


def server_class() -> type[RemoteAccessServer]:
    """Return the class of the daemon of this installation.

    :class:`RemoteAccessServer`, which serves one user, the owner of
    the machine.  Where the private features are installed
    (:mod:`kiss.core.singularity`), their subclass of it, which serves
    several users.  Whoever starts the daemon of an installation
    builds this class; :class:`RemoteAccessServer` itself is the
    one-user daemon in every installation.
    """
    private = singularity.module("multiuser.web_server")
    if private is None:
        return RemoteAccessServer
    several_users: type[RemoteAccessServer] = private.MultiUserServer
    return several_users


_OLDER_GENERATION_THRESHOLDS = (5, 1)
"""The collector's second and third threshold in a daemon (Python's are 10 and 10).

With Python's, a full collection comes after a hundred young ones:
after 200,000 containers when all of them stay, which is what loading
code is (the model SDKs, the SEA files), and walking those took 100 ms
and more.  With these it comes after 20,000 at most: a few
milliseconds, after which the :class:`~kiss.server.heap_keeper.HeapKeeper`
freezes what has grown large.  Lower thresholds collect sooner; they
take nothing out of the collector's reach.
"""


def settle_heap() -> None:
    """Take what the process holds now out of the garbage collector's rounds.

    A full collection walks every container the process holds.  The
    modules, classes and tables a daemon loads once are most of them,
    and walking them took 100 to 170 ms each time, in the middle of
    whatever the daemon was sending: a replayed transcript arrived
    that much later, a burst of events at half its rate.  Called once,
    when the daemon's process has loaded its code and is about to
    serve: what is garbage by then is collected, and everything else
    is left alone from then on, so a collection walks only what was
    made since.  An object of today that ends up in a cycle of garbage
    is never freed, which what a process loads at its start does not.

    What the daemon loads after this call (the model SDKs of its
    start-up threads, the SEA files of the first page) is kept out of
    the long walks by a :class:`~kiss.server.heap_keeper.HeapKeeper`,
    which also frees, in a sweep, what a frozen object can leave behind:
    the settlement is the keeper's first freeze, so its sweeps come
    from here on.  The second collection has nothing to walk: it resets the
    collector's count of long-lived objects, so that its next full
    collections come early and small instead of after a quarter of
    the frozen heap has piled up.

    For the process of a daemon only: a process that goes on to do
    something else (a test that starts a server) keeps what it holds
    under the collector.  A process settled again keeps its one
    keeper.
    """
    gc.collect()
    gc.freeze()
    gc.collect()
    gc.set_threshold(gc.get_threshold()[0], *_OLDER_GENERATION_THRESHOLDS)
    HeapKeeper().install().freeze()


_LOADED_WITH_THE_PAGE = re.compile(r'(?:src|href)="/media/([A-Za-z0-9_.-]+)\?v=[0-9a-f]{16}"')
"""A file the page loads as it opens: named in an attribute, with the hash of its bytes."""


def _media_type(name: str) -> str:
    """The ``Content-Type`` the media file *name* is answered with."""
    return mimetypes.guess_type("/media/" + name)[0] or "application/octet-stream"


def warm_page() -> None:
    """Compress the page and the files it loads, before the first browser asks for them.

    A daemon that had just started compressed each of them on its
    first request: 0.19 s of a processor for the 39 files of a first
    page load, 0.11 s of it for ``main.js``, the file the page waits
    for longest.  Its start does it now, in a thread of its own: the
    page, then its files, the largest first.  A request that comes
    meanwhile waits for the result under way
    (:class:`~kiss.server.http_speed.GzipCache`).  The files the page
    loads on demand (the speech recogniser's 5.8 MB) are left to
    their first request.

    Raises:
        OSError: The page's template is missing or cannot be read.
    """
    page = _build_html()
    warm("text/html; charset=utf-8", page.encode("utf-8"))
    files = []
    for name in set(_LOADED_WITH_THE_PAGE.findall(page)):
        body = _read_media_file(name) or b""
        files.append((len(body), name, body))
    for _, name, body in sorted(files, reverse=True):
        warm(_media_type(name), body)


def warm_page_soon() -> None:
    """Start :func:`warm_page` in the thread ``page-warm`` and return at once.

    The warm-up saves time and nothing waits for it.  Where the system
    refuses the thread (the process has as many as it may, or there is
    no memory for a stack) the daemon starts all the same, and
    compresses each file on its first request.
    """
    try:
        threading.Thread(target=warm_page, name="page-warm", daemon=True).start()
    except RuntimeError:
        logger.warning("The page is not compressed ahead: no thread for it", exc_info=True)


def main() -> None:  # pragma: no cover — CLI entry point
    """CLI entry point for the remote access server."""
    import argparse

    parser = argparse.ArgumentParser(description=f"{PRODUCT_NAME} Remote Access Server")
    parser.add_argument(
        "--url", action="store_true",
        help="Print the active remote URL and exit",
    )
    parser.add_argument(
        "--trust-ca", action="store_true",
        help="Install the local CA that signs the webapp's TLS certificate "
        "into this user's browser trust stores (removes the certificate "
        "warning on the Local and LAN URLs) and exit",
    )
    parser.add_argument("--workdir", default=None, help="Working directory")
    args = parser.parse_args()

    if args.url:
        _print_url()
        return
    if args.trust_ca:
        _trust_local_ca()
        return

    _drop_installer_git_env()
    tunnel_token, tunnel_url = _resolve_tunnel_settings()

    suppress_error_dialogs()
    server = server_class()(
        use_tunnel=True,
        tunnel_token=tunnel_token,
        tunnel_url=tunnel_url,
        work_dir=args.workdir,
        tunnel_backend=_configured_tunnel_backend(),
    )
    settle_heap()
    warm_page_soon()
    server.start()


if __name__ == "__main__":
    main()
