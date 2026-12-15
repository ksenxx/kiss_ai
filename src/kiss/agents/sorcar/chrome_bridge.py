"""Bridge between KISS and the user's everyday Chrome via the KISS Sorcar Bridge extension.

Chrome ignores ``--remote-debugging-port`` on the default profile since
Chrome 136, so CDP cannot reach the browser where the user is actually
logged in.  The sanctioned path into that browser is an extension.  The
companion MV3 extension in ``chrome_extension/`` (loaded unpacked by the
user, once) connects over a loopback WebSocket to the server in this
module and executes tab/scripting commands on KISS's behalf.

Protocol (JSON text frames), a mutual challenge-response handshake:

- server -> extension: ``{"type": "challenge", "nonce": "<hex>"}`` at
  connect.
- extension -> server: ``{"type": "hello", "proof": sha256(token+":"+nonce),
  "version": "<the version of the manifest Chrome loaded>"}``;
  a wrong proof gets ``hello_error`` and a 4001 close.  The raw token
  never crosses the wire, so a rogue local process that occupies the
  port learns nothing reusable (each nonce is single-use).  A version
  other than the installed one (:func:`extension_version`) gets
  ``hello_error`` and a 4004 close: Chrome runs a copy of the extension
  it loaded before the installed one was written, and that copy, so
  refused, reloads the extension (see :func:`install_extension`).
- server -> extension: ``{"type": "hello_ok", "proof": sha256(nonce+":"+token)}``;
  the extension verifies this before executing any command, so the rogue
  listener cannot drive the browser either.
- extension -> server: ``{"type": "ping"}`` keepalive; answered with
  ``{"type": "pong"}`` (WebSocket activity keeps the MV3 service worker
  alive).
- server -> extension: ``{"id": N, "cmd": "<name>", "args": {...}, "timeout_ms": T}``;
  *T*, a little less than what is left of the server's own timeout, is the
  command's deadline in the extension (counted from its arrival), so a
  command that runs over is answered with an error while the server still
  listens (it does so for ``_LATE_REPLY_SECS`` past its timeout at most).
- extension -> server: ``{"id": N, "ok": true, "result": ...}`` or
  ``{"id": N, "ok": false, "error": "<message>"}``.
- the DevTools protocol of a tab, for showing the tab to the user
  (:mod:`kiss.agents.sorcar.chrome_mirror`): the commands
  ``debugger_attach`` ``{"tabId", "watch"}`` (answered ``false`` when
  the browser has no such tab), ``debugger_send`` ``{"tabId", "watch",
  "method", "params"}`` and ``debugger_detach`` ``{"tabId", "watch"}``,
  and from the extension, unasked, ``{"type": "debugger_event", "tabId",
  "watch", "method", "params"}`` for every DevTools event of an attached
  tab and ``{"type": "debugger_detached", "tabId", "watch", "reason"}``
  when the attachment ended other than by ``debugger_detach`` (Chrome
  ended it, another attach took the tab, or the server fell behind:
  more than the largest frame waited in the extension's socket for it
  to read).  *watch* is the server's number of one attach: the same
  tab is attached again and again, and what is said of one attachment,
  or a command sent for it, may cross the next attach on the wire.
- extension -> server: ``{"type": "tab_removed", "tabId"}`` for every
  tab the browser closes.

The server binds an ephemeral loopback port.  The port and the token
(generated at server start) are written to ``bridge-config.json`` (created
mode 600) inside the extension's folder (:func:`extension_dir`,
``~/kiss_chrome_extension`` for the stock product), the directory the
bundled extension files are installed into and the one place the
unpacked extension can read them from (it re-reads the file on every
connection attempt, so a restarted daemon on a new port is found
without touching Chrome).  The socket is loopback-only.

The daemon (``chrome_bridge`` setting, on by default) starts the bridge at boot
and takes the config file over; any other KISS process starts it lazily
on the first ``use_my_chrome`` call and leaves the file alone while the
bridge it names is still alive, so a CLI run beside the daemon never
steals the extension from it.

The bridge is one per process and leads into the Chrome of the machine's
owner.  Code that runs for a guest of the machine
(:mod:`kiss.core.user_context`) neither starts nor gets it
(:func:`start_if_enabled`, :meth:`ChromeBridge.instance`).
"""

from __future__ import annotations

import atexit
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import shutil
import socket
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import AbstractContextManager
from itertools import count
from pathlib import Path
from typing import Any

from websockets.sync.client import connect
from websockets.sync.server import Server, ServerConnection, serve

from kiss.core import guest, tool_interrupt
from kiss.core.brand import BRAND, PRODUCT_NAME, chrome_extension_dir_name, render_brand
from kiss.core.config import machine_home
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.locked import ACQUIRE_SLICE_SECONDS, LockTimeoutError, locked_call
from kiss.core.user_config import load_config
from kiss.core.utils import atomic_write_text, seed_file_atomically

logger = logging.getLogger(__name__)

MAX_MESSAGE_BYTES = 64 * 1024 * 1024  # screenshots ride this socket as data URLs
CONFIG_FILE_NAME = "bridge-config.json"

#: What takes the messages the extension sends unasked about one attachment of its
#: debugger: the message and the length of its frame.  Called on the thread that reads
#: every reply of the connection: it must neither wait, nor raise, nor call the bridge.
TabListener = Callable[[dict[str, Any], int], None]
_TAB_MESSAGES = ("debugger_event", "debugger_detached", "tab_removed")

_EXTENSION_SOURCE = Path(__file__).resolve().parent / "chrome_extension"
# The lock of the config's writes and a staging file of an atomic write (kiss.core.utils).
_LOCK_OR_STAGING_FILE = re.compile(r"\..+(\.lock|-[0-9a-f]{32})")
_PROBE_TIMEOUT_SECS = 1.0
_CONFIG_LOCK_TIMEOUT_SECS = 5.0
_REPLY_MARGIN_SECS = 1.0  # the extension's deadline runs at most this much short of ours
# ... and at least this much: Chrome on macOS fires the timer of an extension's
# service worker up to 0.15 s late (Linux 1 ms, Windows 8 ms).
_REPLY_MARGIN_MIN_SECS = 0.3
# A reply that has not come by the caller's timeout is waited for this much longer (the
# timeout again at most) before the extension is taken for dead.  Chromium keeps the process
# of an extension's service worker at background priority (priority 4 on macOS): with every
# core busy its "deadline exceeded" reply came more than _REPLY_MARGIN_SECS after the
# deadline in 24 rounds of 200 (load average 16 to 41) and up to 7.9 s after it (16 to 50).
_LATE_REPLY_SECS = 10.0
# A command that gets the connection with less than this left of its timeout is not sent.  The
# watchdog of its write is set for what is left, and that has to outlast a write to an
# extension that is reading: 0.3 ms as a rule, 11 ms for the slowest of 1000 with every core
# busy.  A watchdog of nothing shut the socket down before the frame was written, every time,
# and one of 9 microseconds right after it.  Nothing is what is left when the wait for the
# connection ends late and still gets it: on macOS a timed wait woke up to 0.15 s after its time.
_SEND_MIN_SECS = 0.05
_PONG_TIMEOUT_SECS = 5.0  # a pong not written by then: the extension stopped reading
_SERVER_EXIT_SECS = 5.0  # a shut-down server's thread leaves its accept loop within moments


def extension_dir() -> Path:
    """Return the install directory of the unpacked extension.

    A folder directly in the user's home directory, named after the
    state directory (:func:`~kiss.core.brand.chrome_extension_dir_name`):
    ``~/kiss_chrome_extension`` for ``~/.kiss``,
    ``~/s10s_chrome_extension`` for a brand whose state directory is
    ``~/.s10s``.  The user picks the folder in Chrome's "Load unpacked"
    dialog, which shows no hidden folder such as ``~/.kiss``.  A state
    directory that is not directly in the home directory
    (``KISS_HOME=/opt/sorcar``, the test suite's temporary one) keeps
    the folder inside it, ``$KISS_HOME/chrome_extension``, where every
    install had it until 2026-11-29: such an installation keeps its
    files together.

    Either way a stable, user-owned path that survives package upgrades
    (Chrome keeps pointing at it) and that stays writable on a read-only
    site-packages install.  Resolved on every call so a ``KISS_HOME`` set
    after import (the test suite's conftest) is honored.

    Returns:
        Absolute path of the extension directory (may not exist yet).
    """
    state = machine_home()
    # Not Path.home(), which raises for a user without a home directory.
    home = Path(os.path.expanduser("~"))
    if state.parent == home:
        return home / chrome_extension_dir_name(state.name)
    return state / "chrome_extension"


def _refuse(error: OSError) -> None:
    """Fail a walk at the folder it could not list (``os.walk`` skips such a folder)."""
    raise error


def _carry_over(old: Path, new: Path) -> None:
    """Copy into the folder *new* what the folder *old* holds and *new* lacks.

    Its files, byte for byte, those of its subfolders too, and the
    subfolders themselves; a symbolic link is carried as a link to the
    same place (the walk does not enter a linked folder).  So deleting
    *old* loses nothing.  Left behind are only the lock and the staging
    files of the bridge's own writes, and what is neither a file, a
    folder nor a link (a pipe, a socket: it has no content to copy, and
    reading a pipe would wait for a writer).  Each file appears in one
    step (Chrome may read the folder at any moment), readable by the
    user alone (``bridge-config.json`` holds the bridge's token), and
    nothing that is in *new* under a name is replaced.

    Raises:
        OSError: When an entry cannot be read or written, or, before
            anything is copied, when a subfolder cannot be listed (what
            is in it would be deleted with *old*).
    """
    for folder, subfolders, names in list(os.walk(old, onerror=_refuse)):
        for name in subfolders + names:
            source = Path(folder, name)
            target = new / source.relative_to(old)
            if source.is_symlink():
                if not os.path.lexists(target):
                    os.symlink(source.resolve(), target, target_is_directory=source.is_dir())
            elif source.is_dir():
                target.mkdir(exist_ok=True)
            elif source.is_file() and not _LOCK_OR_STAGING_FILE.fullmatch(name):
                seed_file_atomically(target, source.read_bytes())


def _link_legacy_dir() -> None:
    """Make ``$KISS_HOME/chrome_extension`` a symbolic link to :func:`extension_dir`.

    Chrome reads an unpacked extension from the path the user once chose,
    for good: the manifest at every start, a worker when the extension is
    switched on, ``bridge-config.json`` at every connection attempt.
    With a link in place of the folder of an earlier install all of that
    leads to the new folder, and nobody has to load the extension again:
    in Chromium 153 an extension loaded from the old folder kept its
    connection through the change, found the next bridge and, after a
    restart of the browser, was the same extension (Chrome derives the
    id from the path it stored) and connected.  A daemon from before the
    move, running until its update restarts it, writes through the link
    too.

    The old folder's files that the new folder lacks are copied first
    (:func:`_carry_over`): the manifest and the workers of the build
    Chrome loaded, the ``bridge-config.json`` of a daemon still running,
    and whatever else was put there.  The link is made under a name of
    its own, which fails where links cannot be made (Windows without the
    privilege) before anything has changed; the old folder is then
    renamed aside, the link renamed to its name, and the folder deleted.
    Only between those two renames is the old path absent, and a run
    killed there, or before the deletion, is finished by the next one.
    A link that leads elsewhere or nowhere is replaced.

    Nothing is done where the folder never moved (a state directory
    outside the home directory) or where no earlier install left one.
    A lock file beside the old folder serialises the change (a daemon
    may start while ``install.sh`` installs).  A failure is logged,
    never raised: the new folder is installed and Settings names it,
    and only an extension loaded from the old one has to be loaded
    again.
    """
    legacy, target = machine_home() / "chrome_extension", extension_dir()
    aside = legacy.with_name(f".{legacy.name}.old")  # the old folder, on its way out
    linked = legacy.resolve() == target.resolve()  # also where the folder never moved
    if (linked or not os.path.lexists(legacy)) and not aside.exists():
        return
    try:
        lock = legacy.with_name(f".{legacy.name}.lock")
        with exclusive_file_lock(lock, timeout=_CONFIG_LOCK_TIMEOUT_SECS):
            if legacy.resolve() != target.resolve():  # not done by another process meanwhile
                link = legacy.with_name(f".{legacy.name}.link")
                link.unlink(missing_ok=True)  # of a run that failed or was killed
                os.symlink(target, link, target_is_directory=True)
                if legacy.is_dir() and not legacy.is_symlink():
                    _carry_over(legacy, target)
                    shutil.rmtree(aside, ignore_errors=True)  # of a run that was killed
                    os.rename(legacy, aside)
                os.replace(link, legacy)
                logger.info("%s is now a link to the Chrome extension's folder %s", legacy, target)
            shutil.rmtree(aside, ignore_errors=True)
    except OSError as e:
        logger.warning(
            "%s could not be made a link to the Chrome extension's folder %s (%s): a Chrome "
            "that loaded the extension from the old folder has to load it from the new one",
            legacy,
            target,
            e,
        )


def bundled_extension(brand: dict[str, str] = BRAND) -> dict[str, bytes]:
    """Return the extension's files as they are installed, by name.

    The manifest names the extension after the brand (``{{PRODUCT_NAME}}
    Bridge``), so a white-label install never shows the stock product
    name in ``chrome://extensions``, and its ``version`` names the build:
    three numbers taken from a hash of both bundled files, so that any
    change to either is a new version.  The worker is the bundled one
    under a name of that build's own, ``background-<version>.js``, which
    the manifest points at (see :func:`install_extension`).

    Args:
        brand: The brand strings (the product's by default).

    Returns:
        The content of every file :func:`install_extension` writes, in
        the order it writes them: the worker, then the manifest.
    """
    worker = (_EXTENSION_SOURCE / "background.js").read_bytes()
    # The placeholders sit inside JSON strings: escape the brand values
    # (a quote or backslash in a product name must not break the file).
    escaped = {key: json.dumps(value)[1:-1] for key, value in brand.items()}
    source = (_EXTENSION_SOURCE / "manifest.json").read_text(encoding="utf-8")
    manifest = json.loads(render_brand(source, escaped))
    digest = hashlib.sha256(worker + json.dumps(manifest).encode("utf-8")).digest()
    # Chrome takes up to four numbers, each at most 65535.
    build = (int.from_bytes(digest[at : at + 2], "big") for at in (0, 2, 4))
    manifest["version"] = "1." + ".".join(map(str, build))
    worker_name = f"background-{manifest['version']}.js"
    manifest["background"]["service_worker"] = worker_name
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    return {worker_name: worker, "manifest.json": text.encode("utf-8")}


def extension_version(brand: dict[str, str] = BRAND) -> str:
    """Return the version of the manifest :func:`install_extension` writes.

    The extension names it in its hello: a bridge takes only the
    extension Chrome loaded from the files that bridge installed.

    Args:
        brand: The brand strings (the product's by default).

    Returns:
        The version, ``1.<n>.<n>.<n>``.
    """
    return str(json.loads(bundled_extension(brand)["manifest.json"])["version"])


def install_extension() -> Path:
    """Install the bundled extension into :func:`extension_dir`.

    Chrome may load the extension at any moment, and it reads a worker in
    two steps, its size and about a millisecond later its bytes: a worker
    replaced in between by a longer one is cut off at the old size, and
    a worker that does not parse is gone until the extension is reloaded.
    So no worker file is ever replaced.  Every build's worker has a file
    of its own, written before the manifest that names it, and the
    manifest, which Chrome reads in one piece, is replaced atomically:
    whichever manifest Chrome reads, the worker it names is there, whole.

    Nor is a worker file removed: those of other builds (the
    ``background.js`` of an install from before this layout among them)
    stay.  A Chrome that loaded a build's manifest starts the worker it
    names from disk whenever the extension is switched on, for as long
    as that Chrome runs: without the file the extension has no worker
    ("Service worker registration failed") until it is reloaded by hand;
    with it the worker runs, is refused by the bridge and reloads the
    extension.  No install can tell whether such a Chrome is left, or
    whether another process is installing that build right now.  A
    worker is some 50 KB, and one is added only when the extension's
    code changes.

    Chrome runs the worker it loaded until the extension is reloaded or,
    the installed version being another by then, until Chrome starts
    again.  The worker reloads the extension itself when a bridge refuses
    its version (``refused`` in ``background.js``).  A worker from before
    that answer keeps running until the user reloads the extension on
    ``chrome://extensions``; the bridge refuses it and says so
    (:meth:`ChromeBridge.call`).

    On Windows the replace of the manifest is not atomic for Chrome,
    which opens the file without sharing deletion.  For an instant
    after the rename, until the handle that renamed the file is closed,
    Chrome is refused ("Manifest is not valid JSON.  File locked."),
    and far more rarely the name is absent inside the replace
    ("Manifest file is missing or unreadable").  A Chrome that loads
    the extension in that instant, some 0.2 ms on an idle machine and
    longer on a loaded one, runs without it until it is started again
    or the extension is loaded again by hand.  An upgrade replaces the
    manifest once, and the reload of a worker that a bridge refused
    comes after the replace: the instant is met by a Chrome that
    happens to start in it.

    No way of replacing the file is rid of that instant.  A POSIX rename
    and ``ReplaceFile`` close the file as the rename does.  A hard link
    put over the name (ntdll's ``FileLinkInformation``) closes it to
    nobody but leaves the name absent now and then.  With Chromium
    started over and over while the manifest was replaced without a
    pause, the extension did not load in 12 of 768 starts with the
    rename and in 12 of 2,016 with the hard link; with every processor
    busy, in 252 of 720 and in 4 of 720.  The hard link is the better
    replace, and for the one replace of an upgrade not worth its code.

    The folder of an install from before the extension moved to the home
    directory becomes a link to this one (:func:`_link_legacy_dir`), so
    a Chrome that loaded the extension from there runs this install.

    Returns:
        The extension directory.
    """
    target = extension_dir()
    target.mkdir(parents=True, exist_ok=True)
    files = bundled_extension()
    for name, data in files.items():
        dest = target / name
        if not dest.exists() or dest.read_bytes() != data:
            atomic_write_text(dest, data.decode("utf-8"), create_mode=0o644)
    _link_legacy_dir()
    return target


class ChromeBridgeError(Exception):
    """Raised when the bridge cannot reach or use the user's Chrome extension."""


class ChromeTabGoneError(ChromeBridgeError):
    """Raised when the browser has no tab of the id a command named."""


def start_if_enabled(enabled: bool | None = None) -> None:
    """Start the process-wide bridge when the ``chrome_bridge`` setting is on.

    Called by the daemon at boot and after every settings save, so the
    extension is reachable from the first ``use_my_chrome`` call.  The
    daemon owns the bridge whenever it runs (``takeover``: its port and
    token replace whatever ``bridge-config.json`` named).  A start
    failure is logged, never fatal: the first tool call retries lazily.
    An already running bridge is kept (switching the setting off takes
    effect at the next daemon start).

    The extension files are installed whatever the setting says:
    Settings names their folder for Chrome's "Load unpacked", and an
    installation that stored the setting as off (the default until
    2026-11-28) would otherwise never get it.

    Called for a guest of the machine (a guest's task, a guest's
    settings) it does nothing: the bridge and its files are the owner's.

    Args:
        enabled: The setting's value for the caller (the task of a
            project that switches the bridge on); ``None`` reads the
            product's setting.
    """
    if ChromeBridge._instance is not None or guest.active():
        return
    try:
        install_extension()
    except OSError as e:  # an unwritable folder
        logger.warning("Chrome extension not installed in %s: %s", extension_dir(), e)
    if not (load_config().get("chrome_bridge") if enabled is None else enabled):
        return
    try:
        bridge = ChromeBridge.instance(takeover=True)
    except ChromeBridgeError as e:
        logger.warning("Chrome bridge not started: %s", e)
        return
    logger.info(
        "chrome bridge serving 127.0.0.1:%d for the extension in %s",
        bridge.port,
        extension_dir(),
    )


def connected_bridge() -> ChromeBridge | None:
    """The bridge this process serves, if an extension is connected to it (starts nothing)."""
    bridge = ChromeBridge._instance
    return bridge if bridge is not None and bridge.extension_connected else None


class _Connection:
    """One authenticated extension connection, its send lock and its commands.

    The locks are reentrant because task threads take them through
    :func:`~kiss.core.locked.locked_call`: a Stop (an injected
    ``KeyboardInterrupt``) landing right after a plain ``with``'s
    acquire would leave the lock held by a dead thread (CPython
    gh-74174), wedging every later command.
    """

    def __init__(self, ws: ServerConnection):
        self.ws = ws
        self.number = 0  # of the connection among all the bridge had, once it has this one
        self.lock = threading.RLock()  # serializes sends
        self.pending: dict[int, Future] = {}
        self.listeners: dict[int, TabListener] = {}  # the number of an attach -> who listens
        self.pending_lock = threading.RLock()  # of pending and listeners
        self.removed: set[int] = set()  # the tabs its browser closed (no id is used twice)


class ChromeBridge:
    """Loopback WebSocket server the KISS Sorcar Bridge extension connects to.

    A process-wide singleton (see :meth:`instance`).  Commands are issued
    with :meth:`call`, which blocks the calling thread until the extension
    answers or the timeout expires.

    Attributes:
        on_tab_removed: Called with the number of a connection and the
            id of every tab its browser closed, on the thread that
            reads the connection (it must not wait); ``None`` for
            nobody.  :meth:`tab_gone` acts on it unless a later
            connection showed a tab of that id.
    """

    _instance: ChromeBridge | None = None
    _instance_lock = threading.RLock()  # taken through locked_call: Stop-safe

    @classmethod
    def instance(cls, takeover: bool = False) -> ChromeBridge:
        """Return the process-wide bridge, starting its server on first use.

        The server is stopped (and its config file withdrawn) at
        interpreter exit, so a finished CLI run never leaves the extension
        pointed at a dead port.

        Args:
            takeover: Passed to :meth:`start` on first use.  The daemon
                starts with ``True``; a lazy start from a tool call keeps
                the default and defers to a live bridge of another process.

        Returns:
            The running :class:`ChromeBridge`.

        Raises:
            ChromeBridgeError: if the server cannot start (see :meth:`start`),
                or the calling code runs for a guest of the machine.
        """
        if guest.active():
            raise ChromeBridgeError(
                "the Chrome bridge leads into the Chrome of the machine's owner: "
                "it is not for a guest of this machine"
            )
        return locked_call(cls._instance_lock, cls._instance_locked, takeover)

    @classmethod
    def _instance_locked(cls, takeover: bool) -> ChromeBridge:
        if cls._instance is None:
            bridge = cls()
            try:
                bridge.start(takeover=takeover)
                atexit.register(bridge.stop)
                cls._instance = bridge
            except BaseException:
                # A Stop (an injected KeyboardInterrupt) landing anywhere before
                # the installation: a live server nobody owns would make every
                # later start defer to it as "another KISS process".  stop()
                # is idempotent: a failed start() has already run it.
                cls._instance = None
                bridge.stop()
                raise
        return cls._instance

    @classmethod
    def shutdown(cls) -> None:
        """Stop the process-wide bridge, if one was started, and forget it.

        The daemon calls this on shutdown; the next :meth:`instance` call
        starts a fresh server.  A no-op when no bridge was started.
        """
        bridge = locked_call(cls._instance_lock, cls._forget_instance_locked)
        if bridge is not None:
            bridge.stop()

    @classmethod
    def _forget_instance_locked(cls) -> ChromeBridge | None:
        bridge, cls._instance = cls._instance, None
        return bridge

    def __init__(self, port: int = 0, write_config: bool = True):
        self._port = port
        self._write_config = write_config
        self._token = secrets.token_hex(16)
        self._ids = count(1)
        self._conn: _Connection | None = None
        self._latest: _Connection | None = None  # the last to connect, connected or not
        # The id of each tab that is shown -> the number of the connection that showed it last.
        self._shown: dict[int, int] = {}
        self._connected = threading.Event()
        self._extension_version = extension_version()
        self._outdated = False  # the last extension to say hello was an older copy
        # Held while _conn and _connected change together: a drop that checks
        # "is this still the live connection?" must not clear a newer one.
        # Reentrant: task threads take it through locked_call (see _Connection).
        self._conn_lock = threading.RLock()
        self._server: Server | None = None
        self._server_thread: threading.Thread | None = None  # serves _server
        self.on_tab_removed: Callable[[int, int], None] | None = None

    @property
    def extension_connected(self) -> bool:
        """True while an authenticated extension connection is live."""
        return self._conn is not None

    def tab_shown(self, origin: int, tab_id: int, show: Callable[[], object]) -> None:
        """Call *show* for the tab *tab_id* an action of the connection *origin* worked in.

        Only while that connection is the last to have connected, and
        its browser has not closed the tab: another browser's tab ids
        are its own, so an answer that outlived its connection shows
        nothing.  A removal is noted before :attr:`on_tab_removed` is
        called, and for nobody too: it may be read before the action's
        caller gets here (the reader wakes the caller and reads on).
        *show* runs under the lock a connecting browser takes its place
        under, in one step with :meth:`tab_gone`: it must not wait.

        Args:
            origin: The number of the connection that answered the
                action (:meth:`call_from`).
            tab_id: The browser's id of the tab.
            show: Shows the tab.
        """
        locked_call(self._conn_lock, self._tab_shown, origin, tab_id, show)

    def _tab_shown(self, origin: int, tab_id: int, show: Callable[[], object]) -> None:
        latest = self._latest
        if latest is not None and latest.number == origin and tab_id not in latest.removed:
            self._shown[tab_id] = origin
            show()

    def tab_gone(self, origin: int, tab_id: int, close: Callable[[], object]) -> None:
        """Call *close* for the tab *tab_id* the browser of the connection *origin* closed.

        Unless a later connection showed a tab of that id since, which
        is another browser's tab.  The tab counts as closed whatever
        became of the connection: a removal read before its browser
        left, or another one connected, still closes what shows that
        tab.  *close* runs under the lock of :meth:`tab_shown`.

        Args:
            origin: The number of the connection that said so.
            tab_id: The browser's id of the tab.
            close: Closes what shows the tab.
        """
        locked_call(self._conn_lock, self._tab_gone, origin, tab_id, close)

    def _tab_gone(self, origin: int, tab_id: int, close: Callable[[], object]) -> None:
        if self._shown.get(tab_id, origin) <= origin:
            self._shown.pop(tab_id, None)
            close()

    @property
    def port(self) -> int:
        """The bound loopback port (resolved after :meth:`start`)."""
        return self._port

    @property
    def token(self) -> str:
        """This server run's auth token (also written to bridge-config.json)."""
        return self._token

    def start(self, takeover: bool = False) -> None:
        """Bind the loopback socket, publish bridge-config.json, serve in a thread.

        With ``write_config`` the bundled extension files are installed
        into :func:`extension_dir` and the bound port and token written
        next to them -- unless the file already names a bridge that still
        answers (another KISS process, normally the daemon) and *takeover*
        is False: then nothing is bound and the caller is told which
        process owns the extension, since Chrome keeps one connection and
        a rewritten file would only strand it once that process exits.

        Args:
            takeover: Publish this server even over a live one (the daemon,
                which owns the extension whenever it runs).

        Raises:
            ChromeBridgeError: if the socket cannot be bound, the extension
                files or the config file cannot be written, the server
                thread cannot start, or another process's bridge owns
                the config file.
        """
        try:
            if self._write_config:
                self._publish(takeover)
            else:
                self._serve(self._bind())
            logger.info("chrome bridge listening on 127.0.0.1:%d", self._port)
        except BaseException:
            # A ChromeBridgeError (a socket bound by then has nobody to serve
            # it; a file written by then, when the thread could not start,
            # names it), or a Stop (an injected KeyboardInterrupt) landing
            # anywhere in here, after the config was written and the server
            # thread started included: a bridge its caller never got would
            # otherwise keep serving and own the file.
            self.stop()
            raise

    def _bind(self) -> Server:
        """Bind the loopback socket; connections queue on it until :meth:`_serve`.

        Raises:
            ChromeBridgeError: the socket cannot be bound.
        """
        try:
            server = serve(
                self._handle,
                "127.0.0.1",
                self._port,
                max_size=MAX_MESSAGE_BYTES,
            )
        except OSError as e:
            raise ChromeBridgeError(f"cannot listen on 127.0.0.1:{self._port}: {e}") from e
        self._server = server
        self._port = server.socket.getsockname()[1]
        return server

    def _serve(self, server: Server) -> None:
        """Serve the bound socket of *server* in a thread.

        Raises:
            ChromeBridgeError: the thread cannot start (thread exhaustion).
        """
        # Recorded before its start: a Stop landing in the start must not
        # leave a serving thread that stop() does not wait for.
        self._server_thread = threading.Thread(
            target=_serve_until_closed, args=(server,), daemon=True
        )
        try:
            tool_interrupt.call_without_injection(self._server_thread.start)
        except RuntimeError as e:
            raise ChromeBridgeError(f"cannot start the bridge server thread: {e}") from e

    def _publish(self, takeover: bool) -> None:
        """Bind, write bridge-config.json and serve, unless a live bridge owns the file.

        The probe for another process's bridge, the write and the server
        thread's start are one critical section under the config lock: two
        processes starting together would otherwise both find no live
        bridge and both publish, and the one whose file lost would serve a
        port no extension ever reads.  The socket is bound after the
        probe: a start that defers to a live bridge (every
        ``use_my_chrome`` call of a CLI run beside the daemon) creates no
        server at all.  The thread starts after the write, still under
        the lock: the next starter's probe (which needs this server's
        challenge frame) waits for the lock and finds it answering, the
        extension's connection queues on the bound socket meanwhile, and
        a file that cannot be written starts no serving loop (websockets
        leaves the loop's selector, a descriptor, to the garbage
        collector).  The
        staged copy of the file has mode 600 from the start (the token
        must never sit in a world-readable file), and the lock keeps a
        predecessor's :func:`_remove_config_if_owned` from unlinking the
        file between its ownership check and its unlink.

        The folder of an install from before the extension moved is
        linked before the probe (:func:`_link_legacy_dir`): a daemon of
        that install, still running, published its bridge there, and a
        start that did not see it would take the extension from it.

        Raises:
            ChromeBridgeError: another process's bridge owns the file and
                *takeover* is False; the extension files or the config
                file cannot be written; the lock stays held past
                :data:`_CONFIG_LOCK_TIMEOUT_SECS`; the socket cannot be
                bound; the thread cannot start.
        """
        config = extension_dir() / CONFIG_FILE_NAME
        try:
            with _config_lock(config):
                _link_legacy_dir()
                if not takeover:
                    other = _live_bridge_port(config)
                    if other is not None:
                        raise ChromeBridgeError(
                            f"another KISS process already serves the Chrome bridge on port "
                            f"{other} (normally the kiss-web daemon, which the extension stays "
                            "connected to); run this task through that process"
                        )
                install_extension()
                server = self._bind()
                atomic_write_text(
                    config, json.dumps({"port": self._port, "token": self._token}), mode=0o600
                )
                self._serve(server)
        except OSError as e:  # an unwritable folder, or the config lock stuck
            raise ChromeBridgeError(f"cannot publish the bridge in {extension_dir()}: {e}") from e

    def stop(self) -> None:
        """Stop the server, close the live connection, fail in-flight commands.

        The config file is removed when it still names this server, so the
        extension reports a missing bridge instead of retrying a dead port
        (a newer bridge's file, recognised by its token, is left alone).
        """
        server, thread = locked_call(self._conn_lock, self._close_listener)
        conn = self._conn  # one read: the handler thread may drop it meanwhile
        if conn is not None:
            self._drop_connection(conn, "bridge server stopped")
            # Shut down before the close, as call()'s timeout path does: a
            # close alone waits up to websockets' close_timeout (10 s) on a
            # peer that stopped reading, and blocks behind a sender stuck
            # in sendall(), which holds the protocol mutex.
            _shutdown_socket(conn.ws.socket)
            try:
                conn.ws.close()  # half-dead handlers keep the extension pinging otherwise
            except Exception:  # noqa: BLE001 - already gone
                logger.debug("Exception caught", exc_info=True)
        if self._write_config:
            _remove_config_if_owned(extension_dir() / CONFIG_FILE_NAME, self._token)
        if server is not None:
            # Last, and holding no lock: it can wait for the handlers of the
            # connections just closed, and nothing above may wait for it.
            _release_server(server, thread)

    def _close_listener(self) -> tuple[Server | None, threading.Thread | None]:
        """Stop listening and hand the server and its thread to one caller, under ``_conn_lock``.

        Under that lock a handshake still in flight (the listener's close
        does not end it) checks, before publishing its connection, that
        this bridge still runs.  Only the ``stop()`` that gets the server
        releases it, so two stops at once (the daemon's shutdown and the
        exit hook) never close its descriptors twice.  Nothing here
        waits: ``Server.shutdown()`` is that caller's, once the lock is
        free (:func:`_release_server`).  The server is forgotten after
        the close: a Stop landing in between leaves it to the next
        ``stop()``, which closes it again (harmless).
        """
        server, thread = self._server, self._server_thread
        if server is not None:
            server.socket.close()
            self._server = self._server_thread = None
        return server, thread

    def wait_for_extension(self, timeout: float) -> bool:
        """Block until an extension is connected or *timeout* seconds pass.

        A bridge started lazily by the first tool call is found by the
        extension on its next reconnect attempt (a few seconds); waiting
        here turns that first call's certain failure into a result.
        Waited in short slices, as the reply is (:func:`_result_before`):
        a task's Stop is not delivered inside one long wait.

        Args:
            timeout: Maximum seconds to wait.

        Returns:
            True when an extension is connected.

        Raises:
            ToolCallInterrupted: When the calling tool call was stopped.
        """
        return tool_interrupt.wait_interruptible(self._connected, timeout)

    def call(self, cmd: str, args: dict[str, Any] | None = None, timeout: float = 30.0) -> Any:
        """Send a command to the extension and wait for its result.

        Args:
            cmd: Command name handled by the extension (e.g. "list_tabs",
                "evaluate").
            args: Command arguments.
            timeout: Seconds to wait for the extension's reply.  A reply still
                missing by then is waited for up to _LATE_REPLY_SECS longer (the
                timeout again at most): an extension short of CPU answers late.

        Returns:
            The extension's ``result`` value.

        Raises:
            ChromeBridgeError: if no extension is connected, the command
                times out, or the extension reports an error.
        """
        return self.call_from(cmd, args, timeout)[0]

    def call_from(self, cmd: str, args: dict[str, Any] | None, timeout: float) -> tuple[Any, int]:
        """:meth:`call`, and the number of the connection that answered (see :meth:`tab_shown`)."""
        conn = self._conn
        if conn is None and self._outdated:
            raise ChromeBridgeError(
                f"Chrome loaded its copy of the {PRODUCT_NAME} Bridge extension before the one "
                f"in {extension_dir()} was installed, and it is not running the new one. Open "
                "chrome://extensions, switch on Developer mode if it is off (Chrome runs the "
                "extension only with it), and click the reload button (the round arrow) on "
                "the extension's card. With Developer mode on, later updates load by "
                "themselves."
            )
        if conn is None:
            raise ChromeBridgeError(
                f"the {PRODUCT_NAME} Bridge extension is not connected. "
                f"Install it once: open chrome://extensions, enable Developer mode, "
                f"click 'Load unpacked' and choose {extension_dir()}. "
                "If it is installed, keep Developer mode on (Chrome switches the extension "
                "off without it) and click its toolbar icon to wake it."
            )
        return self._request(conn, cmd, args, timeout), conn.number

    def attach_debugger(self, tab_id: int, listener: TabListener, timeout: float) -> int:
        """Attach the extension's debugger to a tab; what it says of the tab goes to *listener*.

        The listener gets the tab's DevTools events (``debugger_event``)
        and, last, a ``debugger_detached`` with the ``reason`` they
        ended for: Chrome detached the debugger (the tab was closed),
        another attach took the tab, the server fell behind what the
        extension sent it, or the extension's connection was lost.  It
        is registered on the connection the command goes to,
        before the command: the events follow the attach at once, and a
        connection that is lost tells the listeners it had.

        Args:
            tab_id: Chrome's id of the tab.
            listener: What takes the messages of this attachment.
            timeout: Seconds to wait for the extension's reply.

        Returns:
            The number of this attachment, for :meth:`detach_debugger`.

        Raises:
            ChromeTabGoneError: The browser has no such tab (any more).
            ChromeBridgeError: No extension is connected, or it could
                not attach (the message is Chrome's: the tab shows a
                page that may not be debugged).
        """
        conn = self._conn
        if conn is None:
            raise ChromeBridgeError(f"the {PRODUCT_NAME} Bridge extension is not connected")
        watch = next(self._ids)  # no other attachment's, on this connection or a later one
        locked_call(conn.pending_lock, conn.listeners.__setitem__, watch, listener)
        try:
            command = {"tabId": tab_id, "watch": watch}
            if not self._request(conn, "debugger_attach", command, timeout):
                raise ChromeTabGoneError(f"the browser has no tab {tab_id} any more")
        except BaseException:
            locked_call(conn.pending_lock, conn.listeners.pop, watch, None)
            raise
        return watch

    def detach_debugger(self, tab_id: int, watch: int, timeout: float) -> None:
        """Detach the extension's debugger from a tab, and tell the attachment's listener no more.

        Nothing is sent for an attachment that is over (Chrome ended
        it, another attach took the tab, its connection was lost): the
        tab's debugger is not its to detach.

        The detach is asked for until the extension has answered it or
        its connection is gone, which takes the tab's debugger along.
        One given up while the connection lives (other commands kept
        it busy for *timeout*, so it was never sent) would leave the
        debugger on the tab, with no listener left to detach it by.

        Args:
            tab_id: Chrome's id of the tab.
            watch: The attachment, as :meth:`attach_debugger` numbered it.
            timeout: Seconds to wait for the extension's reply, each time.

        Raises:
            ChromeBridgeError: The extension did not detach: its
                connection was lost meanwhile.
        """
        conn = self._conn
        if conn is None:
            return
        if locked_call(conn.pending_lock, conn.listeners.pop, watch, None) is None:
            return
        command = {"tabId": tab_id, "watch": watch}
        while True:
            try:
                self._request(conn, "debugger_detach", command, timeout)
                return
            except ChromeBridgeError:
                if self._conn is not conn:
                    raise

    def _request(
        self, conn: _Connection, cmd: str, args: dict[str, Any] | None, timeout: float
    ) -> Any:
        """Send *cmd* on *conn* and wait for its reply, as :meth:`call` describes."""
        msg_id = next(self._ids)
        fut: Future = Future()
        # The deadline covers queueing behind other sends too: a caller whose
        # command never got on the wire inside its timeout fails instead of
        # stacking up behind a wedged peer.  So does one that gets the
        # connection only as its timeout ends (_send does not write it).
        deadline = time.monotonic() + timeout
        # Registered through completion inside one try, every lock taken
        # through locked_call: a Stop (an injected KeyboardInterrupt) landing
        # anywhere in between, including right after a blocking acquire
        # returned (CPython gh-74174), leaves neither the entry nor a lock
        # behind.
        try:
            locked_call(conn.pending_lock, conn.pending.__setitem__, msg_id, fut)
            try:
                locked_call(
                    conn.lock, self._send, conn, msg_id, cmd, args, deadline,
                    acquire_timeout=max(deadline - time.monotonic(), 0.0),
                )
            except LockTimeoutError:
                raise ChromeBridgeError(
                    f"the extension connection stayed busy past {timeout:.0f}s; "
                    f"'{cmd}' was not sent"
                ) from None
            try:
                return _result_before(fut, deadline + min(timeout, _LATE_REPLY_SECS))
            except TimeoutError:
                # A peer that stops answering would wedge every later command
                # behind its stuck socket; drop it so the extension reconnects
                # fresh.  The socket is shut down before the close: a close
                # alone waits up to websockets' close_timeout (10 s) for a
                # close frame this peer does not send, and blocks behind a
                # sender stuck in sendall(), which holds the protocol mutex;
                # the shutdown fails that write, gives the peer end-of-file
                # and makes the close return at once.
                if self._conn is conn:
                    self._drop_connection(conn, "command timed out")
                    _shutdown_socket(conn.ws.socket)
                    try:
                        conn.ws.close()
                    except Exception:  # noqa: BLE001 - already gone
                        logger.debug("Exception caught", exc_info=True)
                raise ChromeBridgeError(
                    f"the extension did not answer '{cmd}' within {timeout:.0f}s"
                ) from None
        finally:
            locked_call(conn.pending_lock, conn.pending.pop, msg_id, None)

    def _send(
        self, conn: _Connection, msg_id: int, cmd: str, args: dict[str, Any] | None, deadline: float
    ) -> None:
        """Write the command frame to *conn* (its send lock held) before *deadline*.

        The extension's deadline runs a little short of ours (a tenth,
        _REPLY_MARGIN_MIN_SECS at least and _REPLY_MARGIN_SECS at most,
        never more than half of what is left): its "deadline exceeded"
        reply arrives while we still wait, instead of our timeout dropping
        the connection and every other command in flight.

        Raises:
            LockTimeoutError: less than _SEND_MIN_SECS is left before
                *deadline*, the send lock having come that late: nothing
                is written, and the connection stays.
            ChromeBridgeError: the frame could not be written; the
                connection is dropped.
        """
        budget = max(deadline - time.monotonic(), 0.0)
        if budget < _SEND_MIN_SECS:
            raise LockTimeoutError(f"{budget:.3f}s were left to send '{cmd}' in")
        margin = min(max(budget / 10, _REPLY_MARGIN_MIN_SECS), _REPLY_MARGIN_SECS, budget / 2)
        timeout_ms = round((budget - margin) * 1000)
        frame = json.dumps({"id": msg_id, "cmd": cmd, "args": args or {}, "timeout_ms": timeout_ms})
        self._write(conn, frame, budget, f"'{cmd}'")

    def _write(self, conn: _Connection, frame: str, budget: float, what: str) -> None:
        """Write *frame* to *conn* (its send lock held) within *budget* seconds.

        The socket write has no deadline of its own: once a peer that
        stopped draining its socket has filled the buffers, ``sendall``
        blocks for good.  A watchdog shuts the socket down when the
        budget passes mid-write (``shutdown`` takes none of websockets'
        mutexes and fails the blocked write), and the connection is then
        dropped like any other failed send.  The watchdog is bound to
        *conn*'s socket and cuts nothing once the write has returned:
        ``cancel()`` does not stop a timer whose thread is already in
        its body, so the cut and the end of the write both go through
        the ``settled`` lock, which the write keeps once it has it.

        Raises:
            ChromeBridgeError: the frame could not be written (*what*
                names it); the connection is dropped.
        """
        cut = threading.Event()
        settled = threading.Lock()
        watchdog = threading.Timer(budget, _cut_socket, (conn.ws.socket, cut, settled))
        try:
            tool_interrupt.call_without_injection(watchdog.start)
            conn.ws.send(frame)
        except Exception as e:
            if self._conn is conn:
                self._drop_connection(conn, "send failed")
            if cut.is_set():
                raise ChromeBridgeError(
                    f"the extension stopped reading; {what} could not be sent within "
                    f"the {budget:.0f}s left of its timeout"
                ) from None
            raise ChromeBridgeError(f"lost the extension connection: {e}") from e
        finally:
            watchdog.cancel()
            settled.acquire()  # waits out a cut under way: two calls that never block

    # -- connection handling (server thread) -------------------------------

    def _handle(self, ws: ServerConnection) -> None:
        # Mutual challenge-response: the raw token never crosses the wire, so
        # a rogue loopback listener occupying the port learns nothing it can
        # reuse (each nonce is single-use), and the extension verifies the
        # server's proof before executing any of its commands.
        conn = _Connection(ws)
        nonce = secrets.token_hex(16)
        try:
            ws.send(json.dumps({"type": "challenge", "nonce": nonce}))
            first = json.loads(ws.recv(timeout=10))
            expected = _proof(self._token, nonce)
            if first.get("type") != "hello" or not hmac.compare_digest(
                expected, str(first.get("proof", ""))
            ):
                try:
                    ws.send(json.dumps({"type": "hello_error", "error": "bad token"}))
                    ws.close(4001, "bad token")
                except Exception:  # noqa: BLE001 - peer already gone
                    logger.debug("Exception caught", exc_info=True)
                return
            if first.get("version") != self._extension_version:
                # Chrome runs a copy of the extension it loaded before these
                # files were installed, or another process's install replaced
                # them: they are put back, and the worker, so refused, finds
                # another version on disk than its own and reloads the
                # extension.  A worker from before that answer existed runs
                # on: the user reloads the extension once.
                self._outdated = True
                if self._write_config:
                    install_extension()
                ws.send(json.dumps({"type": "hello_error", "error": "outdated extension"}))
                ws.close(4004, "outdated extension")
                return
            ws.send(json.dumps({"type": "hello_ok", "proof": _proof(nonce, self._token)}))
            with self._conn_lock:
                if self._server is None:  # stopped while this handshake was in flight
                    return  # closed on return: the extension looks for a live bridge
                conn.number = next(self._ids)
                old, self._conn = self._conn, conn
                self._latest = conn
                self._connected.set()
                self._outdated = False
            if old is not None:  # a second Chrome profile connected: keep the newest
                # Closed off this thread: the close waits up to websockets'
                # close_timeout (10 s) for the old peer's close frame, and a
                # wedged old peer would hold this connection's reads (below)
                # for that long, so a short command on the healthy new
                # connection would time out and drop it.
                threading.Thread(target=_close_replaced, args=(old.ws,), daemon=True).start()
            logger.info("chrome bridge extension connected")
            while True:
                frame = ws.recv()
                self._on_message(conn, json.loads(frame), len(frame))
        except Exception:  # noqa: BLE001 - any recv/parse failure ends the connection
            logger.debug("Exception caught", exc_info=True)
        finally:
            self._drop_connection(conn, "extension disconnected")

    def _on_message(self, conn: _Connection, msg: dict[str, Any], size: int) -> None:
        if msg.get("type") in _TAB_MESSAGES:
            self._on_tab_message(conn, msg, size)
            return
        if msg.get("type") == "ping":
            # Bounded like a command's write: unbounded, a pong to a peer
            # that stopped reading held the send lock for good, so every
            # command failed as busy while the peer still counted as live.
            with conn.lock:
                self._write(conn, json.dumps({"type": "pong"}), _PONG_TIMEOUT_SECS, "the pong")
            return
        msg_id = msg.get("id")
        if not isinstance(msg_id, int):
            return
        with conn.pending_lock:
            fut = conn.pending.pop(msg_id, None)
        if fut is None:
            return
        if msg.get("ok"):
            fut.set_result(msg.get("result"))
        else:
            fut.set_exception(ChromeBridgeError(str(msg.get("error", "extension error"))))

    def _on_tab_message(self, conn: _Connection, msg: dict[str, Any], size: int) -> None:
        """Hand what the extension says of a tab, unasked, to whom it is for.

        A removed tab is told to :attr:`on_tab_removed`.  An event, and
        the end of an attachment (the last its listener gets), go to the
        listener of the attachment they name: one that is over has none.
        """
        if msg["type"] == "tab_removed":
            conn.removed.add(msg["tabId"])
            removed = self.on_tab_removed
            if removed is not None:
                removed(conn.number, msg["tabId"])
            return
        watch = msg.get("watch", 0)  # no attach has the number 0
        with conn.pending_lock:
            if msg["type"] == "debugger_event":
                listener = conn.listeners.get(watch)
            else:
                listener = conn.listeners.pop(watch, None)
        if listener is not None:
            listener(msg, size)

    def _drop_connection(self, conn: _Connection, reason: str) -> None:
        # Also run on task threads (call()'s timeout path, stop()), so both
        # sections go through locked_call (see _Connection).
        def forget() -> None:
            if self._conn is conn:
                self._conn = None
                self._connected.clear()

        def take_pending() -> list[Future]:
            pending = list(conn.pending.values())
            conn.pending.clear()
            return pending

        locked_call(self._conn_lock, forget)
        for fut in locked_call(conn.pending_lock, take_pending):
            if not fut.done():
                fut.set_exception(ChromeBridgeError(reason))
        lost = f"the connection to the Bridge extension was lost ({reason})"
        for listener in locked_call(conn.pending_lock, _take_listeners, conn):
            listener({"type": "debugger_detached", "reason": lost}, 0)


def _take_listeners(conn: _Connection) -> list[TabListener]:
    """The listeners of a connection that is over; it keeps none."""
    listeners = list(conn.listeners.values())
    conn.listeners.clear()
    return listeners


def _result_before(fut: Future, deadline: float) -> Any:
    """Return *fut*'s result, waiting until *deadline* in short slices.

    ``Future.result(timeout)`` blocks in one C-level lock wait, where an
    injected ``KeyboardInterrupt`` (a task Stop) is not delivered: a Stop
    would wait out the whole command timeout.  Sliced like the lock
    acquisitions of :func:`~kiss.core.locked.locked_call`, the Stop lands
    within :data:`~kiss.core.locked.ACQUIRE_SLICE_SECONDS`, between two
    slices: raised as a slice takes the future's lock, it left that lock
    held and the bridge's reader blocked for good setting the result.

    Raises:
        TimeoutError: *deadline* passed before the future completed.
    """
    while True:
        try:
            return tool_interrupt.call_without_injection(
                fut.result, min(max(deadline - time.monotonic(), 0.0), ACQUIRE_SLICE_SECONDS),
            )
        except TimeoutError:
            if time.monotonic() >= deadline:
                raise


def _close_replaced(ws: ServerConnection) -> None:
    """Close the extension connection *ws* with code 4002, which keeps that profile down.

    The extension stays away on 4002 (it was replaced by another Chrome
    profile); any other close code makes it reconnect, and the two
    profiles would replace each other forever.  Its own handler thread is
    woken by the close and drops the connection as a disconnect.
    """
    try:
        ws.close(4002, "replaced by a newer connection")
    except Exception:  # noqa: BLE001 - already gone
        logger.debug("Exception caught", exc_info=True)


def _cut_socket(sock: socket.socket, cut: threading.Event, settled: threading.Lock) -> None:
    """Watchdog body of :meth:`ChromeBridge._write`: fail a write blocked on a full buffer.

    ``shutdown`` wakes the thread blocked in ``sendall`` with an error
    (and the connection's reader with end-of-file) without taking any
    of websockets' mutexes, which that thread holds.

    Args:
        sock: The connection's socket.
        cut: Set before the shutdown, so the sender can tell the deadline
            from any other write failure.
        settled: Held for the cut; kept by the write once it has
            returned, and nothing is cut then.
    """
    if not settled.acquire(blocking=False):
        return
    try:
        cut.set()
        _shutdown_socket(sock)
    finally:
        settled.release()


def _shutdown_socket(sock: socket.socket) -> None:
    """Shut *sock* down both ways: a blocked write fails and the peer gets end-of-file.

    Takes none of websockets' mutexes, so it works from any thread while
    a sender holds them; a socket the peer already closed is left alone.
    """
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:  # already closed by the peer
        logger.debug("Exception caught", exc_info=True)


def _proof(key: str, message: str) -> str:
    """The handshake proof: SHA-256 of "<key>:<message>".

    The extension proves the token with ``_proof(token, nonce)``; the
    server proves itself with ``_proof(nonce, token)`` — different inputs,
    so one side's proof can never be reflected back as the other's.
    """
    return hashlib.sha256(f"{key}:{message}".encode()).hexdigest()


def _config_lock(config: Path) -> AbstractContextManager[bool]:
    """The lock serialising the publication and the withdrawal of *config*."""
    lock = config.with_name(f".{config.name}.lock")
    return exclusive_file_lock(lock, timeout=_CONFIG_LOCK_TIMEOUT_SECS)


def _serve_until_closed(server: Server) -> None:
    """Run *server*'s serving loop until its listening socket is closed.

    :meth:`ChromeBridge.stop` ends the loop by closing the socket, and may
    do so while the loop is still starting.  websockets returns from the
    loop for a socket closed before the loop looks its descriptor up; one
    closed between that lookup and the selector's registration of it
    made the registration fail (``EBADF``), and the thread died of it
    with a traceback on stderr.  A loop that fails over a socket still
    open has failed for another reason, which stays as loud as it was.
    """
    try:
        server.serve_forever()
    except OSError:
        if server.socket.fileno() != -1:  # pragma: no cover - a loop that fails by itself
            raise
        logger.debug("Exception caught", exc_info=True)


def _release_server(server: Server, thread: threading.Thread | None) -> None:
    """Shut down *server*, whose listening socket is closed, and close what it leaves open.

    Called once per server (:meth:`ChromeBridge._close_listener`), holding
    no lock.  ``Server.shutdown()`` wakes the serving loop; from
    websockets 17 on it also waits for that loop and for every
    connection handler to end.  A handler takes the bridge's lock before
    it ends, and a loop that never started (the publication failed after
    the bind, or the thread could not start) would be waited for for
    good: such a server is not shut down, its closed socket serves
    nobody.

    What stays open is the loop's wake-up channel: a pipe that websockets
    15 never closes (two descriptors per server, and a start that fails
    after the bind makes one server per ``use_my_chrome`` call), a socket
    pair that websockets 17 closes in its shutdown and from its loop, so
    not for a server that had neither.  It is closed once *thread* has
    left its selector, which watches one end: closed under it, the thread
    would sleep for good; one still serving after
    :data:`_SERVER_EXIT_SECS` keeps it.
    """
    if thread is not None and thread.ident is not None:  # its loop started
        try:
            server.shutdown()
        except RuntimeError:
            # websockets 17 at interpreter exit: the thread pool it closes
            # other open connections on (a handshake in flight) is refused.
            # They end with the process.
            logger.debug("Exception caught", exc_info=True)
        thread.join(_SERVER_EXIT_SECS)
        if thread.is_alive():  # pragma: no cover - the closed socket ends its accept loop
            logger.warning("the chrome bridge server thread did not exit; its pipe stays open")
            return
    for name in ("shutdown_watcher", "shutdown_notifier"):  # absent on Windows
        end = getattr(server, name, None)
        if isinstance(end, int):
            os.close(end)
        elif end is not None:
            end.close()


def _remove_config_if_owned(config: Path, token: str) -> None:
    """Delete *config* only while it still names *token*, under the config lock.

    A successor bridge (normally a restarted daemon) may have published
    its own file already; deleting that would leave the extension unable
    to find it.  A failure is logged, never raised: this runs at exit.
    """
    try:
        with _config_lock(config):
            if _read_config(config).get("token") == token:
                config.unlink(missing_ok=True)
    except OSError:
        logger.warning("could not withdraw %s", config, exc_info=True)


def _read_config(config: Path) -> dict[str, Any]:
    """Return the parsed connection file, or ``{}`` when missing or unreadable."""
    try:
        data = json.loads(config.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _live_bridge_port(config: Path) -> int | None:
    """Return the port *config* names when a bridge still answers there.

    A bridge is recognised by the ``challenge`` frame it sends on connect,
    so a stale file whose port was reused by an unrelated service does not
    count.  The probe connection is dropped unauthenticated; the server
    side treats it as a peer that never said hello.
    """
    port = _read_config(config).get("port")
    if not isinstance(port, int):
        return None
    try:
        with connect(f"ws://127.0.0.1:{port}", open_timeout=_PROBE_TIMEOUT_SECS) as ws:
            first = json.loads(ws.recv(timeout=_PROBE_TIMEOUT_SECS))
    except Exception:  # noqa: BLE001 - nothing (or not a bridge) listens there
        return None
    return port if isinstance(first, dict) and first.get("type") == "challenge" else None
