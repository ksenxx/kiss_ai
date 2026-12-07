# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""What code that runs for a guest may start and touch: the way into the sandbox.

A guest of a machine works under the owner's OS account, so nothing but
this module stands between a guest's task and the owner's files.  Code
that runs for a guest runs in a guest context
(:mod:`kiss.core.user_context`); every place that starts a program or
opens a file for whoever is current asks here.  For the owner (no guest
context) every function is a no-op, so a caller needs no ``if``::

    argv, env = guest.command(["git", "status"], work_dir)
    subprocess.Popen(argv, env=env, cwd=work_dir)        # owner: (argv, None)

    refusal = guest.readable(path, work_dir)             # owner: ''
    if refusal:
        return f"Error: {refusal}"

**Programs.**  :func:`command` turns a command into one that runs inside
the guest's :class:`kiss.core.sandbox.Policy` (:func:`policy`): the
guest's home, the work folder and the scratch folder are writable, the
installed programs readable, nothing else of the machine; the
environment is built from nothing, plus the guest's own API keys and the
caller's variables; the network is the guard proxy
(:mod:`kiss.core.guard_proxy`) and the TCP ports of the owner setting
``guest_tcp_ports``.  The environment :func:`command` returns is the one
to start the launcher with, and it is empty: the launcher gives the
program the policy's environment itself, and a variable a guest chose
(``LD_PRELOAD``) must not reach the launcher, which is not confined
until it has set the sandbox up.

**Folders.**  A work folder and a scratch folder are named by their real
paths; :func:`policy` refuses any other spelling, because a guest's
program could turn a folder of its own into a symbolic link to a folder
of the owner between two commands.  :func:`work_dir` says which folder a
guest may work in and returns its real path: ``work`` of the guest's own
home, a folder of the owner setting ``guest_dirs``, or one shared with
the guest in full mode.  The last two are grants, and a grant is the
folder its name was the real path of when the daemon first used it,
held open for as long as the grant lives: a name that leads elsewhere
later grants nothing (:func:`_granted`), and the grant ends when the
setting or the share that made it does (:func:`_may_work_in`).
:func:`policy` and :func:`command` refuse a work folder that is neither
one of these nor in the guest's home, whoever names it, so a caller that
passes on a folder a guest asked for gets a refusal, not a sandbox
around a folder of the owner.  The scratch folder lies in the guest's
home.

**Files.**  :func:`readable` and :func:`writable` decide on the real
path, for a file tool that runs inside the daemon.  The answer is about
the path at the time of the call, and a guest's program can put a
symbolic link in the path right after it.  :func:`open_file` and
:func:`make_dirs` are therefore how the daemon opens a file and makes
folders for a guest: the open does not follow a link in the last
component, and what was really opened is asked about once more
(:func:`readable_fd`, :func:`writable_fd`); a file to write is opened
from its folder, held open and checked first, so nothing is created or
emptied where the guest may not write.  That holds for the daemon's own
files in a guest's folders too (a job's log, a spilled output).

**Helpers.**  A program of the daemon itself that does a fixed job for
the calling code (``ps``, a connector's bridge program, the daemon's own
module run as a process) is started inside ``with helper():`` with
:func:`helper_env`: unconfined, with ``KISS_HOME`` naming the store of
whoever is current and without the machine's API keys.  It is never a
program a guest chose or whose arguments a guest wrote.

**Backstops.**  :func:`install`, called once where the daemon starts,
makes threads inherit the guest context
(:func:`kiss.core.user_context.inherit_in_threads`) and installs the
spawn guard: an audit hook that refuses every process start made in a
guest context unless the command is one :func:`command` made for that
guest (:func:`sandboxed`) or the start is inside :func:`helper`.  A
place nobody thought of therefore fails with :class:`SpawnRefused`; it
does not run as the owner.

Owner settings, read from the machine's ``config.json`` at every call
(never from a guest's store): ``guest_tcp_ports``, a list of TCP ports a
guest's programs may connect to directly (such a port is then open on
every address, the loopback ones included); ``guest_dirs``, a list of
folders guests may work in besides their own.
"""

from __future__ import annotations

import errno
import logging
import os
import secrets
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import NamedTuple

from kiss.core import sandbox, user_context
from kiss.core.config import kiss_home
from kiss.core.user_config import API_KEY_ENV_VARS, load_config, stored_api_keys

logger = logging.getLogger(__name__)


class Refused(RuntimeError):  # noqa: N818 - the name the design gives it
    """A guest of this machine may not do what was asked; ``str()`` is the text to show them."""


class SpawnRefused(Refused, PermissionError):  # noqa: N818 - a kind of Refused
    """A process start made for a guest was refused.

    By the spawn guard, for a start outside the sandbox, or by the
    wrappers of :mod:`kiss.core.processes`, for a command that cannot be
    put in the sandbox.  It is a :class:`PermissionError` too: to code
    that goes on without a program that cannot be started (``platform``
    and ``ctypes.util`` probing the machine, a caller of the wrappers
    that reports the ``OSError``), it is one more program that cannot be
    started.
    """


_helping: ContextVar[bool] = ContextVar("kiss_guest_helper", default=False)
"""Whether the calling code is inside :func:`helper`."""

_blocked_ports: frozenset[int] = frozenset()
"""The ports the daemon listens on (:func:`set_blocked_ports`)."""

_shared_folders: Callable[[str], Iterable[str]] | None = None
"""Returns the work folders shared in full mode with a user (:func:`install`)."""

_install_lock = threading.Lock()
_installed = False

_PYTHON = os.path.realpath(sys.executable)
"""The interpreter :func:`kiss.core.sandbox.wrap` runs the launcher on."""

_SECRET = secrets.token_bytes(32)
"""Known to this process alone: what the seal of a launcher command is made with."""

_SEAL = "kiss-guest-seal="
"""How the interpreter option (``-X``) that carries a launcher command's seal begins."""


class _Grant(NamedTuple):
    """A grant in use: the folder it is bound to (:func:`_granted`)."""

    fd: int  # a descriptor of the folder, held open while the grant lives; -1 once it is void
    folder: tuple[int, int]  # the folder's device and inode: no other folder's while it is held
    used: int  # ``time.monotonic_ns()`` of the last look at the grant


_grants: dict[tuple[str | None, str], _Grant] = {}
"""Who holds a grant (a guest; ``None``: every guest) and its name -> the grant in use."""

_grants_lock = threading.Lock()
"""Held to read and change :data:`_grants`; never while a folder is opened or anybody is asked."""

_VOID = _Grant(-1, (-1, -1), 0)
"""A grant whose name was found to lead elsewhere: it gives nothing until it ends."""

_ITSELF = (
    os.O_RDONLY
    | getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_PATH", 0)
)
"""The ``os.open`` flags of :func:`_open_itself`: a folder, no link, readable or not."""

_POLICY_NAMES = ("KISS_WORKDIR", "TMPDIR", "TMP", "TEMP")
"""Variables that name the folders of a policy: a caller's value never replaces them."""

_ARGV_STARTS = frozenset(
    {"subprocess.Popen", "_posixsubprocess.fork_exec", "os.posix_spawn", "os.exec"}
)
"""Audit events of a process start whose arguments are (program, argv, ...)."""

_OTHER_STARTS = frozenset(
    {"os.system", "os.fork", "os.forkpty", "os.spawn", "os.startfile", "os.startfile/2",
     "pty.spawn"}
)
"""Audit events of a process start that names no argument vector the guard can judge."""


def active() -> bool:
    """Whether the calling code runs for a guest."""
    return user_context.current() is not None


def confined() -> bool:
    """Whether a program the calling code starts must run in the sandbox.

    True in a guest context, except inside :func:`helper`.
    """
    return user_context.current() is not None and not _helping.get()


def set_blocked_ports(ports: Iterable[int]) -> None:
    """Name the TCP ports no guest's program may connect to: those the daemon listens on.

    Called where the daemon starts, and again when it opens another port.
    The guard proxy's port is never blocked.

    Args:
        ports: Every port the daemon listens on.
    """
    global _blocked_ports
    _blocked_ports = frozenset(ports)


def _owner_list(name: str) -> list[object]:
    """Return the owner setting *name* of the machine's ``config.json``, a list (else empty)."""
    value = load_config().get(name)
    return value if isinstance(value, list) else []


def _tcp_ports() -> list[int]:
    """Return the TCP ports of the owner setting ``guest_tcp_ports``."""
    return [
        port for port in _owner_list("guest_tcp_ports")
        if isinstance(port, int) and not isinstance(port, bool) and 0 < port < 65536
    ]


def _guest_dirs() -> list[str]:
    """Return the folders of the owner setting ``guest_dirs``: absolute paths only."""
    return [
        folder for folder in _owner_list("guest_dirs")
        if isinstance(folder, str) and os.path.isabs(folder)
    ]


def _within(path: str, tree: str) -> bool:
    """Whether *path* is *tree* or lies inside it (both real paths)."""
    return path == tree or path.startswith(tree.rstrip(os.sep) + os.sep)


def _shared_with(user: str) -> Iterator[str]:
    """Yield the work folders the daemon says are shared with *user* in full mode."""
    if _shared_folders is not None:
        with user_context.use(None):  # the daemon's records are the machine's
            folders = list(_shared_folders(user))
        yield from folders


def _open_itself(name: str) -> int:
    """Open the folder *name* is the real path of; the caller closes the descriptor.

    Every folder from ``/`` down is opened in the one before it and
    refused if it is a link, so what is returned is the folder itself,
    reached through no link anywhere in *name*.

    Raises:
        OSError: ``ENOTDIR`` (``ELOOP`` on some systems) for a link in
            *name*, for something there that is no folder and for a name
            that is no absolute path; as ``os.open`` otherwise
            (``FileNotFoundError`` for nothing under the name).
    """
    if not name.startswith(os.sep) or name.startswith(os.sep * 2):
        raise NotADirectoryError(errno.ENOTDIR, "Not the absolute path of a folder", name)
    fd = os.open(os.sep, _ITSELF)
    try:
        for part in name.split(os.sep):
            if part:
                below = os.open(part, _ITSELF, dir_fd=fd)
                os.close(fd)
                fd = below
    except BaseException:
        os.close(fd)
        raise
    return fd


def _granted(holder: str | None, name: str) -> bool:
    """Whether the grant *name* of *holder* (``None``: every guest) gives its folder now.

    A grant is a folder, not a name: a guest's program that can write
    where the name lies could put a symbolic link to a folder of the
    owner, or another folder, in its place.  So the first look that
    finds a folder under *name*, by its real path (:func:`_open_itself`),
    binds the grant to that folder, and the folder stays open for as
    long as the grant lives: a folder that is held keeps its device and
    inode, so none made later can pass for it, not even after it was
    removed.  A later look grants while *name* still is the real path
    of that folder.  A look that finds a link in *name*, something that
    is no folder or another folder makes the grant void: it gives
    nothing from then on, the first folder back under the name
    included, until it ends (:func:`_may_work_in`) or the daemon starts
    again (logged once).  A folder that is not there, or cannot be
    looked at, grants nothing yet and changes nothing.
    """
    try:
        fd = _open_itself(name)
    except OSError as e:
        if e.errno not in (errno.ENOTDIR, errno.ELOOP):
            return False
        found = _VOID
    else:
        status = os.fstat(fd)
        found = _Grant(fd, (status.st_dev, status.st_ino), 0)
    with _grants_lock:
        was = _grants.get((holder, name))
        grant = was or found  # the first look binds the grant to what it found
        if grant.fd != -1 and grant.folder != found.folder:
            os.close(grant.fd)
            grant = _VOID
        _grants[holder, name] = grant._replace(used=time.monotonic_ns())
    if found.fd not in (-1, grant.fd):
        os.close(found.fd)
    if grant.fd == -1 and (was is None or was.fd != -1):
        logger.warning(
            "%s may not work in %s until the grant ends and is made again, or the daemon "
            "starts again: the name is not the real path of the folder it first named (it "
            "leads to %s now, through a symbolic link or to another folder)",
            holder or "Guests", name, os.path.realpath(name),
        )
    return grant.fd != -1


def _may_work_in(
    ctx: user_context.UserContext, real: str, shared: Iterable[str] | None = ()
) -> bool:
    """Whether the guest of *ctx* may work in the folder whose real path is *real*.

    In ``work`` of the guest's home, in a folder granted to every guest
    (the owner setting ``guest_dirs``) or to this one (*shared*, and
    what the daemon says is shared with the guest in full mode:
    :func:`install`), and in the folders inside those.  Every grant is
    looked at, none skipped once one fits: each is bound to its folder
    as early as can be (:func:`_granted`).  *shared* ``None`` asks for
    the guest with nothing shared with them (:func:`own_folder`): no
    share counts, the daemon is not asked, no grant of the guest's ends.

    A grant lives for as long as its source names it, and here it ends:
    a grant in use that the setting no longer lists, or the shares of
    this guest no longer name, is forgotten and its folder let go, so
    the same name given again is a new grant.  Only a call that asked
    the source ends one (given no share, where no daemon keeps records,
    it knows of none that ended), and only if nobody looked at the
    grant since this call began to ask: what an earlier answer does not
    name may have been granted, and bound, meanwhile.
    """
    if _within(real, os.path.join(os.path.realpath(ctx.home), "work")):
        return True
    began = time.monotonic_ns()
    shares = [] if shared is None else [*shared, *_shared_with(ctx.user)]
    grants: list[tuple[str | None, str]] = [(None, name) for name in _guest_dirs()]
    grants += [(ctx.user, name) for name in shares if name]
    grants = [(holder, os.path.normpath(name)) for holder, name in grants]
    records = shared is not None and _shared_folders is not None
    asked = {None, ctx.user} if shares or records else {None}
    with _grants_lock:
        for key, grant in list(_grants.items()):
            if key[0] in asked and key not in grants and grant.used < began:
                del _grants[key]
                if grant.fd != -1:
                    os.close(grant.fd)
    folders = [name for holder, name in grants if _granted(holder, name)]
    return any(_within(real, folder) for folder in folders)


def _real_folder(folder: str, role: str) -> str:
    """Return *folder* normalised; refuse one that is not the real path of itself."""
    if not folder:
        return ""
    normal = os.path.normpath(folder)
    if os.path.realpath(folder) != normal:
        raise Refused(
            f"{folder} cannot be the {role} of a guest's program: "
            "it is not the real path of a folder (a symbolic link, or a relative path)"
        )
    return normal


def policy(
    work_dir: str, scratch_dir: str = "", extra_env: Mapping[str, str] | None = None
) -> sandbox.Policy | None:
    """Return the sandbox policy of the current guest's programs; ``None`` for the owner.

    The policy is :func:`kiss.core.sandbox.policy_for` with the guest's
    private home, the guest's own API keys (``api_keys.env`` of their
    store), the guard proxy as the only network besides the owner
    setting ``guest_tcp_ports``, and no port the daemon listens on.

    Args:
        work_dir: The work folder, by its real path: writable.  ``''``
            for none.  It is one the guest may work in (:func:`work_dir`)
            or a folder of the guest's home, which every policy of the
            guest lets them write anyway (a program started in a
            scratch folder).
        scratch_dir: The scratch folder of the task, by its real path,
            in the guest's home: writable, the programs' ``TMPDIR``.
            ``''`` uses ``tmp`` of the guest's home.
        extra_env: The caller's variables.  They win over the guest's
            API keys; the proxy variables and the variables that name
            the policy's folders win over them.

    Returns:
        The policy, or ``None`` outside a guest context.

    Raises:
        Refused: This machine cannot sandbox (the text is
            :func:`kiss.core.sandbox.available`'s), a folder is not
            named by its real path, the work folder is not one the guest
            may work in, the scratch folder is outside the guest's home,
            or a folder would expose the machine home, a credential
            folder of the owner or the daemon's code.
    """
    ctx = user_context.current()
    if ctx is None:
        return None
    reason = sandbox.available()
    if reason:
        raise Refused(reason)
    work = _real_folder(work_dir, "work folder")
    scratch = _real_folder(scratch_dir, "scratch folder")
    home = os.path.realpath(ctx.home)
    if work and not _within(work, home) and not _may_work_in(ctx, work):
        raise Refused(f"{work} is not a folder a guest of this machine may work in")
    if scratch and not _within(scratch, home):
        raise Refused(f"{scratch} is not a scratch folder in the guest's home")
    from kiss.core import guard_proxy

    # The proxy is the machine's and serves every guest: it starts for nobody.
    with user_context.use(None):
        port = guard_proxy.start()
    env = {**stored_api_keys(), **(extra_env or {}), **guard_proxy.proxy_env(port)}
    for name in _POLICY_NAMES:
        env.pop(name, None)
    try:
        built = sandbox.policy_for(
            ctx.user,
            ctx.home,
            work,
            scratch,
            extra_env=env,
            extra_ports=(port, *_tcp_ports()),
            blocked_ports=_blocked_ports - {port},
        )
    except (ValueError, OSError) as e:
        raise Refused(str(e)) from e
    # The sandbox resolved the folders once more.  A guest's program that
    # turned one into a symbolic link since the check above gets nothing.
    if (work and built.env.get("KISS_WORKDIR") != work) or (
        scratch and built.env.get("TMPDIR") != scratch
    ):
        raise Refused(f"{work_dir or scratch_dir} changed while the sandbox was set up")
    return built


def command(
    argv: list[str],
    work_dir: str,
    scratch_dir: str = "",
    extra_env: Mapping[str, str] | None = None,
) -> tuple[list[str], dict[str, str] | None]:
    """Return *argv* and the environment to start it with for whoever is current.

    For the owner it is ``(argv, None)``: the caller keeps the
    environment it builds today.  For a guest it is the command of the
    sandbox launcher that runs *argv* inside :func:`policy`, good for one
    start, and the environment to start the launcher with, which the
    caller passes as it is.  That environment is empty: the program gets
    the policy's environment from the launcher (module docstring).  The
    command carries a seal (an option the interpreter ignores) by which
    :func:`sandboxed` knows it again, so it is started word for word.

    Args:
        argv: The program and its arguments; the program is looked up in
            the ``PATH`` of the policy.
        work_dir: As for :func:`policy`.
        scratch_dir: As for :func:`policy`.
        extra_env: As for :func:`policy`.

    Returns:
        ``(argv, None)`` for the owner, ``(launcher command, {})`` for a
        guest.

    Raises:
        Refused: As :func:`policy`, or the launcher's command could not
            be made (no program, the policy file could not be written).
    """
    ctx = user_context.current()
    built = policy(work_dir, scratch_dir, extra_env)
    if ctx is None or built is None:
        return argv, None
    try:
        wrapped = sandbox.wrap(argv, built)
    except (RuntimeError, ValueError, OSError) as e:
        raise Refused(str(e)) from e
    at = wrapped.index(_PYTHON) + 1
    return [*wrapped[:at], "-X", _seal(ctx.user, wrapped), *wrapped[at:]], {}


def _seal(user: str, words: list[str]) -> str:
    """Return the seal of the launcher command *words* made for the guest *user*.

    Only this process can make it (:data:`_SECRET`), and it fits no
    other guest and no other word of a command.
    """
    from kiss.core import pqc

    sealed = "\0".join([user, *words]).encode("utf-8", "surrogatepass")
    return _SEAL + pqc.derive_key(_SECRET, sealed).hex()


def sandboxed(argv: object) -> bool:
    """Whether *argv* is a command :func:`command` made for the current guest.

    How a command looks says nothing: anybody can write down the
    launcher's command with a policy of their own (the policy file lies
    where a guest's programs write).  A command of :func:`command`
    carries, right after the interpreter, a seal that only this process
    can make and that fits the guest and every other word of it.

    Args:
        argv: An argument vector (strings or bytes); anything else is not.

    Returns:
        True for such a command, word for word; False for anything else
        and outside a guest context.
    """
    ctx = user_context.current()
    if ctx is None or not isinstance(argv, (list, tuple)):
        return False
    if not all(isinstance(word, (str, bytes)) for word in argv):
        return False
    words = [os.fsdecode(word) for word in argv]
    if _PYTHON not in words:
        return False
    from kiss.core import pqc

    at = words.index(_PYTHON) + 1
    seal = _seal(ctx.user, words[:at] + words[at + 2 :])
    return words[at : at + 1] == ["-X"] and pqc.tokens_equal("".join(words[at + 1 : at + 2]), seal)


def _refusal(
    path: str, work_dir: str, may: Callable[[sandbox.Policy, str], bool], where: str
) -> str:
    """Return ``''`` when *may* allows *path* in the current guest's policy, else why not."""
    try:
        built = policy(work_dir)
    except Refused as e:
        return str(e)
    if built is None or may(built, path):
        return ""
    return f"{path} is outside the folders a guest of this machine may {where}"


def readable(path: str, work_dir: str) -> str:
    """Return ``''`` when a file tool of the daemon may read *path* for whoever is current.

    Args:
        path: An absolute path; its real path decides.
        work_dir: The work folder of the run, as for :func:`policy`.

    Returns:
        ``''`` (always, for the owner) or the refusal, a sentence
        without a full stop.
    """
    return _refusal(
        path, work_dir, sandbox.may_read,
        "read (the work folder, the guest's own home folder and the installed programs)",
    )


def writable(path: str, work_dir: str) -> str:
    """Return ``''`` when a file tool of the daemon may write *path* for whoever is current.

    Args:
        path: An absolute path (the file need not exist); its real path decides.
        work_dir: The work folder of the run, as for :func:`policy`.

    Returns:
        ``''`` (always, for the owner) or the refusal, a sentence
        without a full stop.
    """
    return _refusal(
        path, work_dir, sandbox.may_write,
        "write (the work folder and the guest's own home folder)",
    )


def _descriptor_path(fd: int) -> str:
    """Return the path of the file open on *fd* as the kernel knows it now."""
    if sys.platform == "darwin":  # pragma: no cover - macOS only
        import fcntl

        return os.fsdecode(fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024)).split(b"\0", 1)[0])
    return os.readlink(f"/proc/self/fd/{fd}")


def readable_fd(fd: int, work_dir: str) -> str:
    """Return ``''`` when the file open on *fd* is one the current guest may read.

    The second half of a guest's read: :func:`readable` judged the path,
    this judges what the open really reached, so a symbolic link a
    guest's program put in the path in between gains nothing.

    Args:
        fd: A descriptor the caller opened.
        work_dir: The work folder of the run, as for :func:`policy`.

    Returns:
        ``''`` (always, for the owner) or the refusal.
    """
    return "" if user_context.current() is None else readable(_descriptor_path(fd), work_dir)


def writable_fd(fd: int, work_dir: str) -> str:
    """Return ``''`` when the file or folder open on *fd* is one the current guest may write.

    Args:
        fd: A descriptor the caller opened (a folder's, to make a file in it).
        work_dir: The work folder of the run, as for :func:`policy`.

    Returns:
        ``''`` (always, for the owner) or the refusal.
    """
    return "" if user_context.current() is None else writable(_descriptor_path(fd), work_dir)


_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
"""The ``os.open`` flags of an open that writes, creates or empties."""

_FOLDER_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
"""The ``os.open`` flags that open a folder itself, never what a link there points to."""


def _held_folder(path: str, work_dir: str) -> int:
    """Open the folder *path* and return its descriptor once the guest may write in it.

    Raises:
        Refused: The folder that was really opened is not one the guest may write.
        OSError: The folder cannot be opened.
    """
    fd = os.open(path, _FOLDER_FLAGS)
    refusal = writable_fd(fd, work_dir)
    if refusal:
        os.close(fd)
        raise Refused(refusal)
    return fd


def open_file(path: str | os.PathLike[str], flags: int, work_dir: str, mode: int = 0o666) -> int:
    """``os.open(path, flags, mode)`` for whoever is current.

    For the owner it is ``os.open``.  For a guest the file is one
    :func:`readable` allows, or :func:`writable` when *flags* write,
    create or empty, and a symbolic link put into the path after that
    check gains nothing: the last component is never followed, a file
    to read is asked about again once it is open, and a file to write is
    opened from its folder, which is opened and asked about first.  Nor
    does the open wait: it is non-blocking, so a FIFO a guest's program
    put in the file's place opens at once or not at all (``ENXIO``, to
    write with nobody reading), and the daemon's thread is not held.  A
    caller that needs a regular file asks ``os.fstat``.

    Args:
        path: The file (a folder, with ``os.O_DIRECTORY``).
        flags: As for ``os.open``.
        work_dir: The work folder of the run, as for :func:`policy`;
            ``''`` is enough for a file of the guest's own home.
        mode: As for ``os.open``.

    Returns:
        The descriptor; the caller closes it.

    Raises:
        Refused: The guest may not open the file that way.
        OSError: As ``os.open`` (``ELOOP`` for a link in the last component).
    """
    if user_context.current() is None:
        return os.open(path, flags, mode)
    flags |= getattr(os, "O_NONBLOCK", 0)
    write = bool(flags & _WRITE_FLAGS)
    refusal = (writable if write else readable)(os.fspath(path), work_dir)
    if refusal:
        raise Refused(refusal)
    real = os.path.realpath(path)
    if write:
        folder = _held_folder(os.path.dirname(real), work_dir)
        try:
            return os.open(os.path.basename(real), flags | os.O_NOFOLLOW, mode, dir_fd=folder)
        finally:
            os.close(folder)
    fd = os.open(real, flags | os.O_NOFOLLOW, mode)
    refusal = readable_fd(fd, work_dir)
    if refusal:
        os.close(fd)
        raise Refused(refusal)
    return fd


def make_dirs(path: str | os.PathLike[str], work_dir: str, mode: int = 0o777) -> None:
    """``os.makedirs(path, mode, exist_ok=True)`` for whoever is current.

    For the owner it is ``os.makedirs``.  For a guest every folder is
    made inside one that is held open and that the guest may write
    (:func:`open_file`), one level at a time, never through a symbolic
    link.

    Args:
        path: The folder to make, with its missing parents.
        work_dir: The work folder of the run, as for :func:`policy`.
        mode: As for ``os.makedirs``.

    Raises:
        Refused: The guest may not write there.
        OSError: As ``os.makedirs``.
    """
    if user_context.current() is None:
        os.makedirs(path, mode, exist_ok=True)
        return
    refusal = writable(os.fspath(path), work_dir)
    if refusal:
        raise Refused(refusal)
    existing = os.path.realpath(path)
    missing: list[str] = []
    while not os.path.isdir(existing):
        existing, name = os.path.split(existing)
        missing.append(name)
    folder = _held_folder(existing, work_dir)
    try:
        for name in reversed(missing):
            try:
                os.mkdir(name, mode, dir_fd=folder)
            except FileExistsError:
                pass  # made meanwhile; the open below takes a folder only
            inner = os.open(name, _FOLDER_FLAGS, dir_fd=folder)
            os.close(folder)
            folder = inner
    finally:
        os.close(folder)


def work_dir(requested: str, shared: Iterable[str] = ()) -> str:
    """Return the folder whoever is current works in when they ask for *requested*.

    For the owner it is *requested*, unchanged.  A guest works in
    ``work`` of their home, in a folder of the owner setting
    ``guest_dirs``, in one of *shared* or in one the daemon says is
    shared with them in full mode (:func:`install`), and in the folders
    inside those: a *requested* that is one of them comes back as its
    real path, anything else (another folder of the guest's home too)
    is replaced by ``work`` of the guest's home, which is made when
    missing (never through a symbolic link a program of the guest put
    in its place: :func:`policy` then refuses the folder).

    Args:
        requested: The folder asked for; may be empty.
        shared: The work folders of the chats and projects shared with
            the guest in full mode, each by its real path (a name with
            a symbolic link in it grants nothing: :func:`_granted`).

    Returns:
        The folder to work in; for a guest a real path.
    """
    ctx = user_context.current()
    if ctx is None:
        return requested
    if os.path.isabs(requested):
        real = os.path.realpath(requested)
        if _may_work_in(ctx, real, shared):
            return real
    default = os.path.join(os.path.realpath(ctx.home), "work")
    try:
        make_dirs(default, "", 0o700)
    except (Refused, OSError) as e:
        logger.warning("The work folder %s of a guest could not be made: %s", default, e)
    return default


def own_folder(ctx: user_context.UserContext, folder: str) -> str:
    """Return where *folder* leads if the guest of *ctx* may work there with nothing shared.

    The rule of :func:`work_dir` with the shares left out: in ``work``
    of the guest's home, in a folder of the owner setting
    ``guest_dirs``, and in the folders inside those.  It is what a share
    of that guest's may hand on (``kiss.server.access.shared_folders``),
    decided by the function that decides where the guest works, so the
    two cannot differ.  A grant of ``guest_dirs`` that is looked at is
    bound as by any other look (:func:`_granted`).

    Args:
        ctx: The guest; the calling code need not run for them.
        folder: The folder as a project or a task names it.  One that
            is no absolute path is nobody's.

    Returns:
        The real path of *folder*, the very one the rule was asked
        about, so that whoever hands the folder on hands on what was
        judged; ``""`` when the guest may not work there.
    """
    real = os.path.realpath(folder)
    return real if os.path.isabs(folder) and _may_work_in(ctx, real, None) else ""


@contextmanager
def helper() -> Iterator[None]:
    """Let the block start a trusted helper program of the daemon outside the sandbox.

    For the few programs the daemon itself runs to do a fixed job on
    behalf of the calling code: the process table (``ps``), a
    connector's bridge program, the daemon's own module as a process.
    The program and its arguments are the daemon's choice, never a
    guest's, and it is started with :func:`helper_env`.  Inside the
    block the spawn guard lets a process start pass and the wrappers of
    :mod:`kiss.core.processes` do not sandbox.  Outside a guest context
    the block changes nothing.
    """
    token = _helping.set(True)
    try:
        yield
    finally:
        _helping.reset(token)


def helper_env() -> dict[str, str]:
    """Return the environment of a helper program started inside :func:`helper`.

    For the owner it is a copy of the daemon's environment.  For a guest
    it is that copy without the machine's API keys (every variable the
    machine's ``api_keys.env`` assigns, and every API key variable KISS
    knows), with ``KISS_HOME`` naming the guest's store: a helper that is
    a KISS module then works on the guest's files and keys, not the
    owner's.  ``KISS_MUSE_AUTH`` is ``0``: such a helper has no guest
    context of its own and would otherwise start a credential daemon
    on the guest's store.

    Returns:
        A new dict the caller may add to.
    """
    env = dict(os.environ)
    if user_context.current() is None:
        return env
    with user_context.use(None):
        secrets = {*API_KEY_ENV_VARS, *stored_api_keys()}
    for name in secrets:
        env.pop(name, None)
    env["KISS_HOME"] = str(kiss_home())
    env["KISS_MUSE_AUTH"] = "0"
    return env


def _launcher_start(program: object, argv: object) -> bool:
    """Whether a process start of *program* with *argv* is one of the sandbox launcher."""
    if not sandboxed(argv):
        return False
    assert isinstance(argv, (list, tuple))
    first = os.fsdecode(argv[0])
    # ``subprocess`` names every candidate path of the program in a tuple.
    names = program if isinstance(program, (list, tuple)) else [program]
    return all(isinstance(name, (str, bytes)) and os.fsdecode(name) == first for name in names)


def _started(event: str, args: tuple[object, ...]) -> str:
    """Name what the process start of audit *event* with *args* would have run."""
    if event in _ARGV_STARTS and isinstance(args[1], (list, tuple)) and args[1]:
        return os.path.basename(os.fsdecode(args[1][0]))
    if event == "os.system" and isinstance(args[0], (str, bytes)):
        return os.fsdecode(args[0]).split(None, 1)[0] if args[0].strip() else "a shell"
    return f"a process ({event})"


def _spawn_guard(event: str, args: tuple[object, ...]) -> None:
    """The audit hook: refuse a process start made for a guest outside the sandbox."""
    if event not in _ARGV_STARTS and event not in _OTHER_STARTS:
        return
    if not confined():
        return
    if event in _ARGV_STARTS and _launcher_start(args[0], args[1]):
        return
    name = _started(event, args)
    logger.warning("Refused to start %s for a guest outside the sandbox (%s)", name, event)
    raise SpawnRefused(
        f"{name} was not started: a guest of this machine runs programs in the sandbox only"
    )


def install(shared_folders: Callable[[str], Iterable[str]] | None = None) -> None:
    """Install the backstops of a daemon that serves guests; call once where the daemon starts.

    From then on a thread started, and an executor job submitted, by
    code in a guest context runs in that context
    (:func:`kiss.core.user_context.inherit_in_threads`), and a process
    start made in a guest context is refused with :class:`SpawnRefused`
    unless its command is one :func:`command` made for that guest
    (:func:`sandboxed`) or it is made inside :func:`helper`.  Code that
    never enters a guest context is not affected.  What the sandbox of
    this machine cannot promise (:func:`kiss.core.sandbox.limits`) is
    logged once.  A second call installs nothing again.

    Args:
        shared_folders: Given a user's e-mail address, returns the work
            folders of the chats and projects shared with that user in
            full mode: where, besides their own folders, a guest's
            programs may work (:func:`policy`).  Without it no shared
            folder is a work folder.  A later call replaces it.
    """
    global _installed, _shared_folders
    with _install_lock:
        if shared_folders is not None:
            _shared_folders = shared_folders
        if _installed:
            return
        _installed = True
        user_context.inherit_in_threads()
        sys.addaudithook(_spawn_guard)
    for limit in sandbox.limits():
        logger.info("Sandbox of a guest's programs: %s", limit)
