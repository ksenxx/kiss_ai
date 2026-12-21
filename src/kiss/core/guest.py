# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""What code that runs for a guest may start and touch, as the released code names it.

Where several users work on one machine, the people the owner lets sign
in are guests.  A guest's programs run in a kernel sandbox, and the file
tools of the daemon open for a guest only what that sandbox lets the
guest's programs open.  All of it is the private module
``multiuser.guest`` (:mod:`kiss.core.singularity`): where it is
installed it answers the calls of the functions below.  An installation
without it has one user, the owner, and never a guest: here each
function does what it does for the owner.  Nobody is confined, a command
is started as it is, a file is opened with ``os.open``.  The two that
make a daemon ready for guests (:func:`install`,
:func:`set_blocked_ports`) have nobody to make it ready for: here they
install and keep nothing.  None of these bodies answers a guest: called
in a guest context where the private module is missing, every function
raises :class:`Refused` (:func:`kiss.core.singularity.takes_over`).

The two exceptions are defined here, once: the private module raises
them and the released code catches them.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

from kiss.core import singularity
from kiss.core.processes import child_environ
from kiss.core.sandbox import Policy
from kiss.core.utils import atomic_write_bytes, atomic_write_text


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


@singularity.takes_over("multiuser.guest")
def active() -> bool:
    """Whether the calling code runs for a guest; never, in an installation with one user."""
    return False


@singularity.takes_over("multiuser.guest")
def confined() -> bool:
    """Whether a program the calling code starts must run in the sandbox.

    True in a guest context, except inside :func:`helper`; never, in an
    installation with one user.
    """
    return False


@singularity.takes_over("multiuser.guest")
def set_blocked_ports(ports: Iterable[int]) -> None:
    """Name the TCP ports no guest's program may connect to: those the daemon listens on.

    Called where the daemon starts, and again when it opens another
    port.  An installation with one user has no guest's program to keep
    from them: here the ports are read, as where guests work, and none
    is kept.

    Args:
        ports: Every port the daemon listens on.
    """
    frozenset(ports)


@singularity.takes_over("multiuser.guest")
def policy(
    work_dir: str, scratch_dir: str = "", extra_env: Mapping[str, str] | None = None
) -> Policy | None:
    """Return the sandbox policy of the current guest's programs; ``None`` for the owner.

    Args:
        work_dir: The work folder, by its real path: writable.  ``''``
            for none.
        scratch_dir: The scratch folder of the task, by its real path,
            in the guest's home: writable, the programs' ``TMPDIR``.
            ``''`` uses ``tmp`` of the guest's home.
        extra_env: The caller's variables for the programs.

    Returns:
        The policy, or ``None`` outside a guest context: always, in an
        installation with one user.

    Raises:
        Refused: This machine cannot sandbox, or a folder is not one the
            guest's programs may be given.
    """
    return None


@singularity.takes_over("multiuser.guest")
def command(
    argv: list[str],
    work_dir: str,
    scratch_dir: str = "",
    extra_env: Mapping[str, str] | None = None,
) -> tuple[list[str], dict[str, str] | None]:
    """Return *argv* and the environment to start it with for whoever is current.

    For the owner it is ``(argv, None)``: the caller keeps the
    environment it builds.  For a guest it is the command of the sandbox
    launcher that runs *argv* inside :func:`policy`, good for one start,
    and the environment to start the launcher with, which the caller
    passes as it is.

    Args:
        argv: The program and its arguments.
        work_dir: As for :func:`policy`.
        scratch_dir: As for :func:`policy`.
        extra_env: As for :func:`policy`.

    Returns:
        ``(argv, None)`` for the owner (always, in an installation with
        one user), ``(launcher command, {})`` for a guest.

    Raises:
        Refused: As :func:`policy`, or the launcher's command could not
            be made.
    """
    return argv, None


@singularity.takes_over("multiuser.guest")
def sandboxed(argv: object) -> bool:
    """Whether *argv* is a command :func:`command` made for the current guest.

    Args:
        argv: An argument vector (strings or bytes); anything else is not.

    Returns:
        True for such a command, word for word; False for anything else
        and outside a guest context: always, in an installation with one
        user.
    """
    return False


@singularity.takes_over("multiuser.guest")
def readable(path: str, work_dir: str) -> str:
    """Return ``''`` when a file tool of the daemon may read *path* for whoever is current.

    Args:
        path: An absolute path; its real path decides.
        work_dir: The work folder of the run, as for :func:`policy`.

    Returns:
        ``''`` (always, for the owner) or the refusal, a sentence
        without a full stop.
    """
    return ""


@singularity.takes_over("multiuser.guest")
def writable(path: str, work_dir: str) -> str:
    """Return ``''`` when a file tool of the daemon may write *path* for whoever is current.

    Args:
        path: An absolute path (the file need not exist); its real path decides.
        work_dir: The work folder of the run, as for :func:`policy`.

    Returns:
        ``''`` (always, for the owner) or the refusal, a sentence
        without a full stop.
    """
    return ""


@singularity.takes_over("multiuser.guest")
def browsable(path: str, work_dir: str = "") -> bool:
    """Whether a door that shows files to a person may show or open *path* for whoever is current.

    The doors are the Explorer, an opened or downloaded file, the file
    picker and the list it keeps of a folder.  Where several users work
    on one machine, each is shown their own folders and what was shared
    with them: a guest nothing else (:func:`readable` is the wider rule
    of what a guest's programs may read), the owner no folder of
    another user.  An installation with one user has no other user's
    folder to keep shut: here every path may be shown.

    Args:
        path: A file or a folder, which need not be there; its real
            path decides.
        work_dir: The folder a relative *path* is read in.

    Returns:
        Whether *path* may be shown or opened: always, in an
        installation with one user.
    """
    return True


@singularity.takes_over("multiuser.guest")
def own(path: str) -> bool:
    """Whether *path* is in a folder of whoever is current's own, not one somebody else handed on.

    A door shows a user their own folders and what was shared with
    them (:func:`browsable`).  What the daemon writes down of a folder
    it showed (the list the file picker keeps of it) it writes down of
    the user's own folders alone: the names in a folder that another
    user shared or lent stay that user's, and go from this user's
    lists when the share ends or the files are sealed or deleted.

    Args:
        path: A file or a folder, which need not be there; its real
            path decides.

    Returns:
        Whether *path* is the current user's own: always, in an
        installation with one user.
    """
    return True


@singularity.takes_over("multiuser.guest")
@contextmanager
def one_look() -> Iterator[None]:
    """Have every :func:`browsable` asked in the block answer for one moment.

    A listing asks about each entry of a folder and a crawl about each
    folder of a tree.  Where several users work on one machine, what a
    user is shown besides their own folders is read once for the block
    instead of once for each path.  An installation with one user has
    nothing to read: here the block changes nothing.
    """
    yield


@singularity.takes_over("multiuser.guest")
def others_below(folder: str) -> list[str]:
    """Return what lies in *folder*, at any depth, that belongs to another user of the machine.

    What :func:`browsable` keeps shut for whoever is current, found
    without asking about every path: a crawl of *folder* leaves these
    out, a search does not enter them, and an action that takes
    *folder* as a whole (a copy, a move, a deletion) is refused while
    there are any.

    Args:
        folder: A folder, which need not be there; its real path decides.

    Returns:
        Their real paths: none, in an installation with one user.
    """
    return []


@singularity.takes_over("multiuser.guest")
def another_users(path: str, whole: bool = False) -> str:
    """Return why a file tool or a file action of the owner's leaves *path* alone, else ``''``.

    The owner's tools and file actions work anywhere on the machine but
    in a folder of another user that was not shared with the owner
    (:func:`browsable`).  A guest's are held to the guest's folders by
    :func:`readable` and :func:`writable`, the rule of the sandbox,
    which lets a guest's task read the installed programs as well: this
    has nothing to add for a guest.  Nor for a path no file can have
    (a NUL in it, or a character no name encodes), which is nobody's:
    what is done with it fails by itself, and says why.

    Args:
        path: An absolute path; its real path decides.
        whole: The action takes what is at *path* with all that is in
            it (a copy, a move, a deletion): a folder that holds one of
            another user (:func:`others_below`) is left alone as well.

    Returns:
        ``''`` (always, in an installation with one user, and for a
        guest) or the refusal, a sentence without a full stop.
    """
    return ""


@singularity.takes_over("multiuser.guest")
def open_file(path: str | os.PathLike[str], flags: int, work_dir: str, mode: int = 0o666) -> int:
    """``os.open(path, flags, mode)`` for whoever is current.

    For the owner it is ``os.open``.  For a guest the file is one
    :func:`readable` allows, or :func:`writable` when *flags* write,
    create or empty, and a symbolic link put into the path after that
    check gains nothing.

    Args:
        path: The file (a folder, with ``os.O_DIRECTORY``).
        flags: As for ``os.open``.
        work_dir: The work folder of the run, as for :func:`policy`.
        mode: As for ``os.open``.

    Returns:
        The descriptor; the caller closes it.

    Raises:
        Refused: The guest may not open the file that way.
        OSError: As ``os.open``.
    """
    return os.open(path, flags, mode)


@singularity.takes_over("multiuser.guest")
def make_dirs(path: str | os.PathLike[str], work_dir: str, mode: int = 0o777) -> None:
    """``os.makedirs(path, mode, exist_ok=True)`` for whoever is current.

    For the owner it is ``os.makedirs``.  For a guest every folder is
    made inside one the guest may write, never through a symbolic link.

    Args:
        path: The folder to make, with its missing parents.
        work_dir: The work folder of the run, as for :func:`policy`.
        mode: As for ``os.makedirs``.

    Raises:
        Refused: The guest may not write there.
        OSError: As ``os.makedirs``.
    """
    os.makedirs(path, mode, exist_ok=True)


@singularity.takes_over("multiuser.guest")
def make_dir(path: str | os.PathLike[str], work_dir: str, mode: int = 0o777) -> None:
    """``os.mkdir(path, mode)`` for whoever is current: the folder is new, the caller's alone.

    For the owner it is ``os.mkdir``.  For a guest the folder is made
    inside its parent, which the guest may write, never through a
    symbolic link.

    Args:
        path: The folder to make; its parent is there.
        work_dir: The work folder of the run, as for :func:`policy`.
        mode: As for ``os.mkdir``.

    Raises:
        Refused: The guest may not write there.
        OSError: As ``os.mkdir`` (``FileExistsError``: the name is taken).
    """
    os.mkdir(path, mode)


@singularity.takes_over("multiuser.guest")
def write_text(path: str | os.PathLike[str], text: str, work_dir: str) -> None:
    """Put a file that holds *text* in the place of *path*, in one step, for whoever is current.

    Whoever reads *path* meanwhile reads the file of before or the new
    one, whole, and of two writers the file of one is left.  For the
    owner it is :func:`kiss.core.utils.atomic_write_text` with the
    permissions of ``Path.write_text`` for a new file and a symbolic
    link at *path* replaced, not followed.  For a guest the file is one
    :func:`writable` allows, staged and renamed inside its folder, which
    is held open: a symbolic link put into the path after that check
    gains nothing.

    Args:
        path: The file; its missing folders are made.  A file that is
            there keeps its permission bits.
        text: What the file is to hold, as UTF-8.
        work_dir: The work folder of the run, as for :func:`policy`.

    Raises:
        Refused: The guest may not write there.
        OSError: The file could not be written; *path* is as it was.
    """
    atomic_write_text(Path(path), text, create_mode=0o666, follow_symlink=False)


@singularity.takes_over("multiuser.guest")
def write_bytes(path: str | os.PathLike[str], data: bytes, work_dir: str) -> None:
    """Put a file that holds *data* in the place of *path*, in one step, for whoever is current.

    As :func:`write_text`, for bytes and in a folder that is there: for
    the owner it is :func:`kiss.core.utils.atomic_write_bytes`, and a
    guest's file is staged and renamed inside its folder, which is held
    open.

    Args:
        path: The file, in a folder that is there.  A file that is
            there keeps its permission bits.
        data: What the file is to hold.
        work_dir: The work folder of the run, as for :func:`policy`.

    Raises:
        Refused: The guest may not write there.
        OSError: The file could not be written; *path* is as it was.
    """
    atomic_write_bytes(Path(path), data, create_mode=0o666, follow_symlink=False)


@singularity.takes_over("multiuser.guest")
def work_dir(requested: str, shared: Iterable[str] = ()) -> str:
    """Return the folder whoever is current works in when they ask for *requested*.

    For the owner it is *requested*, unchanged.  A guest works in the
    folders of their own, in those the owner lets every guest work in
    and in those shared with them: a *requested* that is none of them is
    replaced by the work folder of the guest's home.

    Args:
        requested: The folder asked for; may be empty.
        shared: The work folders of the chats and projects shared with
            the guest in full mode, each by its real path.

    Returns:
        The folder to work in: *requested* for the owner (always, in an
        installation with one user), a real path for a guest.
    """
    return requested


@singularity.takes_over("multiuser.guest")
@contextmanager
def helper() -> Iterator[None]:
    """Let the block start a trusted helper program of the daemon outside the sandbox.

    For the few programs the daemon itself runs to do a fixed job on
    behalf of the calling code: the process table (``ps``), a
    connector's bridge program, the daemon's own module as a process.
    The program and its arguments are the daemon's choice, never a
    guest's, and it is started with :func:`helper_env`.  Outside a guest
    context the block changes nothing.
    """
    yield


@singularity.takes_over("multiuser.guest")
def helper_env() -> dict[str, str]:
    """Return the environment of a helper program started inside :func:`helper`.

    For the owner it is a copy of the daemon's environment.  A guest's is
    built from nothing: of the daemon's environment it holds what a
    program needs to start and to find its code (the account, the
    locale, the search paths, the proxy settings), none of the machine's
    API keys and nothing of the owner's session or runs, with
    ``KISS_HOME`` naming the guest's store.  What else a helper reads,
    its caller adds.

    Returns:
        A new dict the caller may add to.
    """
    return child_environ()


@singularity.takes_over("multiuser.guest")
def install(shared_folders: Callable[[str], Iterable[str]] | None = None) -> None:
    """Install the backstops of a daemon that serves guests; call once where the daemon starts.

    From then on a thread started by code in a guest context runs in
    that context, and a process start made in a guest context is refused
    with :class:`SpawnRefused` unless its command is one :func:`command`
    made for that guest or it is made inside :func:`helper`.  Code that
    never enters a guest context is not affected, and no code of an
    installation with one user does: here nothing is installed.

    Args:
        shared_folders: Given a user's e-mail address, returns the work
            folders of the chats and projects shared with that user in
            full mode.
    """
