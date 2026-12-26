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
from kiss.core.processes import child_environ, pid_alive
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
def open_shown(path: str | os.PathLike[str], flags: int) -> int:
    """``os.open(path, flags)`` of a file that a door reads by itself, for whoever is current.

    The file picker reads the ``.gitignore`` of every folder it lists,
    whatever that name leads to, and nobody asked it for that file.
    Where several users work on one machine, the file is opened only
    where a door may show it to whoever is current (:func:`browsable`):
    its real path decides, and then what was really opened, so that a
    symbolic link, also one put into the path meanwhile, reaches no
    file of another user.  An installation with one user has no other
    user's file to keep shut: here it is ``os.open``.

    Args:
        path: The file to read.
        flags: As for ``os.open``; none that writes, creates or empties.

    Returns:
        The descriptor; the caller closes it.

    Raises:
        Refused: No door may show the file to whoever is current.
        OSError: As ``os.open``.
    """
    return os.open(path, flags)


@singularity.takes_over("multiuser.guest")
def open_listed(path: str | os.PathLike[str]) -> int | None:
    """Open the folder *path* for the file picker to list through its descriptor; ``None``: by name.

    Where several users work on one machine, the picker lists a folder
    through what was really opened, where a door may show it to whoever
    is current (:func:`open_shown`): a symbolic link that a program of
    a guest puts in the place of a folder while its tree is walked
    brings no name out of a folder of another user into the list.  An
    installation with one user has no such folder: here it is ``None``,
    and the folder is listed by its name.

    Args:
        path: The folder to list.

    Returns:
        The descriptor, which the caller closes, or ``None`` for a
        folder to list by its name.

    Raises:
        Refused: No door may show the folder to whoever is current.
        OSError: As ``os.open``.
    """
    return None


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
def store_open(store: Path | None) -> Iterator[None]:
    """Run the block with the store *store* of a guest held open, or not at all.

    For code that reads, makes or changes a file of a user on a thread
    that may go on after the task it was started for: the index of a
    memory, which is brought up to date from the user's pages, with
    the user's key of the embedding model, on a worker thread that a
    task leaves behind when it is stopped or stops waiting for it.
    The owner's files (*store* is ``None``) are in the machine home,
    which is never closed: the block runs.  A guest's are in the
    guest's store, which is sealed while nobody uses it.  One that is
    open is not sealed before the block is left, so what the block
    writes is sealed with it.  One that is closed stays closed, and
    the block does not run: it has nothing to read there, and would
    make folders and files beside the sealed store.  An installation
    with one user has no store to seal: here the block runs.

    Args:
        store: The store the files are in
            (:attr:`kiss.core.user_context.UserContext.store`), ``None``
            for the owner's files.

    Raises:
        FileNotFoundError: The store is closed: sealed, deleted, locked
            with its user's key, or open in another daemon.
        OSError: Nobody could tell whether the store is open; a
            ``TimeoutError`` when it was being opened or sealed for
            as long as its module waits.
    """
    yield


@singularity.takes_over("multiuser.guest")
@contextmanager
def store_held(can_end: bool = False) -> Iterator[Callable[[], None]]:
    """Run the block with the files of whoever is current held open, or refuse it.

    For the worker of a page's command that goes on after the command
    was answered for: a commit, the probe of the connectors.  The
    command was let in while its user's files were open, and the
    worker may start when they are not any more.  The owner's files
    are in the machine home, which is never closed: the block runs.  A
    guest's are in the guest's store, which is sealed while nobody
    uses it and locked when the guest says so.  One that is open is
    not sealed before the block is left, and a guest who locks it
    meanwhile is told that it is in use.  One that is closed stays
    closed and the block does not run: the worker tells its page what
    the command would have been told at the door.

    Args:
        can_end: Whether the block is work that can be done again and
            that its user did not start: the probe of the connectors,
            which a page asks for whenever it loads.  A guest who
            locks their files while it runs is not told that they are
            in use: the block is told to end, and the lock waits a
            few seconds for it.

    Yields:
        What a block that *can_end* calls before and after a step
        that takes long, and has called every moment while it waits
        for one (:func:`kiss.core.processes.run_process_group`, after
        each of the short waits it takes): it raises
        :class:`Refused` once the block is to end, and does nothing
        before, or for the owner.

    Raises:
        Refused: The files of the guest are closed.  The text is for
            the guest, and names no path.
    """

    def goes_on() -> None:
        """Do nothing: nobody tells a block of the owner to end."""

    yield goes_on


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
def browser_command(
    argv: list[str], env: Mapping[str, str], write: Iterable[str], read: Iterable[str] = ()
) -> tuple[list[str], dict[str, str], str | None]:
    """Return how the driver of a browser is started for whoever is current.

    For the owner it is ``(argv, env, None)``: the driver starts as it
    always did.  A guest's browser opens the pages the guest picks, so
    its driver, and with it the Chromium the driver starts, runs in
    the guest's sandbox: the command is the sandbox launcher's, good
    for one start, with the environment to start it with and the
    folder to start it in.

    Args:
        argv: The driver and its arguments.
        env: What the driver's package adds to its environment.
        write: The folders of the guest's store the browser writes:
            first the temporary folder, then the profile folder of the
            launch when that is no folder of the first.
        read: More folders of the store the browser reads.

    Returns:
        The command, the environment to start it with and the folder
        to start it in (``None``: the caller's).  ``(argv, env, None)``
        for the owner: always, in an installation with one user.

    Raises:
        Refused: This machine cannot sandbox, or a folder is not one
            of the guest's store.
    """
    return argv, dict(env), None


@singularity.takes_over("multiuser.guest")
def browser_env(temp: str) -> dict[str, str]:
    """Return the environment of the Chromium that a driver of :func:`browser_command` starts.

    For the owner it is empty: the caller keeps the environment it
    builds.  A guest's is the one of the browser's sandbox, built from
    nothing.

    Args:
        temp: The temporary folder of the browser, a folder of the
            guest's store.

    Returns:
        A new dict the caller may add to; empty for the owner: always,
        in an installation with one user.

    Raises:
        Refused: *temp* is not a folder of the guest's store.
    """
    return {}


@singularity.takes_over("multiuser.guest")
def browser_pid(launcher: int, number: int) -> int | None:
    """Return the number this machine knows a process of a browser by.

    A guest's Chromium may tell the number a process has inside its
    sandbox, which is another process's on the machine.

    Args:
        launcher: The process the driver was started as
            (:func:`browser_command`).
        number: What the browser calls a process of its own.

    Returns:
        The machine's number of that process, ``None`` when it is not
        found.  *number* itself for the owner: always, in an
        installation with one user.
    """
    return number


@singularity.takes_over("multiuser.guest")
def profile_in_use(folder: str, pid: int, temp: str | None) -> bool:
    """Whether the browser that left its number *pid* in the profile *folder* still runs.

    Args:
        folder: The profile folder.
        pid: The process number in its lock.
        temp: The temp folder of a guest's browsers, where the socket
            of the one that has the profile open lies; ``None`` when
            the owner asks.

    Returns:
        True while a browser has the profile open.  For the owner
        (always, in an installation with one user) that is while the
        process *pid* lives.
    """
    return pid_alive(pid)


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
