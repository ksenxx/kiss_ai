# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""File-system actions behind the remote Explorer's context menu.

The remote webapp's Explorer view offers the VS Code Explorer context
menu (New File..., New Folder..., Rename..., Delete, Cut / Copy /
Paste, Find in Folder..., Compare Selected), and a file of the
viewer's computer dropped on one of its folders is uploaded there.
Each becomes one ``fsAction`` command that the daemon
(``web_server.py``) runs through :func:`fs_action` on a worker
thread.  Every function here is a plain synchronous operation on
absolute paths the daemon already resolved; it returns a reply dict
and never raises.

Like VS Code's own Explorer, a paste that would overwrite an existing
entry is refused unless the client confirmed the replacement
(``overwrite``), and a copy into the entry's own folder gets the
"name copy" suffix VS Code uses.

The actions that change the tree run one at a time
(:data:`MUTATION_LOCK`): each checks that its destination is free and
creates it in a separate step, and two unconfirmed requests for one
name (two surfaces' Explorers run on separate threads) that both found
it free would otherwise both create it, the second silently
overwriting the first's entry.  The search and compare actions change
nothing and run alongside.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import os
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, NamedTuple

from kiss.core import guest, singularity
from kiss.core.locked import locked
from kiss.core.processes import run_capped
from kiss.server import drive_home

FS_ACTIONS: frozenset[str] = frozenset(
    {
        "newFile",
        "newFolder",
        "rename",
        "delete",
        "copy",
        "move",
        "findInFolder",
        "compare",
        "upload",
    }
)
"""Every action :func:`fs_action` accepts."""

FIND_MAX_MATCHES = 2000
"""Cap on the lines one ``findInFolder`` reply lists."""

TEXT_MAX_BYTES = 4 * 1024 * 1024
"""Cap on the UTF-8 bytes of text one ``findInFolder`` / ``compare`` reply carries."""

_TOOL_TIMEOUT_S = 30
"""Deadline of the ``git grep`` / ``git diff`` child of one request."""

_FIND_EXCLUDED_DIRS = (".git", ".svn", ".hg", "node_modules", ".venv", "__pycache__")

_FOUND_ROW = re.compile(rb"([^\0]+)\0(\d+)\0([^\n]*)\n")
"""A line ``git grep -n -z`` found: the path, the line's number and its text."""

_LINE_PIECE = 64 * 1024
"""Bytes of a line that :func:`_held` reads at a time; a longer line is read in pieces."""

_PATH_ESCAPES = {
    7: b"\\a", 8: b"\\b", 9: b"\\t", 10: b"\\n", 11: b"\\v", 12: b"\\f", 13: b"\\r",
    34: b'\\"', 92: b"\\\\",
}
"""How git writes the bytes of a path that it quotes (:func:`_quoted`)."""

_LINK_SETTINGS = ("-c", f"core.attributesFile={os.devnull}", "-c", "core.autocrlf=false")
"""Settings of ``git diff`` for the copy that stands for a link (:func:`compare_files`).

Git asks what the attributes say of a file (that it is binary, a filter,
a ``textconv`` program) and changes the ends of its lines where the
owner's settings say so, and does neither to a link; the copy is a file.
So the owner's attributes are an empty file to that run, the machine's
are left out of it (``GIT_ATTR_NOSYSTEM``), and no line end is changed.
"""

_NAMES_IN = (b"diff --git ", b"--- ", b"+++ ", b"Binary files ")
"""How the lines begin in which git writes the names of the two files of a diff."""

_UNSAID = re.compile(rb"[\0-\x08\x0b-\x1f\x7f]")
"""The bytes git writes as ``?`` in an error: control characters, but no tab and no newline."""

_COPY_CHUNK = 1024 * 1024
"""Bytes of a file :func:`_copy_file` reads at a time."""

MUTATION_LOCK = threading.RLock()
"""Held by every action that changes the tree, from its checks to its last step.

The editor's save (``RemoteAccessServer._handle_save_file``) holds it too,
from its version check to its publish: a rename or a paste onto the file
between the two would report success and then lose its entry to the save.
"""


def fs_action(
    action: str,
    path: str,
    dest: str = "",
    name: str = "",
    query: str = "",
    overwrite: bool = False,
    root: str = "",
    data: bytes = b"",
) -> dict[str, Any]:
    """Run one Explorer context-menu action.

    Args:
        action: One of :data:`FS_ACTIONS`.
        path: The absolute path the menu was opened on (for ``newFile``
            / ``newFolder`` / ``upload`` the parent folder; for
            ``compare`` the first file; for ``findInFolder`` the folder
            searched).
        dest: ``rename``: the new absolute path; ``copy`` / ``move``: the
            destination FOLDER; ``compare``: the second file.
        name: ``newFile`` / ``newFolder`` / ``upload``: the entry name
            (may contain ``/`` to create intermediate folders, like VS Code).
        query: ``findInFolder``: the text searched for (literal).
        overwrite: ``copy`` / ``move`` / ``rename`` / ``upload``: replace
            an existing destination instead of refusing.
        root: The workspace: the folder a new entry goes into, the
            folder of the entry renamed, deleted, copied or moved and
            the destination folder must lie in it on disk, and the
            action works in them as it resolved them (see
            :func:`_pinned`).  Empty: no such limit.  A guest's is the
            folder that name leads to when the action begins, whatever
            it leads to later (:func:`_workspace`).
        data: ``upload``: the bytes of the file.

    Returns:
        ``{"ok": True, "path": <resulting path>}`` (plus ``"text"`` for
        ``findInFolder`` / ``compare``, ``"exists": True`` when a paste
        or an upload was refused because the destination exists) or
        ``{"error": <message>}``; the latter for a guest of the machine
        whose *root* is not a folder the guest may work in
        (:func:`_guest_refusal`), and for the owner of a machine with
        several users where the action would touch what belongs to
        another user (:func:`_others_refusal`).
    """
    refusal = _guest_refusal(path, dest, root) or _others_refusal(action, path, dest, name)
    if refusal:
        return {"error": refusal}
    try:
        if action == "findInFolder":
            return find_in_folder(path, query)
        if action == "compare":
            return compare_files(path, dest)
        with _workspace(root) as root, drive_home.syncing(path, dest):
            if action == "newFile":
                return _new_entry(path, name, False, root)
            if action == "newFolder":
                return _new_entry(path, name, True, root)
            if action == "rename":
                return _rename(path, dest, overwrite, root)
            if action == "delete":
                return _delete(path, root)
            if action == "copy":
                return _paste(path, dest, False, overwrite, root)
            if action == "move":
                return _paste(path, dest, True, overwrite, root)
            if action == "upload":
                return _upload(path, name, data, overwrite, root)
    except FileExistsError as exc:
        return {
            "error": f"A file or folder {Path(exc.filename or dest).name} already exists",
            "exists": True,
        }
    except (OSError, ValueError) as exc:
        # ValueError: an embedded NUL byte, which pathlib's exists()
        # answers False to and the creating call then refuses.
        return {"error": f"{action} failed: {exc}"}
    return {"error": f"Unknown file action: {action}"}


@contextlib.contextmanager
def _workspace(root: str) -> Iterator[str]:
    """Yield the name an action that changes the tree knows the workspace *root* by.

    The owner's is *root* itself.  A guest's request names the
    workspace, and a program of the guest can make that name lead
    elsewhere at any moment: checked by its name and found again by its
    name, the workspace may be two folders, the second one the owner's.
    So a guest's is opened once, following no link
    (:func:`_open_folder`), what was opened must be a folder the guest
    may work in, and the action gets the descriptor's name
    (``/proc/self/fd/N``): every later look at the workspace
    (:func:`_resolved`) finds the folder that was opened.

    Raises:
        OSError: A guest's workspace cannot be opened, is not a folder
            the guest may work in (``PermissionError``), or this system
            pins no folder (:data:`_PINS`): the action would work by
            names that a guest's program can lead elsewhere meanwhile.
    """
    if not guest.active():
        yield root
        return
    if not _PINS:  # pragma: no cover — macOS and Windows; Linux pins (see the test module)
        raise PermissionError("a guest's files cannot be changed from the Explorer on this system")
    fd = _open_folder(os.path.realpath(root))
    try:
        pinned = f"/proc/self/fd/{fd}"
        refusal = _no_workspace(os.path.realpath(pinned))
        if refusal:
            raise PermissionError(refusal)
        yield pinned
    finally:
        os.close(fd)


def _no_workspace(folder: str) -> str:
    """Return why the folder at the real path *folder* is no workspace of the current guest's.

    ``''`` for a folder the guest may work in
    (:func:`kiss.core.guest.work_dir`: ``work`` of their home, a folder
    granted to them, the folders inside those) that the guest's programs
    may write as their work folder (:func:`kiss.core.guest.writable`,
    which refuses a granted folder that would open the machine home or a
    credential folder of the owner).  The second alone is not enough: a
    guest's programs may write all of the guest's home, and the rest of
    that home is no workspace.
    """
    if guest.work_dir(folder) != folder:
        return f"{folder} is not a folder a guest of this machine may work in"
    return guest.writable(folder, folder)


def _safe_name(name: str) -> str:
    """Validate a new-entry name: no empty segments, no ``..``."""
    parts = name.replace("\\", "/").split("/")
    if "\0" in name or any(p in ("", ".", "..") for p in parts):
        raise OSError("invalid name")
    return "/".join(parts)


class _NewTarget(NamedTuple):
    """Where :func:`_new_target` lets a new entry go."""

    target: Path  # the entry: the folder / the name
    rel: str  # the name as validated (:func:`_safe_name`), as a reply spells it
    real_parent: str  # the real path of the folder, in the workspace


def _new_target(parent: str, name: str, root: str) -> _NewTarget | dict[str, Any]:
    """Return where the new entry *name* under *parent*, a folder of the workspace *root*, goes.

    Or the reply that refuses it: *parent* is no folder, *name* is no
    valid name, or a nested *name* leaves *parent*.  Whether the entry
    exists is the caller's question.
    """
    if not os.path.isdir(parent):
        return {"error": f"Not a folder: {parent}"}
    try:
        rel = _safe_name(name)
    except OSError:
        return {"error": f"Not a valid name: {name!r}"}
    target = Path(parent) / rel
    # A nested name must not leave *parent* through a symlinked
    # intermediate folder that mkdir/touch would follow (the missing
    # tail of the name resolves lexically).
    real_parent = _resolved(parent, root)
    if os.path.commonpath([os.path.realpath(target.parent), real_parent]) != real_parent:
        return {"error": f"Not inside the folder: {rel}"}
    return _NewTarget(target, rel, real_parent)


@locked(MUTATION_LOCK)
def _new_entry(parent: str, name: str, is_dir: bool, root: str) -> dict[str, Any]:
    """Create a file or folder named *name* under *parent*, a folder of the workspace *root*."""
    checked = _new_target(parent, name, root)
    if isinstance(checked, dict):
        return checked
    target, rel, real_parent = checked
    if target.exists() or target.is_symlink():
        return {"error": f"A file or folder {rel} already exists", "exists": True}
    _make_entry(real_parent, target, is_dir)
    return {"ok": True, "path": str(target)}


@locked(MUTATION_LOCK)
def _upload(parent: str, name: str, data: bytes, overwrite: bool, root: str) -> dict[str, Any]:
    """Write *data* to the file *name* under *parent*, a folder of the workspace *root*.

    The name is checked and its missing folders are created as for
    :func:`_new_entry`, and a file or a link of that name is in the
    way (``exists``) unless *overwrite*.  A folder of that name is
    never replaced by a file, nor a file in the way of one of the
    folders by a folder: those are refused without ``exists``, which
    is what asks the user whether to replace; so is a folder made at
    the name while the file is written.  The file is written in
    its folder as that folder was resolved (:func:`_pinned`), so a
    folder swapped for a link meanwhile leads the write nowhere else,
    and gets its name in one step: a new one, and one in a link's
    place, by :func:`_write_new`, which replaces the link itself and
    writes nothing through it; a file's replacement by
    :func:`kiss.core.guest.write_bytes`, which keeps the permission
    bits of the file it replaces.  Both write the file for whoever is
    current, a guest's as the guest's.
    """
    checked = _new_target(parent, name, root)
    if isinstance(checked, dict):
        return checked
    target, rel, real_parent = checked
    in_the_way = f"A folder {rel} is in the way: a folder is not replaced by a file"
    if target.is_dir() and not target.is_symlink():
        return {"error": in_the_way}
    if (target.exists() or target.is_symlink()) and not overwrite:
        return {"error": f"A file or folder {rel} already exists", "exists": True}
    if not target.parent.is_dir():
        try:
            _make_entry(real_parent, target.parent, True)
        except FileExistsError as exc:
            return {"error": f"A file {Path(exc.filename).name} is in the way of a folder"}
    # The guest's workspace by its real path, as a sandbox policy names folders.
    work_dir = os.path.realpath(root)
    with _pinned(target.parent, root, target.name) as folder:
        leaf = folder / target.name
        try:
            if overwrite and not leaf.is_symlink():
                guest.write_bytes(leaf, data, work_dir)
            else:
                _write_new(leaf, data, work_dir, overwrite)
        except (FileExistsError, IsADirectoryError, PermissionError):
            # PermissionError: what Windows makes of a rename onto a folder.
            if leaf.is_dir() and not leaf.is_symlink():
                return {"error": in_the_way}
            raise
    return {"ok": True, "path": str(target)}


def _write_new(leaf: Path, data: bytes, work_dir: str, replace: bool = False) -> None:
    """Put a file that holds *data* at the free name *leaf*, in one step.

    Or, when *replace*, in the place of the entry of that name: a link
    is replaced, never written through.

    The file is written under a name of its own beside *leaf*, created
    exclusively without following a link, for whoever is current
    (:func:`kiss.core.guest.open_file`) and with the permissions
    ``newFile`` gives one.  It then gets *leaf* by a rename that takes
    no name taken meanwhile (:func:`_rename_noreplace`): nobody reads a
    half-written file, and an entry an external writer has put at
    *leaf* since the check stays (unless *replace*: ``os.replace``).
    The staged file never outlives a failure.

    Raises:
        FileExistsError: *leaf* was taken meanwhile.
        OSError: The file could not be written; nothing is left of it.
    """
    staged = leaf.with_name(f".kiss-upload-{uuid.uuid4().hex}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_BINARY", 0)  # Windows: no newline translation
    try:
        with open(guest.open_file(staged, flags, work_dir), "wb") as file:
            file.write(data)
        if replace:
            os.replace(staged, leaf)
        else:
            _rename_noreplace(staged, leaf)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(staged)
        raise


def _make_entry(real_parent: str, target: Path, is_dir: bool) -> None:
    """Create *target* and its missing folders below *real_parent*, the real path of a folder."""
    if hasattr(os, "O_PATH") and {os.open, os.mkdir} <= os.supports_dir_fd:
        _create_pinned(real_parent, target, is_dir)
    # macOS and Windows keep the creation by path, so a folder swapped for a link after the
    # checks is still followed there: no O_PATH to open an unreadable folder, no host to verify on.
    elif is_dir:
        target.mkdir(parents=True)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch(exist_ok=False)


def _create_pinned(root: str, target: Path, is_dir: bool) -> None:
    """Create *target* and its missing parent folders below *root*, following no link.

    :func:`_new_entry` checked the name as a path, and a creation by path
    follows whatever an external writer has put there since, a link out
    of *root* in place of a folder included.  So every folder is opened
    relative to the one before it and refused if it is a link: the
    deepest existing one by its real path (:func:`_open_folder`; the
    links the check accepted resolved), the missing ones as they are
    created.
    The replies stay those of the creation by path: what it refused (a
    name through something that is no folder, a path too long or not
    encodable) is asked of the path first and refused with its error.
    """
    with contextlib.suppress(FileNotFoundError):
        os.lstat(target if is_dir else target.parent)  # fails where pathlib's first mkdir did
    names = [target.name]
    folder = target.parent
    while not folder.is_dir():
        names.insert(0, folder.name)
        folder = folder.parent
    if os.path.lexists(folder / names[0]):  # a dangling link, or a file where a folder goes
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(folder / names[0]))
    real = os.path.realpath(folder)
    Path(real).relative_to(root)  # ValueError: moved out of *root* since the check
    fd = _open_folder(real)
    spelled = folder  # an error names the entry as the request spelled it, like one by path
    try:
        _leave_others(Path(f"/proc/self/fd/{fd}"), folder, (names[0],))
        for name in names[:-1]:
            spelled /= name
            try:
                below = os.open(name, _FOLDER, dir_fd=fd)
            except FileNotFoundError:
                os.mkdir(name, dir_fd=fd)
                below = os.open(name, _FOLDER, dir_fd=fd)
            os.close(fd)
            fd = below
        spelled /= names[-1]
        if is_dir:
            os.mkdir(names[-1], dir_fd=fd)
        else:
            with contextlib.suppress(FileNotFoundError):
                os.lstat(target)  # fails where the open by path did: too long, not encodable
            os.close(os.open(names[-1], os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666, dir_fd=fd))
    except OSError as exc:
        raise OSError(exc.errno, exc.strerror, str(spelled)) from exc
    finally:
        os.close(fd)


def _resolved(folder: str | Path, root: str) -> str:
    """The real path of *folder*, which must lie in the workspace *root* if one is given."""
    real = os.path.realpath(folder)
    if root and not Path(real).is_relative_to(os.path.realpath(root)):
        raise OSError(f"Not inside the workspace: {folder}")
    return real


#: How a folder is opened to work in it: never through a link, and (``O_PATH``) even when
#: it may be searched but not read.  Linux only, see :func:`_pinned`.
_FOLDER = (
    os.O_DIRECTORY | os.O_NOFOLLOW | os.O_PATH  # pyright: ignore[reportAttributeAccessIssue]
    if hasattr(os, "O_PATH")
    else 0
)

#: Whether a folder is worked in through a descriptor of it, spelled ``/proc/self/fd/N``.
_PINS = bool(_FOLDER) and os.path.isdir("/proc/self/fd")


def _open_folder(real: str) -> int:
    """Open the folder at the resolved path *real*; the caller closes the descriptor.

    Every call that takes a path resolves it again, through whatever an
    external writer has put on the way since it was checked: a link in
    place of a folder leads out of the workspace.  So every folder from
    ``/`` down is opened in the one before it and refused if it is a
    link, and the caller works in the folder it gets, wherever the path
    leads by then.
    """
    fd = os.open("/", _FOLDER)
    path = "/"
    try:
        for name in Path(real).parts[1:]:
            path = os.path.join(path, name)
            below = os.open(name, _FOLDER, dir_fd=fd)
            os.close(fd)
            fd = below
    except OSError as exc:
        os.close(fd)
        raise OSError(exc.errno, exc.strerror, path) from exc
    return fd


@contextlib.contextmanager
def _pinned(folder: str | Path, root: str, *names: str) -> Iterator[Path]:
    """Yield a name of *folder* that keeps naming the folder it is now.

    The links of *folder* are resolved once, the result must lie in the
    workspace *root* (:func:`_resolved`), and the action then works
    through a descriptor of that folder (:func:`_open_folder`), spelled
    ``/proc/self/fd/N``: a folder on the way that is swapped for a link
    after the check leads no deletion, rename or paste out of the
    workspace.  Nor into a folder of another user: the entries *names*
    of the folder, those the action reads, creates, replaces or takes
    away, are asked about again once the folder is open
    (:func:`_leave_others`).  An error raised meanwhile names the
    folder as the request spelled it.

    macOS and Windows have no such spelling and keep the checked name:
    a folder swapped for a link is still followed there, as it is by
    :func:`_new_entry`.

    Raises:
        kiss.core.guest.Refused: The folder that was opened makes one
            of *names* an entry of another user's.
    """
    real = _resolved(folder, root)
    if not _PINS:
        yield Path(folder)
        return
    with _named(_open_folder(real), folder) as pinned:
        _leave_others(pinned, folder, names)
        yield pinned


def _leave_others(pinned: Path, folder: str | Path, names: tuple[str, ...]) -> None:
    """Refuse the owner's action on the entries *names* of the open folder *pinned*.

    The request was asked about by its names (:func:`_others_refusal`).
    A program of a guest that may write in a folder of the path (one
    the owner lends) can give a name there to a link meanwhile, and the
    folder that was then opened is one of another user's, or one that
    holds the folders of the users.  So the same question
    (:func:`kiss.core.guest.another_users`) is asked again about each
    entry by the path the kernel knows the open folder by: the action
    works in that folder, whatever its name leads to later.

    Raises:
        kiss.core.guest.Refused: An entry is another user's and was not
            shared with the owner, or holds a folder of another user;
            said of the entry as the request spelled its *folder*.
    """
    real = os.path.realpath(pinned)
    for name in names:
        refusal = guest.another_users(os.path.join(real, name), True)
        if refusal:
            raise guest.Refused(refusal.replace(real, str(folder), 1))


@contextlib.contextmanager
def _opened(folder: str | Path) -> Iterator[Path]:
    """Yield a name of *folder*, a folder below a pinned one, that keeps naming it.

    Like :func:`_pinned`, without the walk from ``/``: *folder* is opened as it
    is named and refused if it is a link.
    """
    if not _PINS:
        yield Path(folder)
        return
    with _named(os.open(folder, _FOLDER), folder) as pinned:
        yield pinned


@contextlib.contextmanager
def _named(fd: int, folder: str | Path) -> Iterator[Path]:
    """Yield the ``/proc/self/fd/N`` name of the open folder or file *fd*, closed at the end.

    An error raised meanwhile names it as *folder* spells it.
    """
    pinned = f"/proc/self/fd/{fd}"
    try:
        yield Path(pinned)
    except FileExistsError:
        raise  # reported by the name of the entry alone
    except OSError as exc:
        # Up to its "/" or its closing quote: /proc/self/fd/97 is not /proc/self/fd/9.
        text = str(exc).replace(pinned + "/", os.path.join(folder, ""))
        raise OSError(text.replace(repr(pinned), repr(str(folder)))) from exc
    finally:
        os.close(fd)


@locked(MUTATION_LOCK)
def _rename(path: str, dest: str, overwrite: bool, root: str) -> dict[str, Any]:
    """Rename *path* to *dest* (an absolute path in the same folder).

    Like VS Code's Rename..., the entry stays in its folder: *dest*
    must be a sibling name (``a/b`` renames across folders are not a
    rename).  A symlink is renamed itself, never its target.  The
    folder is pinned (:func:`_pinned`) and must lie in *root*.
    """
    src = Path(path)
    if src.name in ("", "..") or not os.path.lexists(src):  # a root, "..": no entry of a folder
        return {"error": f"Not found: {path}"}
    if not dest:
        return {"error": "Not a valid name: ''"}
    target = Path(dest)
    done = {"ok": True, "path": str(target)}
    # Compared as spelled: Windows paths compare case-insensitively, and
    # a rename that changes only the case of a name must still rename.
    if str(target) == str(src):
        return done
    if target.parent != src.parent or target.name in ("", ".", ".."):
        return {"error": f"Not a valid name: {target.name!r}"}
    os.fsencode(target)  # a name that cannot be encoded is refused as the request spelled it
    with _pinned(src.parent, root, src.name, target.name) as folder:
        src, target = folder / src.name, folder / target.name
        if not os.path.lexists(target):
            _rename_noreplace(src, target)
        elif _is_same_entry(src, target):
            _rename_case(src, target)
        elif not overwrite:
            return {
                "error": f"A file or folder {target.name} already exists",
                "exists": True,
            }
        else:
            # No-clobber, as a paste publishes: a destination an editor
            # recreated after the old entry was put aside is kept, with the
            # source, and the old entry stays at the backup the error names.
            _replace(target, _rename_noreplace, src)
    return done


class _RetainedError(OSError):
    """An entry taken under a name of the action's own got no name back: it stays there."""


def _rename_noreplace(src: Path, target: Path) -> None:
    """Rename an entry without replacing a concurrently created target.

    Atomically, with the platform's rename that refuses an existing
    target.  Where there is none (NFS, 9p, CephFS and eCryptfs take no
    rename flag; a C library without ``renameat2``) the entry is first
    taken under a name of the rename's own and gets the new name from
    there (:func:`_link_or_rename`): the name it loses is then not one
    an editor has saved to since.  An entry that cannot get the new
    name gets the old one back.

    Raises:
        FileExistsError: *target* exists.
        _RetainedError: The entry got neither name, the old one being taken
            since: it stays where the message says.
        OSError: The rename failed otherwise.
    """
    if os.name == "nt":
        try:
            os.rename(src, target)
        except FileExistsError:
            # Windows reports the source in ``filename`` for this error; callers
            # must name the destination that was concurrently created.
            raise FileExistsError(
                errno.EEXIST, os.strerror(errno.EEXIST), str(target)
            ) from None
        return
    if "\0" in str(src) or "\0" in str(target):
        raise ValueError("embedded null byte")
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        rename = getattr(libc, "renamex_np", None)
        args: tuple[int | bytes, ...] = (os.fsencode(src), os.fsencode(target), 4)  # RENAME_EXCL
    else:
        rename = getattr(libc, "renameat2", None)
        args = (-100, os.fsencode(src), -100, os.fsencode(target), 1)  # AT_FDCWD, NOREPLACE
    code = errno.ENOSYS
    if rename is not None:
        if rename(*args) == 0:
            return
        code = ctypes.get_errno()
    if code not in (errno.EINVAL, errno.ENOSYS, errno.ENOTSUP):
        raise OSError(code, os.strerror(code), str(target))
    claim = src.with_name(f".kiss-rename-{uuid.uuid4().hex}")
    try:
        os.rename(src, claim)
    except OSError as exc:  # said of the target, as above, not of the claim
        raise OSError(exc.errno, exc.strerror, str(target)) from None
    try:
        _link_or_rename(claim, target)
    except BaseException:
        try:
            _link_or_rename(claim, src)
        except OSError as exc:
            raise _RetainedError(f"Source changed; retained entry at {claim}: {exc}") from exc
        raise


def _link_or_rename(claim: Path, name: Path) -> None:
    """Rename *claim*, an entry under a name of the action's own, to *name* unless that is taken.

    As a hard link, which refuses an existing *name*, and the claim
    then goes.  What takes no hard link (a folder, any entry on FAT) is
    renamed after a look at *name*: nothing better exists there, and
    ``rename`` replaces no folder that holds anything.  An error is
    said of *name*, not of the claim.
    """
    try:
        try:
            os.link(claim, name, follow_symlinks=False)
        except OSError as exc:
            if isinstance(exc, FileExistsError) or os.path.lexists(name):
                raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST)) from None
            os.rename(claim, name)
        else:
            os.unlink(claim)
    except OSError as exc:
        raise OSError(exc.errno, exc.strerror, str(name)) from None


def _is_same_entry(src: Path, target: Path) -> bool:
    """Whether the existing *target* is *src* itself, its name spelled in another case.

    On a case-insensitive file system (macOS, Windows, a Linux
    ``casefold`` folder) ``A.txt`` finds ``a.txt``: the rename of
    ``a.txt`` to ``A.txt`` then finds its own source at the destination,
    while the folder holds no entry named exactly ``A.txt``.  An entry
    with that exact name is another entry, even when it is a hard link
    of the same file.
    """
    return os.path.samestat(os.lstat(src), os.lstat(target)) and (
        target.name not in os.listdir(target.parent)
    )


def _rename_case(src: Path, target: Path) -> None:
    """Rename *src* to *target*, the same entry's name in another case.

    Through a temporary name in the same folder: a Linux ``casefold``
    folder takes the direct rename of an entry onto itself as a no-op.
    No step replaces an entry an editor saved meanwhile.  A failed
    second step puts the entry back under *src* only if that name is
    still free; otherwise the entry stays at the temporary name, which
    the error gives.
    """
    aside = src.with_name(f".{src.name}.renaming-{uuid.uuid4().hex}")
    _rename_noreplace(src, aside)
    try:
        _rename_noreplace(aside, target)
    except BaseException:
        _give_back(aside, src)
        raise


def _remove(target: Path) -> None:
    """Delete *target*, whatever it is (a symlink is unlinked, not followed)."""
    if target.is_symlink() or not target.is_dir():
        target.unlink()
    else:
        shutil.rmtree(str(target))  # as a str: its error names the folder the way it was given


def _replace(target: Path, operation: Callable[..., _Copied | OSError | None], *args: Any) -> None:
    """Run ``operation(*args, target)`` -- which creates *target* -- over an existing *target*.

    The old entry is first renamed aside (same folder, so atomic) and
    only deleted once the operation succeeded. Operations publish atomically;
    on failure the old entry is put back only if the name is still free.
    Otherwise the backup is retained and named in the error, never restored
    over a concurrent writer's entry; the error keeps what the operation
    said, which may name an entry the operation retained itself.

    Once *target* is complete the old entry and the source a move had to
    copy (the operation's result, see :func:`_finish_move`) are deleted.
    One that cannot be deleted does not keep the other: the error names
    what stayed, and the new *target* is never rolled back for it.
    """
    backup = target.with_name(f".{target.name}.replaced-{uuid.uuid4().hex}")
    os.rename(target, backup)
    try:
        moved = operation(*args, target)
    except BaseException as failed:
        try:
            _rename_noreplace(backup, target)
        except OSError as exc:
            kept = f"Replacement failed; retained entry at {backup}: {exc}"
            raise OSError(f"{kept}; {failed}" if isinstance(failed, OSError) else kept) from exc
        raise
    try:
        _remove(backup)
    except OSError as exc:
        try:
            _finish_move(moved)
        except OSError as also:
            raise OSError(f"{exc}; {also}") from also
        raise
    _finish_move(moved)


@locked(MUTATION_LOCK)
def _delete(path: str, root: str) -> dict[str, Any]:
    """Delete *path*, an entry of a folder of *root*, permanently (the remote host has no trash)."""
    target = Path(path)
    if target.name == ".." or not os.path.lexists(target):  # "..": the folder above its folder
        return {"error": f"Not found: {path}"}
    if target.parent == target:
        return {"error": "Refusing to delete a file-system root"}
    with _pinned(target.parent, root, target.name) as folder:
        _remove(folder / target.name)
    return {"ok": True, "path": str(target)}


def _copy_name(dest_dir: Path, src: Path) -> Path:
    """The name VS Code gives a copy pasted into its own folder.

    ``a.txt`` becomes ``a copy.txt``, then ``a copy 2.txt`` and so on
    until a free name is found.
    """
    stem, suffix = src.stem, src.suffix
    if src.is_dir():
        stem, suffix = src.name, ""
    candidate = dest_dir / f"{stem} copy{suffix}"
    n = 2
    while candidate.exists() or candidate.is_symlink():
        candidate = dest_dir / f"{stem} copy {n}{suffix}"
        n += 1
    return candidate


@locked(MUTATION_LOCK)
def _paste(path: str, dest_dir: str, move: bool, overwrite: bool, root: str) -> dict[str, Any]:
    """Copy or move *path* into the folder *dest_dir*; both folders pinned, and in *root*."""
    src = Path(path)
    if src.name in ("", "..") or not os.path.lexists(src):  # a root, "..": no entry of a folder
        return {"error": f"Not found: {path}"}
    if not os.path.isdir(dest_dir):
        return {"error": f"Not a folder: {dest_dir}"}
    with (
        _pinned(src.parent, root, src.name) as folder,
        _pinned(dest_dir, root, src.name) as dest,
    ):
        src = folder / src.name
        same_folder = src.parent.resolve() == dest.resolve()
        if src.is_dir() and not src.is_symlink():
            try:
                dest.resolve().relative_to(src.resolve())
            except ValueError:
                pass
            else:
                return {"error": f"Cannot paste {src.name} into itself"}
        if move and same_folder:
            # Moving an entry into the folder it is already in changes nothing.
            return {"ok": True, "path": str(Path(path))}
        target = dest / src.name
        if same_folder:
            target = _copy_name(dest, src)
            overwrite = False
        if not os.path.lexists(target):
            _transfer(move, src, target)
        elif not overwrite:
            return {
                "error": f"A file or folder {src.name} already exists",
                "exists": True,
            }
        elif move:
            _replace(target, _rename_or_copy, src)
        else:
            _replace(target, _transfer, False, src)
    return {"ok": True, "path": str(Path(dest_dir) / target.name)}


def _transfer(move: bool, src: Path, target: Path) -> None:
    """Move or copy *src* to the not-yet-existing *target* (symlinks as links)."""
    if move:
        _finish_move(_rename_or_copy(src, target))
    else:
        staging = tempfile.TemporaryDirectory(prefix=".kiss-copy-", dir=target.parent)
        with staging as name, _opened(name) as folder:
            staged = folder / "entry"
            _copy_entry(src, staged, src.is_dir() and not src.is_symlink())
            _publish(staged, target)


def _is_closed_folder(path: Path) -> bool:
    """Whether *path* is a folder, not a link to one, whose mode closes it to writing.

    Such a folder changes its parent by no rename (its ``..`` would
    change), and no entry of it can be deleted.  Root, whom no mode
    binds, finds no folder closed; nor does a read-only filesystem
    close one (what is moved from it is still copied, see
    :func:`_rename_or_copy`).
    """
    mode = os.lstat(path).st_mode
    return stat.S_ISDIR(mode) and not mode & stat.S_IWUSR and not os.access(path, os.W_OK)


def _publish(staged: Path, target: Path) -> None:
    """Rename the complete copy *staged* to the free name *target* in the folder above its own.

    The copy of a folder closed to writing (:func:`_is_closed_folder`) is
    as closed as the folder: it is opened to its owner for the rename and
    closed again after it, through a descriptor of it where folders are
    pinned (:func:`_opened`), so a link put at either name is not followed.
    """
    if not _is_closed_folder(staged):
        _rename_noreplace(staged, target)
        return
    with _opened(staged) as copy:
        mode = stat.S_IMODE(os.stat(copy).st_mode)
        os.chmod(copy, mode | stat.S_IWUSR)
        _rename_noreplace(staged, target)
        os.chmod(copy if _PINS else target, mode)


def _copy_entry(src: Path, dst: Path, is_folder: bool) -> None:
    """Copy *src*, a folder with all below it or else a file or a link, to the new *dst*.

    An entry that is at *dst* already (put into the copy being prepared, or
    the same name in another case) fails the copy as any other error does:
    a ``FileExistsError`` would offer the destination, which is not taken,
    for replacement.
    """
    try:
        (_copy_folder if is_folder else _copy_file)(src, dst)
    except FileExistsError as exc:
        raise OSError(str(exc)) from exc


def _copy_folder(src: str | Path, dst: str | Path) -> None:
    """Copy the folder *src* and all below it to the new folder *dst*, like ``copytree``.

    ``shutil.copytree`` copies a tree by name: a folder below *src* that an
    external writer swaps for a link once it was listed is followed out of
    the workspace, and so is a folder of the copy.  Here every folder, read
    or written, is opened in the one above it and refused if it is a link
    (:func:`_opened`), and what it holds is copied through that descriptor.
    Where folders are not pinned (:func:`_pinned`) the tree is copied by name.
    """
    if not _PINS:
        shutil.copytree(src, dst, symlinks=True, copy_function=_copy_file)
        return
    os.mkdir(dst)
    with _opened(src) as source, _opened(dst) as copy:
        with os.scandir(source) as listing:
            entries = list(listing)
        for entry in entries:
            is_folder = entry.is_dir(follow_symlinks=False)
            _copy_entry(source / entry.name, copy / entry.name, is_folder)
        shutil.copystat(source, copy)


def _copy_file(src: str | Path, dst: str | Path) -> None:
    """Copy *src*, a file or a link (as a link), to *dst* with its metadata, like ``copy2``.

    ``shutil.copy2`` looks whether *src* is a pipe and then opens it by
    name: a pipe an external writer puts there in between is opened all
    the same, and without a writer that open never returns -- under
    :data:`MUTATION_LOCK`, so every later action waits behind it.  Here
    the file is opened without waiting and without following a link, and
    read only if what was opened is a regular file.  *dst* is created, so
    a link put where it goes is not written through.  The times and
    permissions go from the file that was read to the file that was
    written, by descriptor (:func:`_named`): a link put at either name
    since is not followed.

    Nor is the file read to its end as ``copyfileobj`` reads it: one a
    program appends to faster than it is read has none while the
    program writes.  A file that has grown is copied as far as it went
    when it was opened.  Its size alone ends no copy: procfs says 0 of
    a file that holds text.
    """
    if os.name == "nt":  # no pipe can take a file's place there
        shutil.copy2(src, dst, follow_symlinks=False)
        return
    if os.path.islink(src):
        os.symlink(os.readlink(src), dst)
        shutil.copystat(src, dst, follow_symlinks=False)
        return
    fd = os.open(src, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    try:
        status = os.fstat(fd)
        if not stat.S_ISREG(status.st_mode):
            what = "a named pipe" if stat.S_ISFIFO(status.st_mode) else "not a regular file"
            raise shutil.SpecialFileError(f"`{src}` is {what}")
        with open(fd, "rb", closefd=False) as fsrc, open(dst, "xb") as fdst:
            left = status.st_size  # of what the file held when it was opened
            while data := fsrc.read(min(left, _COPY_CHUNK) if left else _COPY_CHUNK):
                if not left and os.fstat(fd).st_size > status.st_size:
                    break  # the rest was appended since
                fdst.write(data)
                left = max(left - len(data), 0)
            fdst.flush()  # a write after this would change the times set now
            if _PINS:
                with _named(os.dup(fd), src) as old, _named(os.dup(fdst.fileno()), dst) as new:
                    shutil.copystat(old, new)
            else:  # macOS: a descriptor has no name there, see _pinned
                shutil.copystat(src, dst, follow_symlinks=False)
    finally:
        os.close(fd)


class _Copied(NamedTuple):
    """The source a move had to copy, kept until the destination is committed."""

    claimed: Path  # where it is kept: a name of the move's own, in its folder
    src: Path  # the name it had
    signature: int  # what it was when it was copied, see _signature


def _signature(entry: Path) -> int:
    """A number that a change of *entry*, or of anything below it, changes.

    The sum, over the entry and all below it, of a hash of its file, its
    size and its times: a tree of any size is told in one number.  No
    link is followed: a folder is listed through a descriptor of it
    (:func:`_opened`).
    """
    status = os.lstat(entry)
    state = (status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns)
    signature = hash(state)
    if stat.S_ISDIR(status.st_mode):
        with _opened(entry) as folder:
            signature += sum(_signature(folder / name) for name in os.listdir(folder))
    return signature


def _rename_or_copy(src: Path, target: Path) -> _Copied | OSError | None:
    """Rename, or copy an owned source; return what is left to delete or a deferred error.

    Not ``shutil.move``, which deletes the source it had to copy at once:
    under :func:`_replace` a failed deletion would roll back *target*, by
    then the only complete copy.  The copied source is deleted by
    :func:`_finish_move`, once *target* is committed.  Until then it has
    a name of the move's own, so that what is deleted is what was copied
    and not an entry saved at *src* since.  What it was when the copy
    began goes along (:func:`_signature`): a source written to since,
    through a file opened before the move, is not deleted either.  The
    name is in the source's own folder, which the caller pinned: a
    folder made for it is reached by name, and a link put in that
    folder's place had its entry copied and deleted.

    A folder closed to writing (:func:`_is_closed_folder`) moves by that
    rename or not at all: copied, it would be left under the move's name
    beside its copy, since its entries cannot be deleted from it.
    """
    try:
        _rename_noreplace(src, target)
        return None
    except (FileExistsError, _RetainedError):
        raise
    except OSError as exc:
        if _is_closed_folder(src):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(src)) from exc
    claimed = src.with_name(f".kiss-move-{uuid.uuid4().hex}")
    try:
        os.rename(src, claimed)
    except OSError as exc:
        # Keep the historical copy-on-rename-denial behavior, but never attempt
        # to delete a pathname we could not claim. Report after committing the copy.
        _transfer(False, src, target)
        return exc
    try:
        copied = _Copied(claimed, src, _signature(claimed))
        _transfer(False, claimed, target)
    except BaseException:
        if os.path.lexists(claimed):
            _give_back(claimed, src)
        raise
    return copied


def _give_back(claimed: Path, src: Path) -> None:
    """Rename *claimed*, an entry an action took, back to *src* unless that name was taken since.

    Raises:
        OSError: It was, or the rename failed otherwise: the entry
            stays at *claimed*, which the message names.
    """
    try:
        _rename_noreplace(claimed, src)
    except OSError as exc:
        raise OSError(f"Source changed; retained entry at {claimed}: {exc}") from exc


def _finish_move(copied: _Copied | OSError | None) -> None:
    """Delete the source a move had to copy, once the destination is committed.

    Only the source that was copied: one that changed since (a writer
    that had a file of it open, a program at work in the folder) gets
    its name back and fails the move, beside the copy at the
    destination.  So does one that cannot be looked at again (an entry
    of it went between its listing and the look at it).  What changes
    it after this look is lost with it, as in any move between two
    file systems.
    """
    if isinstance(copied, OSError):
        raise copied
    if copied is None:
        return
    try:
        changed = _signature(copied.claimed) != copied.signature
    except OSError:
        changed = True
    if changed:
        _give_back(copied.claimed, copied.src)
        raise OSError(f"Source changed while it was copied; retained entry at {copied.src}")
    _remove(copied.claimed)


#: Stderr bytes :func:`find_in_folder` and :func:`compare_files` keep
#: for their error reply.
_STDERR_KEEP_BYTES = 65536


def _guest_refusal(path: str, dest: str, root: str) -> str:
    """Return why a guest of the machine may not run an action on *path* and *dest*, else ``''``.

    Always ``''`` for the owner.  A guest's actions need the workspace
    *root*, a folder the guest may work in (:func:`_no_workspace`): the
    actions that change files are confined to it (:func:`_pinned`) as
    it is opened for them (:func:`_workspace`: the answer here is about
    the name, which may lead elsewhere a moment later), and a search or
    a comparison runs in the guest's sandbox.  *path* and *dest* must be
    spelled inside *root*: nothing outside it is looked at, so no answer
    tells a guest what exists elsewhere on the machine.
    """
    if not guest.active():
        return ""
    if not root:
        return "A guest's file actions need a workspace folder"
    refusal = _no_workspace(os.path.realpath(root))
    if refusal:
        return refusal
    base = os.path.normpath(root)
    for name in (path, dest):
        spelled = os.path.normpath(name) if name else base
        if spelled != base and not spelled.startswith(base.rstrip(os.sep) + os.sep):
            return f"Not inside the workspace: {name}"
    return ""


def _others_refusal(action: str, path: str, dest: str, name: str) -> str:
    """Return why the owner's *action* leaves the files of another user alone, else ``''``.

    Always ``''`` in an installation with one user, and for a guest,
    whose actions are held to the workspace (:func:`_guest_refusal`).
    No entry the action reads, creates, replaces or takes away may lie
    in a folder of another user that was not shared with the owner, and
    none may be a folder that holds one: its copy, or the folder under
    another name, would be shown as the owner's
    (:func:`kiss.core.guest.another_users`).  A search may start above
    such folders; it does not enter them (:func:`find_in_folder`).
    """
    if action == "findInFolder":
        return guest.another_users(path)
    entries = [os.path.join(path, name)] if action in ("newFile", "newFolder") else [path]
    if action in ("copy", "move"):
        entries.append(os.path.join(dest, os.path.basename(path)))
    elif dest:
        entries.append(dest)
    return next(filter(None, (guest.another_users(entry, True) for entry in entries)), "")


def find_in_folder(folder: str, query: str) -> dict[str, Any]:
    """Search *folder* recursively for the literal text *query*.

    Runs ``git grep --no-index -n -I -F`` (binary files, VCS and
    dependency folders and ``.gitignore``d files skipped) and returns
    the matches as ``relative/path:line: text`` lines — the same
    information VS Code's search results tree shows — capped at
    :data:`FIND_MAX_MATCHES`.  ``git`` is used instead of ``grep``
    because it is the one search tool present on every platform the
    daemon runs on (Windows ships no ``grep``); ``--no-index`` makes it
    walk *folder* directly, so it works outside a repository too.
    What lies in *folder* and belongs to another user of the machine
    (:func:`kiss.core.guest.others_below`) is not searched.  Where a
    user has such a folder, the search runs where *folder* leads when
    it begins, and where a program of that user can write there, in
    *folder* as it was opened (:func:`_searched`): a line is then a
    match once the daemon has read it there itself
    (:func:`_confirmed`).

    Returns:
        ``{"ok": True, "path": folder, "query": query, "text": <lines>,
        "count": <matches>, "truncated": bool}`` or ``{"error": ...}``.
    """
    if not os.path.isdir(folder):
        return {"error": f"Not a folder: {folder}"}
    if not query:
        return {"error": "Nothing to search for"}
    # ``--no-color --no-column --no-full-name`` pin the ``path:line:text``
    # shape the parser below relies on; a user's ``[color]``/``[grep]``
    # git config would otherwise change it.  ``core.quotePath=false``
    # lists a non-ASCII file name as it is spelled, not octal-escaped.
    cmd = [
        "git", "-c", "core.quotePath=false", "grep", "--no-index", "--exclude-standard",
        "--no-color", "--no-column", "--no-full-name", "-n", "-I", "-F", "-e", query, "--", ".",
    ]
    cmd += [f":(exclude,glob)**/{d}/**" for d in _FIND_EXCLUDED_DIRS]
    with _searched(folder) as (cwd, root):
        real = os.path.realpath(cwd) if root is None else os.readlink(cwd)
        refusal = guest.another_users(real)
        if refusal:
            return {"error": refusal.replace(real, folder, 1)}
        if root is not None:
            cmd.insert(cmd.index("-n"), "-z")  # the rows _confirmed reads
        # ``literal``: a name is no pattern, whatever characters it holds.
        cmd += [
            f":(exclude,literal){os.path.relpath(other, real)}"
            for other in guest.others_below(real)
        ]
        try:
            # A stream cut mid-line ends with a partial match: ``last_full_line``
            # drops it.
            proc = run_capped(
                cmd, cwd=cwd, limit=TEXT_MAX_BYTES, timeout=_TOOL_TIMEOUT_S,
                keep_stderr=_STDERR_KEEP_BYTES, last_full_line=True,
            )
        except OSError as exc:
            return {"error": f"git grep failed: {exc}"}
        if proc.timed_out:
            return {"error": "Search timed out"}
        if not proc.truncated and proc.returncode not in (0, 1):
            return {"error": proc.stderr.strip() or "git grep failed"}
        found = proc.stdout if root is None else _confirmed(root, proc.stdout)
    if found is None:
        return {"error": "Search timed out"}
    # Only the terminator git writes ends a row (``splitlines`` would also cut a matched
    # line at a form feed, U+2028 or a lone CR); a stream that was not cut ends with one.
    lines = found.decode("utf-8", "replace").split("\n")
    if not lines[-1]:
        del lines[-1]
    truncated = proc.truncated or len(lines) > FIND_MAX_MATCHES
    kept = [
        (line[2:] if line.startswith("./") else line).removesuffix("\r")
        for line in lines[:FIND_MAX_MATCHES]
    ]
    return {
        "ok": True,
        "path": folder,
        "query": query,
        "text": "\n".join(kept) + ("\n" if kept else ""),
        "count": len(lines),
        "truncated": truncated,
    }


@contextlib.contextmanager
def _searched(folder: str) -> Iterator[tuple[str, int | None]]:
    """Yield the name ``git grep`` searches *folder* by and the descriptor behind that name.

    *folder* itself and ``None`` where no folder is pinned
    (:data:`_PINS`).  Elsewhere a program of a guest can give a name
    of the path to a link once the request was asked about
    (:func:`_others_refusal`), and git would search a folder of
    another user.  So git is given the real path of *folder*, and
    ``None``, where no such program can write that folder, one in it
    or one around it (:func:`_others_write`), and where no other user
    has a folder on the machine: no name of that path, and none below
    it, leads elsewhere by the time git comes to it.  Where one can,
    the folder is opened, no link followed (:func:`_open_folder`), and
    git works in what was opened: the name is the descriptor's, as
    another process reaches it.
    """
    if not _PINS:
        yield folder, None
        return
    real = os.path.realpath(folder)
    if not (_others_write(real) and guest.others_below(os.sep)):
        yield real, None
        return
    fd = _open_folder(real)
    try:
        yield f"/proc/{os.getpid()}/fd/{fd}", fd
    finally:
        os.close(fd)


def _confirmed(root: int, found: bytes) -> bytes | None:
    """Return, as ``git grep -n`` writes them, the lines of *found* that the daemon reads too.

    *found* is what ``git grep -n -z`` wrote of the open folder *root*
    (:data:`_FOUND_ROW`).  git opens a file by its name after it looked
    what the name is: a program of a guest that swaps a folder of the
    tree for a link in between has git report a line of a file of
    another user.  So no line is taken from git's word: each file is
    read again from *root* down, folder by folder (:func:`_held_below`),
    and a line is kept when the file holds that text under that number.

    Returns:
        The lines kept, or ``None`` when the files were not read
        within the time a search may take (:data:`_TOOL_TIMEOUT_S`): a
        file put in the place of one that git read may have no end.
    """
    deadline = time.monotonic() + _TOOL_TIMEOUT_S
    rows = _FOUND_ROW.findall(found)
    folders: dict[bytes, dict[bytes, dict[int, bytes]]] = {}
    for path, number, text in rows:
        folder, name = os.path.split(path)
        folders.setdefault(folder, {}).setdefault(name, {})[int(number)] = text
    held: set[tuple[bytes, int]] = set()
    with guest.one_look():  # whose folders are whose is read once for all the folders
        for folder, files in folders.items():
            held |= _held_below(root, folder, files, deadline)
    if time.monotonic() > deadline:
        return None
    return b"".join(
        b"%b:%b:%b\n" % (_quoted(path), number, text)
        for path, number, text in rows
        if (path, int(number)) in held
    )


def _held_below(
    root: int, folder: bytes, files: dict[bytes, dict[int, bytes]], deadline: float,
) -> set[tuple[bytes, int]]:
    """Return the path and the number of every line of *files* that its file holds.

    *files* names files of *folder*, a path below the open folder
    *root*, each with the texts looked for by their numbers
    (:func:`_held`).  Every folder of the path is opened in the one
    before it, none through a link; none for a path that leads to no
    folder by now.  The one that holds the files is asked about once,
    by the path the kernel knows it by: a folder that the owner may
    take whole (:func:`kiss.core.guest.another_users`) holds no file of
    another user, and the files of any other are asked about one by
    one.
    """
    held: set[tuple[bytes, int]] = set()
    with contextlib.ExitStack() as opened:
        try:
            fd = root
            for name in folder.split(b"/") if folder else ():
                fd = os.open(name, _FOLDER, dir_fd=fd)
                opened.callback(os.close, fd)
            whole = not guest.another_users(os.readlink(f"/proc/self/fd/{fd}"), True)
        except OSError:
            return held
        for name, lines in files.items():
            numbers = _held(fd, name, lines, whole, deadline)
            held |= {(os.path.join(folder, name), number) for number in numbers}
    return held


def _held(
    folder: int, name: bytes, lines: dict[int, bytes], whole: bool, deadline: float,
) -> set[int]:
    """Return the numbers of *lines* under which the file *name* holds their text.

    None for a file that is not there or not the owner's to see.  The
    file is opened in the open *folder*, not through a link, and asked about by
    the path the kernel knows it by
    (:func:`kiss.core.guest.another_users`) unless the folder is the
    owner's *whole*: a folder of a user who came to the machine since
    the search began is not read either.

    The file may be another than the one git read, as long as a guest's
    program wants: no line of it is held in memory beyond the longest
    text that is looked for (:data:`_LINE_PIECE`), and the reading ends
    at the time *deadline* (``time.monotonic``).
    """
    held: set[int] = set()
    size = max(_LINE_PIECE, max(map(len, lines.values())) + 1)
    last = max(lines)
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
    except OSError:
        return held
    try:
        if not whole and guest.another_users(os.readlink(f"/proc/self/fd/{fd}")):
            return held
        with open(fd, "rb", closefd=False) as file:  # refuses a folder
            number, starts = 1, True
            while number <= last and time.monotonic() < deadline:
                piece = file.readline(size)
                if not piece:
                    break
                ends = piece.endswith(b"\n")
                # A whole line: the piece starts one, and ends it or the file.
                entire = starts and (ends or len(piece) < size)
                if entire and lines.get(number) == piece.removesuffix(b"\n"):
                    held.add(number)
                starts = ends
                number += ends
    except OSError:
        pass
    finally:
        os.close(fd)
    return held


def _quoted(path: bytes) -> bytes:
    """Return *path* as git writes a path under ``core.quotePath=false``.

    In quotes, with its escapes, where a byte is a control character, a
    quote or a backslash; as it is otherwise.
    """
    if not any(byte < 32 or byte in (34, 92, 127) for byte in path):
        return path
    return b'"%b"' % b"".join(
        _PATH_ESCAPES.get(byte) or (bytes((byte,)) if 32 <= byte != 127 else b"\\%03o" % byte)
        for byte in path
    )


def compare_files(a: str, b: str) -> dict[str, Any]:
    """Unified diff of two files (VS Code's "Compare Selected").

    Uses ``git diff --no-index`` so the output is the same diff format
    the commit graph shows, without needing either file in a repo.
    Where another user has a folder on the machine, git compares what
    the daemon read of a file that a program of theirs can change
    (:func:`_staged`): the diff is the one it writes of the two names,
    as they were asked about (:func:`_head_as_asked`) and as long as
    the reply may be.

    Returns:
        ``{"ok": True, "path": a, "dest": b, "text": <diff>,
        "truncated": bool}`` or ``{"error": ...}``.

    Raises:
        kiss.core.guest.Refused: A file is not one that is shown to the
            owner of a machine with several users.
        ValueError: The record of the folders once lent is not a list
            of absolute paths, where git would be given what the
            daemon read of a file (:func:`_staged`).
        sqlite3.Error: The shares cannot be read there.
    """
    for p in (a, b):
        if not os.path.isfile(p):
            return {"error": f"Not a file: {p}"}
    deadline = time.monotonic() + _TOOL_TIMEOUT_S
    out, truncated = b"", False
    try:
        with _staged(a, b, deadline) as (folder, runs, asked):
            # The names of the copies are replaced in the head of git's diff, which holds
            # a name three times at most: that many bytes more than the reply has room for
            # are read, so the reply is full where the paths are the shorter names, and a
            # name that was cut where the reading ended lies beyond it.
            spare = 3 * sum(len(_written(name)) for name in asked)
            for names, link in runs:
                room = TEXT_MAX_BYTES - len(out)
                proc = run_capped(
                    [  # core.quotePath=false: as in find_in_folder
                        # --git-dir: no repository, so none around the daemon's own folder is
                        # asked for the filters and textconv programs its settings name.
                        "git", "--git-dir", os.devnull, "-c", "core.quotePath=false",
                        *(_LINK_SETTINGS if link else ()),
                        "diff", "--no-color", "--no-ext-diff", "--no-index", "--", *names,
                    ],
                    cwd=folder, limit=room + spare,
                    timeout=max(deadline - time.monotonic(), 0), keep_stderr=_STDERR_KEEP_BYTES,
                    env={**os.environ, "GIT_ATTR_NOSYSTEM": "1"} if link else None,
                )
                if proc.timed_out:
                    return {"error": "diff timed out"}
                # --no-index exits 1 when the files differ, 0 when identical.
                if not proc.truncated and proc.returncode not in (0, 1):
                    # The names first: one that ends with a space ends git's words with it.
                    said = {_said(name): _said(path) for name, path in asked.items()}
                    return {"error": _as_asked(proc.stderr, said).strip() or "git diff failed"}
                diff = _head_as_asked(proc.stdout, asked)
                out += (_of_a_link(diff) if link else diff)[:room]
                truncated = proc.truncated or len(diff) > room
                if truncated:
                    break
    except TimeoutError:
        return {"error": "diff timed out"}
    except OSError as exc:
        return {"error": f"diff failed: {exc}"}
    text = out.decode("utf-8", "replace")
    if not text:
        text = f"{a} and {b} are identical\n"
    return {"ok": True, "path": a, "dest": b, "text": text, "truncated": truncated}


@contextlib.contextmanager
def _staged(
    a: str, b: str, deadline: float,
) -> Iterator[tuple[str | None, list[tuple[list[str], bool]], dict[str, str]]]:
    """Yield the folder ``git diff`` runs in, its runs to compare *a* with *b*, and their paths.

    A run is the two names git is given and whether a link is behind
    them (:func:`_runs`); the paths are those that were asked about,
    by the names git is given for them (:func:`_as_asked`).  ``None``,
    the daemon's own folder, and one run of the two names where git
    may open both files by their names (:func:`_by_name`), and where
    no other user has a folder on the machine.  Elsewhere a program of
    a guest can give a name of a path to a link once the request was
    asked about (:func:`_others_refusal`), and git would show a file
    of another user.  So git is given the name of a file only where no
    such program can change what it names, and of any other file what
    the daemon read of it, in a folder of the daemon's own
    (:func:`_given`), under the path that was asked about
    (:func:`_plain`).  A link is read there too: to git a link and
    what was read of one are two kinds of file.  A file that is asked
    about under two spellings is read once, and git is given two
    names of its copy, as it has two names of the file.  A path that
    begins with ``//`` is given as the path of its copy with one ``/``
    more: git writes a path without its first ``/``, and takes a name
    that still begins with one for the side that has no file, where
    the owner's settings write nothing before a name
    (``diff.noprefix``).  The folder of what the daemon read is one
    for temporary files, and the daemon's own where no program of
    another user can write a folder around it (:func:`_route`,
    :func:`_others_write`).  Where one can, what was read has no more
    than a name there, as a file has in a lent folder, and nothing is
    compared; nor is anything where that cannot be told.  The files
    are read by the time *deadline* (``time.monotonic``).

    Raises:
        TimeoutError: A file was not read in time.
        PermissionError: A program of another user can write a folder
            around the folder for temporary files.
        OSError: A file cannot be opened or copied, or the record of
            the folders once lent cannot be read.
        ValueError: That record is not a list of absolute paths.
        sqlite3.Error: The shares cannot be read.
        kiss.core.guest.Refused: A file is not shown to the owner.
    """
    with guest.one_look():  # the shares are read once for the two files
        by_name = {path: _by_name(path) for path in dict.fromkeys((a, b))}
    if all(by_name.values()) or not guest.others_below(os.sep):
        yield None, [([a, b], False)], {}
        return
    with tempfile.TemporaryDirectory(prefix="kiss-compare-") as stage:
        if any(_others_write(place) for place in _route(stage)):
            raise PermissionError(
                errno.EACCES,
                "A program of another user can write the folder for temporary files",
                os.path.dirname(stage),
            )
        given: dict[str, tuple[str, bool]] = {}
        read: dict[str, tuple[str, bool]] = {}
        for path, named in by_name.items():
            if named and not os.path.islink(path):  # git runs in the folder of the copies
                given[path] = (os.path.join(os.getcwd(), path), False)
                continue
            plain = _plain(path)
            name, links = read.get(plain) or _given(plain, stage, deadline)
            copy = os.path.join(os.curdir, name) if plain in read else name
            if path.startswith(os.sep * 2):
                copy = os.sep + os.path.join(stage, copy)
            given[path], read[plain] = (copy, links), (name, links)
        asked = {name: path for path, (name, _) in given.items()}
        yield stage, _runs(given[a], given[b]), asked


def _as_asked(error: str, asked: dict[str, str]) -> str:
    """Return git's *error* with the paths that were asked about in the place of git's names.

    Git names a file as it was given.  *asked* has the path for each
    name git was given: for one that stands for what the daemon read
    (:func:`_given`) the path of the file, and for a path the path
    itself, so no name is replaced within the path of the other file;
    each as git writes it there (:func:`_said`, :func:`_written`).
    A longer name is looked for first, in one pass over the words, and
    a name is one where no letter, digit, ``.`` or ``-`` comes before
    it and none of these or a ``/`` after it: the one letter that
    names a file in ``/`` is not that letter in every word.
    """
    if not asked:
        return error
    names = "|".join(map(re.escape, sorted(asked, key=len, reverse=True)))
    parts = re.split(rf"(?<![\w.-])({names})(?![\w./-])", error)
    return "".join(asked.get(part, part) for part in parts)


def _said(path: str) -> str:
    """Return the path *path* as the daemon reads it in an error of git's.

    Git writes ``?`` for a control character that is no tab and ends
    no line (:data:`_UNSAID`), and its words are read as UTF-8, with a
    mark for a byte that is none (:func:`kiss.core.processes.run_capped`).
    """
    return _UNSAID.sub(b"?", os.fsencode(path)).decode("utf-8", "replace")


def _head_as_asked(diff: bytes, asked: dict[str, str]) -> bytes:
    """Return *diff* with, in its head, the names git writes of the paths that were asked about.

    Git writes the name of a file as it was given (:func:`_written`),
    and what the daemon read has the name of the path that was asked
    about only where that path is plain (:func:`_plain`): not where
    it is a second spelling of a file or begins with ``//``
    (:func:`_staged`), nor where it is long and what was read has a
    short name (:func:`_short`).  The head is all that comes before the
    first changed lines, which begin with ``@@``; the names are
    replaced as in an error (:func:`_as_asked`), in the lines where
    git writes them (:data:`_NAMES_IN`).  A diff of plain paths, each
    given as it is written, is returned as git wrote it.
    """
    names = {_written(name): _written(path) for name, path in asked.items()}
    if all(name == path for name, path in names.items()):
        return diff
    head, changes, rest = diff.partition(b"\n@@")
    lines = [
        _as_asked(line.decode("latin-1"), names).encode("latin-1")
        if line.startswith(_NAMES_IN) else line
        for line in head.split(b"\n")
    ]
    return b"\n".join(lines) + changes + rest


def _written(path: str) -> str:
    """Return the name git writes in the head of a diff for the file it is given as *path*.

    Without the ``/`` that a path from the root begins with, and with
    git's escapes where it writes the name in quotes (:func:`_quoted`).
    Each byte of the name is a character of the text returned, as the
    head is read to look for it.
    """
    name = os.fsencode(path[path.startswith(os.sep):])
    quoted = _quoted(name)
    return (name if quoted == name else quoted[1:-1]).decode("latin-1")


def _runs(first: tuple[str, bool], second: tuple[str, bool]) -> list[tuple[list[str], bool]]:
    """Return the runs of ``git diff`` that compare two files as git compares their names.

    Each of *first* and *second* is the name git is given and whether
    the file is a link (:func:`_staged`).  One run of the two names,
    unless one is a link and the other is not: of such a pair git
    writes that the one was deleted and the other made, which is each
    of them compared with nothing.
    """
    (one, one_links), (other, other_links) = first, second
    if one_links == other_links:
        return [([one, other], one_links)]
    return [([one, os.devnull], one_links), ([os.devnull, other], other_links)]


def _of_a_link(diff: bytes) -> bytes:
    """Return *diff*, which git wrote of the copy of a link, as git writes it of the link.

    The copy is a file to git, which tells the kind at the end of a
    line of the head: ``100644`` of a file, ``120000`` of a link.  It
    tells it once, twice where it takes the first name for the side
    that has no file (:func:`_staged`), and not at all where that
    name is the only one; never in a line that holds a name
    (:data:`_NAMES_IN`), and what a link says, below the head, may
    end as such a line does.
    """
    head, changes, rest = diff.partition(b"\n@@")
    lines = [
        line[:-6] + b"120000"
        if line.endswith(b" 100644") and not line.startswith(_NAMES_IN) else line
        for line in head.split(b"\n")
    ]
    return b"\n".join(lines) + changes + rest


def _given(path: str, stage: str, deadline: float) -> tuple[str, bool]:
    """Return the name ``git diff`` is given for what was read of *path*, and if *path* is a link.

    The name is the plain *path* (:func:`_plain`) without the leading
    ``/``, under which the folder *stage* holds what was read: run in
    that folder, git writes the same diff, names included.  A long
    path has a short name there (:func:`_short`): one for which the
    longest of the ways git is given a copy (:func:`_staged`) takes
    half the length a path may have, or more.  A shorter one has room
    under *stage*, and git, which cuts each thing it says of a file
    at 4,096 bytes, says it of the copy with the name whole
    (:func:`_said`).  Neither is so for a short name where the path
    of *stage* is itself nearly as long as a path may be: a folder
    for temporary files that leaves a name no room.  Of a link what
    was read is what the link says (:func:`_entry`), as git compares
    links and never the file one leads to; the name of a link is not
    for git, which follows it to a folder or a pipe that was put
    where it leads.  Of any other file it is a copy (:func:`_stage`),
    and of one that the owner cannot read a file that cannot be read
    either (:func:`_shut`): git says of it what it says of the file.
    """
    name = path.lstrip(os.sep)
    longest = os.sep + os.path.join(stage, os.curdir, name)
    if len(os.fsencode(longest)) >= os.pathconf(stage, "PC_PATH_MAX") // 2:
        name = _short(path, stage)
    copy = os.path.join(stage, name)
    os.makedirs(os.path.dirname(copy), exist_ok=True)
    status, said = _entry(path)
    if stat.S_ISLNK(status.st_mode):
        with open(copy, "xb") as target:
            target.write(said)
        return name, True
    try:
        _stage(path, copy, deadline)
    except PermissionError:
        _shut(copy, status)
    return name, False


def _short(path: str, stage: str) -> str:
    """Return a name for what is read of the long *path* in the folder *stage*.

    The last name of the path, in a new folder of its own.  Git
    writes more of a name than its letters: quotes around one that
    holds a character it escapes (:func:`_quoted`), and a tab after
    one that holds a space.  The folder has a space and a quote in
    its name where the folders of *path* have either, so that git
    writes of this name all that it writes of the path, which then
    takes its place (:func:`_head_as_asked`).
    """
    folders, last = os.path.split(path)
    raw = os.fsencode(folders)
    marks = (" " if b" " in raw else "") + ('"' if _quoted(raw) != raw else "")
    return os.path.join(os.path.basename(tempfile.mkdtemp(prefix=marks, dir=stage)), last)


def _shut(copy: str, status: os.stat_result) -> None:
    """Make the new *copy* stand for a file of that *status* which the owner cannot read.

    As large as the file and to be executed if the file is, with
    nothing in it and no permission to read it: git tells by the size
    and the kind of two files whether it reads them, and where it
    does it says of this one what it says of the file.
    """
    with open(copy, "xb") as target:
        target.truncate(status.st_size)
        os.fchmod(target.fileno(), status.st_mode & stat.S_IXUSR)


def _by_name(path: str) -> bool:
    """Whether ``git diff`` may open the file *path* by its name, as it was asked about.

    On Windows, which runs no program of a guest.  Elsewhere where the
    name leads when git follows it as it leads now: no program of
    another user can write a folder around a place where the way
    turns, or around the file at its end (:func:`_route`,
    :func:`_others_write`).  The way turns at every link it follows,
    the file among them where it is one (git looks where a link leads,
    for a folder or a pipe there), and in every folder it climbs out
    of with ``..``.  A folder that only holds one that such a program
    can write is the owner's own to compare in, as the release does.
    Not where that cannot be told: there git is given what the daemon
    read of the file (:func:`_given`).
    """
    try:
        return os.name == "nt" or not any(_others_write(place) for place in _route(path))
    except Exception:  # the way, the record or the shares cannot be read: nothing is told
        return False


def _plain(path: str) -> str:
    """Return the path under which what the daemon read of the file *path* is compared.

    The path that was asked about, from the root and without ``.`` or
    a doubled ``/``, as the daemon's page asks: of that name git
    writes what it writes of the file's.  A path that climbs with
    ``..`` has no such name, since a folder of copies has none of the
    links that the climb began in: it is compared under the path it
    leads to, the last name in the real path of its folder.  No name
    made of either leads out of the folder of the copies.

    Raises:
        OSError: The daemon's own folder is gone.
    """
    folder, last = os.path.split(os.path.join(os.getcwd(), path))
    if os.pardir in folder.split(os.sep):
        folder = os.path.realpath(folder)
    return os.path.normpath(os.path.join(os.sep, folder.lstrip(os.sep), last))


@singularity.takes_over("multiuser.git_guard")
def _route(path: str) -> list[str]:
    """Return the real path of *path* after every place where the way to it turns.

    A way turns where it follows a link and where it climbs with
    ``..``: whoever can write such a place decides where the name
    leads by the time it is followed.  On a machine of one user nobody
    else does, and the real path is all there is to ask about.  Where
    a machine has guests, the private module walks the way as the
    guard of the daemon's git commands does.

    Raises:
        OSError: The daemon's own folder is gone.
    """
    return [os.path.realpath(path)]


def _others_write(place: str) -> bool:
    """Whether a program of another user can write the folder *place*, or one in or around it.

    One can where the folder is lent now (:func:`_lent_now`), and
    where it was lent once (:func:`once_lent`): a program that was
    started while a folder was lent goes on writing there.

    Args:
        place: The real path of a folder, or of a file: no folder lies
            in a file, so of a file the answer is about the folders
            around it alone, those that decide what its name leads to.

    Raises:
        OSError: The record of the folders once lent cannot be read.
        ValueError: That record is not a list of absolute paths.
        sqlite3.Error: The shares cannot be read.
    """
    here = Path(place)
    return _lent_now(place) or any(
        here.is_relative_to(lent) or Path(lent).is_relative_to(here) for lent in once_lent()
    )


def _saved_by_name(path: str) -> bool:
    """Whether the editor's save may write the file *path*, a real path, by its name.

    As the release writes it, where no program of another user can
    write a folder around the file (:func:`_others_write`) or no other
    user has a folder on the machine.  Not where that cannot be told:
    the save through the folder as it is opened (:func:`_pinned`) is
    right in every folder, and a record that cannot be read keeps no
    file from being saved.
    """
    try:
        return not (_others_write(path) and guest.others_below(os.sep))
    except Exception:  # the record or the shares cannot be read: nothing is told
        return False


@singularity.takes_over("multiuser.git_guard")
def _lent_now(folder: str) -> bool:
    """Whether somebody other than its user can write *folder*, or a folder in or around it, now.

    Nobody on a machine of one user.  Where a machine has guests, the
    private module answers by the rule that guards the daemon's git
    commands: a guest can write the guests' own folders, the folders
    lent to every guest and those shared with one to work in.

    Args:
        folder: The real path of a folder.

    Raises:
        sqlite3.Error: The shares cannot be read.
    """
    return False


@singularity.takes_over("multiuser.lent_folders")
def once_lent() -> list[str]:
    """Return the folders that somebody other than their user could once write: real paths.

    None on a machine of one user.  Where a machine has guests, the
    private module keeps the record: a folder is written down when it
    is granted to a guest, and stays until its user says that it is
    theirs alone again.

    Raises:
        OSError: The record is there and cannot be read.
        ValueError: The record is not a list of absolute paths.
    """
    return []


def _entry(path: str) -> tuple[os.stat_result, bytes]:
    """Return the status of *path*, a link not followed, and what *path* says where it is a link.

    Looked at in the folder of *path*, which is opened as a door opens
    what it shows the owner (:func:`kiss.core.guest.open_shown`), and
    to be searched only (``O_PATH`` on Linux, ``O_SEARCH`` on macOS):
    git asks no more of the folder of a file that it is given by name,
    so a folder that the owner may enter and not list is compared in as
    on a machine of one user. Where neither flag exists, the folder is read.

    Raises:
        OSError: The folder cannot be opened, or holds nothing by that name.
        kiss.core.guest.Refused: The folder is not shown to the owner.
    """
    folder, name = os.path.split(path)
    search = getattr(os, "O_PATH", getattr(os, "O_SEARCH", os.O_RDONLY))
    fd = guest.open_shown(folder, os.O_DIRECTORY | search)
    try:
        status = os.lstat(name, dir_fd=fd)
        link = stat.S_ISLNK(status.st_mode)
        return status, os.readlink(os.fsencode(name), dir_fd=fd) if link else b""
    finally:
        os.close(fd)


def _stage(path: str, copy: str, deadline: float) -> None:
    """Copy the file *path*, opened as a door opens what it shows the owner, to the new *copy*.

    As far as the file went when it was opened: one that a program
    appends to has no end, and what is no file by then (a pipe put in
    its place) has no size to read.  A file of any size, as git
    compares one, read by the time *deadline* (``time.monotonic``); a
    stretch of it that holds nothing but zero bytes is left out of the
    copy, a hole as it is in a file that was made large and never
    written.  The copy may be executed if the file may: git tells that
    of the two it compares.

    Raises:
        TimeoutError: The file was not read in time.
        OSError: The file cannot be opened or copied.
        kiss.core.guest.Refused: The file is not shown to the owner.
    """
    fd = guest.open_shown(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOCTTY)
    try:
        status = os.fstat(fd)
        # ``open`` refuses a folder that was put in the place of the file.
        with open(fd, "rb", closefd=False) as source, open(copy, "xb") as target:
            left = status.st_size
            while left and (data := source.read(min(left, _COPY_CHUNK))):
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{path} was not read in time")
                if data.count(0) == len(data):
                    target.seek(len(data), os.SEEK_CUR)
                else:
                    target.write(data)
                left -= len(data)
            target.truncate(status.st_size - left)
            os.fchmod(target.fileno(), 0o700 if status.st_mode & stat.S_IXUSR else 0o600)
    finally:
        os.close(fd)
