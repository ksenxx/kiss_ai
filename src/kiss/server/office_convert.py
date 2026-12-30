# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Legacy Microsoft Office files, converted to the formats KISS Office opens.

KISS Office reads ``.docx``, ``.xlsx`` and ``.pptx``.  A ``.doc``, ``.xls``
or ``.ppt`` file (and their templates) is converted first, by LibreOffice
run without a window on the daemon's machine.  The page sends the file
with ``officeConvert`` and is answered ``officeConverted``
(:func:`reply`).

What a conversion can reach.  LibreOffice cannot run inside the sandbox
of a guest's programs: it finds a second instance of itself through a
named socket in ``/tmp``, which that sandbox refuses.  A conversion is
therefore a trusted helper of the daemon (:func:`kiss.core.guest.helper`)
for whoever asked: the program and its arguments are the daemon's, and a
page chooses the bytes of the file and nothing else.  It runs as the
daemon's account in a folder of its own in the daemon's temporary
directory, where no guest's program can read or write, and is held to
that folder by how it is started, not by the kernel: its profile, its
home, its temporary files and what the ``XDG_`` variables name for an
account's settings, data and sockets are there, the file is read by the
one filter its ending names, and the whole process group is killed at
the time limit.  The folder is removed however the conversion ends.

What a file links to.  A legacy file can name a picture, a file that it
inserts, a cell of another workbook, a web service or a DDE link, and
nothing here keeps LibreOffice from reading those: the conversion relies
on LibreOffice not following the links of a file that it converts.  An
older LibreOffice does follow them.  Seen on Linux on 2026-12-29, of
files that link in those ways to files of the machine and to a web
server: 24.2.7.2 (Ubuntu's) fetched from the web server and put a
linked picture of the machine into its result; 26.2.7.3 (Ubuntu's)
fetched nothing and still asked the web server about a picture;
26.8.4.1 did neither, and in the system calls of its conversions no
linked file was opened and no socket to a network made (of the file a
Word file links to it asked whether it is there; the result was the
same with and without it).  So a launcher is asked for its version
first, and one older than 26.8, or that tells none, is given no file
(:func:`_version`; that and :func:`_run` say what is not noticed of a
launcher that is exchanged meanwhile).  From 26.8 on LibreOffice is
relied on to do as that build did.  Two things of this module bear on
that.  The profile is new, so it holds no setting of an earlier run
that lets a link be followed.  And the reader is forced, so an
OpenDocument text, whose links LibreOffice does follow where its
settings let it, fails under a legacy name.  The tests show of the
LibreOffice they run that the result holds nothing of a linked file and
that a web server is not asked; that a followed link would show there,
they show for the file a Word file inserts alone.  It is no wall: a
macro of a file is left to the settings LibreOffice comes with, and
nothing here holds against a fault in one of its readers.
"""

from __future__ import annotations

import base64
import glob
import os
import re
import shutil
import tempfile
import threading
from pathlib import Path

from kiss.core import guest, processes
from kiss.core.config import machine_home

#: The largest file a conversion takes, and the largest it gives back: what
#: a page can have been sent by the daemon (its ``_OPEN_BINARY_MAX_BYTES``).
MAX_BYTES = 24 * 1024 * 1024

#: Seconds LibreOffice may take over one file (seconds for a common file,
#: under a minute for one of hundreds of pages) before its group is killed.
TIMEOUT_SECONDS = 120.0

# LibreOffice processes at once, and the conversions that may wait for one
# of them: each holds its file in memory and a worker thread of the daemon.
_AT_ONCE = 2
_WAITING_MAX = 4

# What LibreOffice prints is read, for its version alone; more than this ends the run.
_OUTPUT_BYTES = 64 * 1024

# The oldest LibreOffice that is given a file, by its release line.  Seen on 2026-12-29:
# 24.2 fetched what a file links to and put a linked picture of the machine into its
# result, 26.2 still asked a web server about a linked picture, 26.8 did neither.
_OLDEST = (26, 8)

# Seconds a launcher may take to tell its version, where its conversion has more;
# LibreOffice takes a tenth of one.
_VERSION_SECONDS = 20.0

# What tells a program where its account keeps its files: LibreOffice gets the folder of
# its run for each.
_ACCOUNT = (
    "HOME", "TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR",
)

_WORD = ("docx", "MS Word 2007 XML")
_EXCEL = ("xlsx", "Calc MS Excel 2007 XML")
_POWERPOINT = ("pptx", "Impress MS PowerPoint 2007 XML")

# Ending of a legacy file -> (the filter LibreOffice must read it with, the
# new ending and the filter that writes it).  The read filter is forced: a
# file that is not what its ending says fails instead of being guessed at
# by every import filter LibreOffice has.
_LEGACY: dict[str, tuple[str, tuple[str, str]]] = {
    "doc": ("MS Word 97", _WORD),
    "dot": ("MS Word 97 Vorlage", _WORD),
    "xls": ("MS Excel 97", _EXCEL),
    "xlt": ("MS Excel 97 Vorlage/Template", _EXCEL),
    "ppt": ("MS PowerPoint 97", _POWERPOINT),
    "pps": ("MS PowerPoint 97 AutoPlay", _POWERPOINT),
    "pot": ("MS PowerPoint 97 Vorlage", _POWERPOINT),
}

_INVALID = "Only .doc, .dot, .xls, .xlt, .ppt, .pps and .pot files are converted."
_TOO_LARGE = "This file is too large to convert (the limit is 24 MiB)."
_FAILED = (
    "This file could not be converted: it may be damaged or of another kind than its name says."
)
_TOO_LONG = "Converting this file took too long."
_BUSY = "Too many files are being converted; try again in a moment."

_running = threading.BoundedSemaphore(_AT_ONCE)
_admitted = threading.BoundedSemaphore(_AT_ONCE + _WAITING_MAX)

# The release line that a launcher told, by what the file system shows of its file.
_versions: dict[tuple[int, int, int, int, int], tuple[int, int]] = {}


class ConvertError(Exception):
    """A conversion that did not give a file.

    Attributes:
        code: ``no_converter`` (the machine has no LibreOffice),
            ``old_converter`` (its LibreOffice is older than 26.8, or
            tells no version), ``too_large``, ``invalid`` (not a file
            this module converts) or ``failed``.
        text: A sentence for the user.
    """

    def __init__(self, code: str, text: str) -> None:
        super().__init__(text)
        self.code = code
        self.text = text


def find_soffice() -> str | None:
    """Return the absolute path of this machine's LibreOffice launcher; ``None`` when it has none.

    The environment variable ``KISS_SOFFICE`` names it when set, and
    nothing else is looked at then.  Otherwise it is ``soffice`` or
    ``libreoffice`` on the daemon's ``PATH``, else one installed under
    the machine's KISS home (``libreoffice/opt``), in ``/opt``, in
    ``/usr/lib``, in ``/Applications`` or in the program folders of
    Windows, in that order (of several versions in one place, the last
    by name).  Every place is the daemon's own: none is one a guest of
    the machine can write.  The path is absolute because LibreOffice is
    started in another folder than the daemon's.
    """
    named = os.environ.get("KISS_SOFFICE")
    if named:
        return os.path.abspath(named) if os.path.isfile(named) else None
    for program in ("soffice", "libreoffice"):
        if found := shutil.which(program):
            return os.path.abspath(found)
    patterns = [
        os.path.join(
            glob.escape(str(machine_home())), "libreoffice/opt/libreoffice*/program/soffice",
        ),
        "/opt/libreoffice*/program/soffice",
        "/usr/lib/libreoffice/program/soffice",
        "/Applications/LibreOffice.app/Contents/MacOS/soffice",
    ]
    for variable in ("ProgramFiles", "ProgramFiles(x86)"):
        if folder := os.environ.get(variable):
            patterns.append(
                os.path.join(glob.escape(folder), "LibreOffice", "program", "soffice.exe"),
            )
    for pattern in patterns:
        for path in sorted(glob.glob(pattern), reverse=True):
            if os.path.isfile(path):
                return os.path.abspath(path)
    return None


def convert(name: str, data: bytes, timeout: float = TIMEOUT_SECONDS) -> tuple[str, bytes]:
    """Convert the legacy office file *data*, named *name*, to the format KISS Office opens.

    ``doc`` and ``dot`` become ``docx``, ``xls`` and ``xlt`` become
    ``xlsx``, ``ppt``, ``pps`` and ``pot`` become ``pptx``, by the ending
    of *name* in any case.  *name* only says which kind the file is and
    how the new one is called: the file LibreOffice reads has a name of
    this module's.  Two conversions run at once; a few more wait their
    turn, at most *timeout* seconds.  LibreOffice is given the file only
    when it tells a version from 26.8 on, asked in the conversion's turn
    (:func:`_version`).

    Args:
        name: The file's name.
        data: The file's bytes, at most :data:`MAX_BYTES`.
        timeout: Seconds LibreOffice may take before its process group
            is killed.

    Returns:
        The new file's name (the stem of *name* with the new ending) and
        its bytes.

    Raises:
        ConvertError: ``invalid`` for a name with another ending,
            ``too_large`` for a file beyond :data:`MAX_BYTES` on either
            side, ``no_converter`` on a machine without LibreOffice,
            ``old_converter`` on one whose LibreOffice is older than 26.8
            or tells no version, and ``failed`` when LibreOffice could
            not read the file, took too long or could not be started,
            and when too many conversions wait.
    """
    stem, dot, ending = name.rpartition(".")
    legacy = _LEGACY.get(ending.lower()) if dot else None
    if legacy is None:
        raise ConvertError("invalid", _INVALID)
    _check_size(len(data))
    soffice = find_soffice()
    if soffice is None:
        raise ConvertError(
            "no_converter", f"Opening .{ending.lower()} files needs LibreOffice on this machine.",
        )
    if not _admitted.acquire(blocking=False):
        raise ConvertError("failed", _BUSY)
    try:
        if not _running.acquire(timeout=timeout):
            raise ConvertError("failed", _BUSY)
        try:
            return f"{stem}.{legacy[1][0]}", _run(
                soffice, f"input.{ending.lower()}", data, legacy, timeout,
            )
        except OSError as error:  # the folder could not be made or written, the program not started
            raise ConvertError("failed", _FAILED) from error
        finally:
            _running.release()
    finally:
        _admitted.release()


def _check_size(size: int) -> None:
    """Refuse a file of *size* bytes that is beyond :data:`MAX_BYTES`."""
    if size > MAX_BYTES:
        raise ConvertError("too_large", _TOO_LARGE)


def _launch(
    soffice: str, held: str, arguments: list[str], timeout: float,
) -> processes.CappedOutput:
    """Run the launcher *soffice* with *arguments* in the folder *held*; return how it ended.

    It runs as a helper of the daemon, for at most *timeout* seconds, and works in
    *held*: its profile, its home and its temporary files are there, and so is every
    folder the daemon's environment names for its account.  A LibreOffice that keeps
    settings in dconf (Ubuntu's) was seen to look for them in
    ``$XDG_CONFIG_HOME/dconf/user`` and to make ``$XDG_RUNTIME_DIR/dconf/user``, even
    when only asked for its version.
    """
    env = guest.helper_env()
    env.update(dict.fromkeys(_ACCOUNT, held))
    with guest.helper():
        return processes.run_capped(
            [soffice, f"-env:UserInstallation={(Path(held) / 'profile').as_uri()}", *arguments],
            limit=_OUTPUT_BYTES, timeout=timeout, cwd=held, env=env, merge_stderr=True,
        )


def _shown(soffice: str) -> tuple[int, int, int, int, int]:
    """Return what the file system shows of the launcher *soffice*.

    Which file it is, its size, and when it was last written and changed.
    """
    stat = os.stat(soffice)
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _version(soffice: str, timeout: float) -> tuple[int, int] | None:
    """Return the release line that the launcher *soffice* tells of itself, as ``(26, 8)``.

    ``None`` when it tells none: it is no LibreOffice, it ends with an error, its answer
    is cut, where it prints more than is read or at its time limit (the *timeout* of the
    conversion and :data:`_VERSION_SECONDS` at most), or its file is another after the
    answer than it was before (an update of LibreOffice came over it meanwhile).  It is
    asked with ``--version`` and started as a conversion is, in a folder of its own that
    is removed: what it tells is its installation's, whatever profile the daemon's home
    holds, and nothing is written into that home (so asked, LibreOffice 26.8 was seen to
    write nothing at all; asked without a folder of its own, it made ``.config`` in its
    home).

    A version that was read is kept for the launcher's file as the file system shows it
    (:func:`_shown`).  So a daemon asks once, however long it runs (conversions that come
    together before the first answer each ask), and again after an update of LibreOffice,
    also one that puts another file of the same size and time in its place; a LibreOffice
    that changes behind a launcher that does not (a script of the machine that starts it)
    is asked again by a new daemon only.  No version is kept that was not read: the next
    conversion asks again.

    The launcher is started by its path, so the two looks do not show which file answered.
    One that is exchanged for the time of the question alone and then put back as it was
    (a folder of its path renamed away and back) has the answer of the other kept for it,
    until its file changes or a new daemon asks.  That takes someone who can write one of
    the folders the launcher is in.

    For a launcher ``soffice.exe`` the question goes to ``soffice.com`` beside it, the
    launcher of the same LibreOffice for a command line: on Windows ``soffice.exe`` tells
    its version in a console window of its own and waits there for a key.  That is read in
    LibreOffice's source (``desktop/source/app/cmdlinehelp.cxx`` and
    ``desktop/win32/source/loader.cxx``, 6.3 and later), not seen on a Windows machine.

    Raises:
        OSError: The launcher is not there (any more), or could not be started.
    """
    kept = _shown(soffice)
    if kept not in _versions:
        asked, console = soffice, soffice[:-3] + "com"
        if soffice.lower().endswith(".exe") and os.path.isfile(console):
            asked = console
        with tempfile.TemporaryDirectory(
            prefix="kiss-office-version-", ignore_cleanup_errors=True,
        ) as held:
            done = _launch(asked, held, ["--version"], min(timeout, _VERSION_SECONDS))
        told = re.search(rb"^LibreOffice (\d{1,3})\.(\d{1,3})\.", done.stdout, re.MULTILINE)
        if (
            done.returncode != 0 or done.timed_out or done.truncated or told is None
            or _shown(soffice) != kept
        ):
            return None
        _versions[kept] = (int(told[1]), int(told[2]))
    return _versions[kept]


def _run(
    soffice: str, source: str, data: bytes, legacy: tuple[str, tuple[str, str]], timeout: float,
) -> bytes:
    """Have *soffice* convert *data* in a folder of its own as the file *source*; return the result.

    It is asked for its version first, here in the conversion's turn: one
    older than 26.8, or that tells none, is given no file (a launcher
    that is replaced after its file was last looked at for that, and
    before it is started with the file, is not asked again).  The folder
    holds the file, LibreOffice's profile, home and temporary files and
    the result, and is removed on every way out.  A run that ends without
    a file that has bytes failed, whatever its exit status: LibreOffice
    answers 0 for a file it could not load.
    """
    version = _version(soffice, timeout)
    if version is None or version < _OLDEST:
        has = (
            "the version of the one it has could not be read" if version is None
            else f"it has {version[0]}.{version[1]}"
        )
        raise ConvertError(
            "old_converter",
            f"Opening {Path(source).suffix} files needs LibreOffice {_OLDEST[0]}.{_OLDEST[1]}"
            f" or later on this machine; {has}.",
        )
    read_filter, (ending, write_filter) = legacy
    with tempfile.TemporaryDirectory(
        prefix="kiss-office-convert-", ignore_cleanup_errors=True,
    ) as held:
        folder = Path(held)
        (folder / source).write_bytes(data)
        arguments = [
            "--headless", "--norestore", "--nologo", "--nolockcheck",
            f"--infilter={read_filter}", "--convert-to", f"{ending}:{write_filter}",
            "--outdir", str(folder / "out"), str(folder / source),
        ]
        done = _launch(soffice, held, arguments, timeout)
        if done.timed_out:
            raise ConvertError("failed", _TOO_LONG)
        result = folder / "out" / f"{Path(source).stem}.{ending}"
        size = result.stat().st_size if result.is_file() else 0
        if not size:
            raise ConvertError("failed", _FAILED)
        _check_size(size)
        return result.read_bytes()


def reply(name: object, data: object) -> dict[str, str]:
    """Return the fields of the ``officeConverted`` event that answers an ``officeConvert``.

    Args:
        name: The command's ``name``: the file's name.
        data: The command's ``data``: the file's bytes in base64.

    Returns:
        ``name`` and ``data`` (base64) of the converted file, or ``error``
        (a sentence for the user) and ``code`` (see :class:`ConvertError`;
        ``invalid`` also for fields that are not a name and base64).
    """
    try:
        if not isinstance(name, str) or not isinstance(data, str):
            raise ConvertError("invalid", _INVALID)
        _check_size(len(data) // 4 * 3 - 2)  # the fewest bytes that many base64 characters hold
        try:
            raw = base64.b64decode(data, validate=True)
        except ValueError as error:
            raise ConvertError("invalid", "The file did not arrive whole.") from error
        new_name, converted = convert(name, raw)
    except ConvertError as error:
        return {"error": error.text, "code": error.code}
    return {"name": new_name, "data": base64.b64encode(converted).decode("ascii")}
