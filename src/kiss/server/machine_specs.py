# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A machine's cores, RAM and disk size, as its daemon tells a machine that asks.

``/machine list`` (:mod:`kiss.agents.seas.machine.machine_sea`) shows
what each registered machine is made of.  A daemon reads its own
numbers (:func:`specs`) and puts them in the ``pong`` of a ``ping``
that asks for them (``"specs": true``); the machine that asked prints
them (:func:`specs_text`).  A daemon older than the question answers
the ``ping`` it knows, without them.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = os.path.abspath(os.sep)
"""The root of the file system (on Windows, of the daemon's drive): its disk is the machine's."""

SECTOR_BYTES = 512
"""The unit of a block device's ``size`` in sysfs, whatever the device's own block size."""

UNITS = ("B", "KiB", "MiB", "GiB", "TiB", "PiB")
"""The units a size is printed in, each 1024 of the one before."""

TOO_LARGE = 2**63
"""No machine has this many cores or bytes: a number from here up is not a spec."""


class _MemoryStatus(ctypes.Structure):
    """The head of ``MEMORYSTATUSEX``, which Windows fills with the state of its memory."""

    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("rest", ctypes.c_uint64 * 6),
    ]


def _windows_ram_bytes() -> int:  # pragma: no cover — Windows only
    """Return the physical memory Windows reports (``GlobalMemoryStatusEx``), 0 when it refuses."""
    from kiss.server.windows_install import system_library

    status = _MemoryStatus(dwLength=ctypes.sizeof(_MemoryStatus))
    answered = system_library("kernel32").GlobalMemoryStatusEx(ctypes.byref(status))
    return int(status.ullTotalPhys) if answered else 0


def ram_bytes() -> int:
    """Return this machine's physical memory in bytes, 0 when it cannot be read.

    On Linux the memory the kernel manages, as ``free`` shows it: a
    little less than what is installed.  On macOS and Windows the
    physical memory the system reports.
    """
    try:
        if sys.platform == "win32":  # pragma: no cover — Windows only
            return _windows_ram_bytes()
        if sys.platform == "darwin":  # pragma: no cover — macOS only
            # Python on a Mac does not always know SC_PHYS_PAGES; sysctl prints the bytes.
            # It is given far less time than a machine waits for the pong the bytes go in.
            memsize = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "hw.memsize"],
                capture_output=True, text=True, check=True, timeout=2,
            )
            return int(memsize.stdout)
        return max(0, os.sysconf("SC_PHYS_PAGES")) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, subprocess.SubprocessError):  # pragma: no cover — kernels answer
        return 0


def disk_bytes(path: str) -> int:
    """Return the size in bytes of the disk that holds *path*, 0 when it cannot be read.

    On Linux the size of the block device, the bytes ``lsblk -b``
    prints for it: the device of *path* is looked up in
    ``/sys/dev/block`` and, when it is a partition, the device is its
    whole disk.  Where no block device holds the path (a memory or
    network file system, a container's overlay) and on other systems,
    the size of the file system.
    """
    try:
        if sys.platform == "linux":  # pragma: no branch — the suite runs on Linux
            number = os.stat(path).st_dev
            device = Path("/sys/dev/block") / f"{os.major(number)}:{os.minor(number)}"
            if (device / "partition").exists():
                device = device / ".."
            if (device / "size").exists():
                return int((device / "size").read_text(encoding="ascii")) * SECTOR_BYTES
        return shutil.disk_usage(path).total
    except (OSError, ValueError):
        return 0


def specs() -> dict[str, int]:
    """Return what this machine is made of: its ``cores``, ``ram`` and ``disk``.

    Returns:
        The logical CPUs (what ``nproc`` counts on a host that
        restricts nothing), the physical memory in bytes
        (:func:`ram_bytes`) and the size in bytes of the disk that
        holds the root of the file system (:func:`disk_bytes`).  A
        number that cannot be read is 0; nothing is raised.
    """
    return {"cores": os.cpu_count() or 0, "ram": ram_bytes(), "disk": disk_bytes(ROOT)}


def size_text(size: int) -> str:
    """Return *size* bytes in the largest unit that leaves 1 or more, rounded down.

    A whole number from 10 up and one decimal below (``314 GiB``,
    ``7.4 GiB``, ``2 TiB``).
    """
    unit = 0
    while unit < len(UNITS) - 1 and size >= 1024 ** (unit + 1):
        unit += 1
    whole, tenth = divmod(size * 10 // 1024**unit, 10)
    return f"{whole}.{tenth} {UNITS[unit]}" if whole < 10 and tenth else f"{whole} {UNITS[unit]}"


def specs_text(specs: object) -> str:
    """Return *specs*, the ``specs`` of a ``pong``, as ``80 cores, 314 GiB RAM, 2 TiB disk``.

    A part is left out unless it is a positive whole number a machine
    can have: a machine that could not read a part says 0, and what
    another machine sent is not trusted to be well formed.

    Returns:
        The parts that are known, separated by commas; empty when none is.
    """
    known = {
        name: number for name, number in (specs.items() if isinstance(specs, dict) else ())
        if type(number) is int and 0 < number < TOO_LARGE
    }
    parts = []
    if "cores" in known:
        parts.append(f"{known['cores']} core{'s' if known['cores'] > 1 else ''}")
    if "ram" in known:
        parts.append(f"{size_text(known['ram'])} RAM")
    if "disk" in known:
        parts.append(f"{size_text(known['disk'])} disk")
    return ", ".join(parts)
