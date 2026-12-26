# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A machine's cores, RAM and disk size (:mod:`kiss.server.machine_specs`).

The numbers are compared with what the system's own tools print on
this host (``getconf``, ``/proc/meminfo``, ``lsblk``, ``df``).  That a
daemon tells them to the machine that asks, and how ``/machine list``
prints them, is tested with real daemons in
``agents/seas/test_machine_sea.py``.

Not reached here, and why:

- The memory of a Mac (``sysctl``) and of a Windows machine
  (``GlobalMemoryStatusEx``), and the disk of either (the size of the
  file system, which a memory file system stands for here): the suite
  runs on Linux.
- A memory read that fails: the kernel of every host answers it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from kiss.server import machine_specs

needs_tools = pytest.mark.skipif(
    sys.platform != "linux"
    or not all(shutil.which(tool) for tool in ("getconf", "findmnt", "lsblk", "df")),
    reason="compares with the tools of a Linux host",
)


def _tool(*command: str) -> str:
    """The output of a system tool, which has 30 seconds to end."""
    return subprocess.run(
        command, capture_output=True, text=True, check=True, timeout=30,
    ).stdout.strip()


def _on_a_device(path: str) -> bool | None:
    """Whether a block device holds *path*; ``None`` for a path this user cannot enter.

    A memory file system is on none, and neither is a btrfs volume,
    whose file system numbers its mounts itself.
    """
    return os.major(os.stat(path).st_dev) != 0 if os.access(path, os.X_OK) else None


@needs_tools
def test_cores_and_ram_are_the_ones_the_kernel_reports() -> None:
    specs = machine_specs.specs()
    assert list(specs) == ["cores", "ram", "disk"]
    # A process told its CPU count (as the remote daemon of the /machine tests) counts that;
    # ``-X cpu_count`` comes before ``PYTHON_CPU_COUNT``, which ``-E`` makes it ignore.
    env = {} if sys.flags.ignore_environment else os.environ
    told = str(sys._xoptions.get("cpu_count", env.get("PYTHON_CPU_COUNT", "default")))
    kernel = _tool("getconf", "_NPROCESSORS_ONLN")
    assert specs["cores"] == int(kernel if told == "default" else told)
    total = Path("/proc/meminfo").read_text(encoding="ascii").split()
    assert total[0] == "MemTotal:" and total[2] == "kB"
    assert specs["ram"] == int(total[1]) * 1024
    assert specs["disk"] == machine_specs.disk_bytes(os.sep) > 0


@needs_tools
def test_disk_size_is_the_one_lsblk_and_df_print(tmp_path: Path) -> None:
    """A partition reads as its whole disk, any other device or file system as its own size.

    One mount of each kind this host has: ``lsblk`` knows the disk of a
    mounted partition and the size of any other mounted device, ``df``
    the size of a memory file system.
    """
    listed: dict[str, list[dict[str, Any]]] = json.loads(
        _tool("lsblk", "-bJl", "-o", "NAME,TYPE,PKNAME,SIZE,MOUNTPOINT"),
    )
    devices = {device["name"]: device for device in listed["blockdevices"]}
    mounts: dict[str, tuple[str, int]] = {}
    for device in devices.values():
        kind = "partition" if device["type"] == "part" else "device"
        disk = devices[device["pkname"]] if kind == "partition" else device
        if _on_a_device(device["mountpoint"] or ""):
            mounts.setdefault(kind, (device["mountpoint"], int(disk["size"])))
    for target in _tool("findmnt", "-rno", "TARGET", "-t", "tmpfs").splitlines():
        if _on_a_device(target) is False:
            printed = _tool("df", "-B1", "--output=size", target).split()[-1]
            mounts["memory"] = (target, int(printed))
            break
    assert "memory" in mounts, mounts
    for target, size in mounts.values():
        assert machine_specs.disk_bytes(target) == size > 0, mounts
    assert machine_specs.disk_bytes(str(tmp_path / "gone")) == 0


@pytest.mark.parametrize(("specs", "text"), [
    # ksen-vm-80, as its own tools print it: 80 CPUs, 314Gi of memory, a 2T disk.
    ({"cores": 80, "ram": 338071396352, "disk": 2 * 2**40}, "80 cores, 314 GiB RAM, 2 TiB disk"),
    ({"cores": 1, "ram": 8 * 10**9, "disk": 500107862016}, "1 core, 7.4 GiB RAM, 465 GiB disk"),
    # Rounded down, in the largest unit that leaves 1 or more; a decimal only below 10.
    ({"ram": 10 * 2**30 - 1, "disk": 10 * 2**30}, "9.9 GiB RAM, 10 GiB disk"),
    ({"ram": 2**30 - 1, "disk": 1536}, "1023 MiB RAM, 1.5 KiB disk"),
    ({"ram": 1023, "disk": 2**63 - 1}, "1023 B RAM, 8191 PiB disk"),
    # A part a machine could not read is 0; what another machine sent may be anything.
    ({"cores": 4, "ram": 0, "disk": -5}, "4 cores"),
    ({"cores": True, "ram": 2.5e9, "disk": "big"}, ""),
    ({"cores": 2**63, "ram": 2**63}, ""),
    ({}, ""),
    (None, ""),
    (["cores", 8], ""),
])
def test_specs_read_as_one_line(specs: object, text: str) -> None:
    assert machine_specs.specs_text(specs) == text
