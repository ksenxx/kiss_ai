# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The machine a forwarded command is for, kept per revision of ``machines.json``.

A command forwarded to a registered machine used to cost a read and a
parse of ``machines.json``.  The forwarder now keeps the machine it
found while the registry file stays the same
(``sidebar_panels._registered_machine``).  What reading the file every
time gave must still hold: a command is answered as the registry
stands when it is forwarded.

The machine is a ``kiss-web`` daemon in a process of its own
(:mod:`kiss.tests.remote_daemon`); this process holds the registry and
the link, as the daemon that forwards does.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from kiss.agents.sorcar import machines as mach
from kiss.server import sidebar_panels
from kiss.tests.remote_daemon import RemoteDaemon, start_remote_daemon

PASSWORD = "pw-box"


@pytest.fixture(autouse=True)
def _empty_registry() -> Iterator[None]:
    """Every test starts and ends with no registered machine and no link."""
    mach.save_machines([])
    yield
    mach.save_machines([])


@pytest.fixture(scope="module")
def remote(tmp_path_factory: pytest.TempPathFactory) -> Iterator[RemoteDaemon]:
    """A daemon that stands for the registered machine."""
    daemon = start_remote_daemon(tmp_path_factory.mktemp("remote-home"), password=PASSWORD)
    yield daemon
    daemon.stop()


def test_the_forwarder_reads_the_registry_again_when_it_changed(remote: RemoteDaemon) -> None:
    """The machine a forwarder found is kept per revision of ``machines.json``, never longer.

    A command for a machine that was removed, or registered again, is
    answered as the registry stands, and so is one after the file is
    gone.  A machine named by its host, and a name nobody has, are
    looked up each time: nothing is kept for them.
    """
    cmd = {"type": "getMachineLoad"}
    assert "no machine named 'box'" in sidebar_panels.machine_load_reply("box", cmd)["error"]
    box = mach.add_and_introduce("box", remote.url, PASSWORD).machine
    for _ in range(2):  # read, then kept
        assert sidebar_panels.machine_load_reply("box", cmd)["error"] == ""
        assert sidebar_panels._registered_machine("box") == box
    assert sidebar_panels._registered_machine("127.0.0.1") == box
    assert sidebar_panels._registered_machine("nobody") is None
    assert list(sidebar_panels._registered[1]) == ["box"]

    # Removed, and registered under another name: the old name is nobody's at once.
    mach.save_machines([])
    assert "no machine named 'box'" in sidebar_panels.machine_load_reply("box", cmd)["error"]
    mach.add_and_introduce("crate", remote.url, PASSWORD)
    assert "no machine named 'box'" in sidebar_panels.machine_load_reply("box", cmd)["error"]
    crate = sidebar_panels.machine_load_reply("crate", cmd)
    assert (crate["machine"], crate["error"]) == ("crate", "")
    assert list(sidebar_panels._registered[1]) == ["crate"]

    # No registry file: the machine that was kept is nobody's either.
    mach.save_machines([])
    mach.machines_file().unlink()
    assert sidebar_panels._registered_machine("crate") is None
    assert "no machine named 'crate'" in sidebar_panels.machine_load_reply("crate", cmd)["error"]
