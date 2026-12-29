# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of ``machine_setup_tunnel``
(:mod:`kiss.agents.seas.machine.machine_setup_tunnel`).

The other machine is a real ``sshd`` (:mod:`kiss.tests.ssh_server`)
whose logins have a home of their own, and a real daemon that runs in
that home: the repository's test daemon
(:mod:`kiss.tests.remote_daemon`, which runs without a tunnel), or the
daemon as ``kiss-web`` builds it, with a tunnel, set up for a tunnel
server nobody listens at.

Not covered, because each needs somebody who signs in to a real tunnel
server in a browser: the sign-in link the tool returns, the wait for a
sign-in's approval, and everything after it (the mode ``kiss-relay`` is
picked, the daemon publishes its public address and the address answers
this machine or does not, or the mode is put back because no address
came).  A daemon with the login a test can leave in its home
(``kiss.tests.server.relay_login``) is no way round that: without its
tunnel server it brings up a real Cloudflare tunnel from the test, and
what the tool then tells depends on the network and on how far that
tunnel got.  A login that outlasts
:data:`~kiss.agents.seas.machine.machine_setup_tunnel.TUNNEL_SECONDS`
(eight minutes) is not covered either.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from kiss.agents.seas.machine.machine_setup_tunnel import machine_setup_tunnel
from kiss.agents.sorcar import local_endpoint
from kiss.agents.sorcar import machines as mach
from kiss.tests import ssh_server
from kiss.tests.conftest import find_free_port
from kiss.tests.ssh_server import SshServer, start_sshd

pytestmark = pytest.mark.skipif(not ssh_server.SSHD, reason="no sshd on this host")

NO_SERVER = "http://127.0.0.1:9"
"""A tunnel server's address at which nobody listens."""

TUNNEL_DAEMON = f"""\
from kiss.agents.sorcar import local_endpoint
from kiss.core.config import kiss_home
from kiss.core.user_config import save_config
from kiss.server.web_server import server_class
home = kiss_home()
save_config({{"remote_password": "pw", "kiss_relay_url": "{NO_SERVER}"}})
server_class()(
    host="127.0.0.1", port=%d, url_file=home / "remote-url.json",
    local_endpoint_file=home / local_endpoint.LOCAL_ENDPOINT_FILE, scheduler=False,
    use_tunnel=True,
).start()
"""
"""A daemon with a tunnel, as ``kiss-web`` starts it, whose tunnel server is :data:`NO_SERVER`.

Nobody is signed in to that server, so it runs no tunnel.  ``%d``: its port.
"""


class Box:
    """The other machine: its home (the logins' ``HOME`` and ``KISS_HOME``), ``sshd`` and daemon."""

    def __init__(self, home: Path, server: SshServer) -> None:
        self.home = home
        self.login = server.login
        self.config = home / "config.json"
        self.daemon: subprocess.Popen[bytes] | None = None

    def start(self, *arguments: str, python: str = sys.executable) -> None:
        """Start a daemon in the home, ``python arguments``; wait until its endpoint file names it.

        Without *arguments* it is the repository's test daemon, with
        the remote password ``pw`` and without a tunnel.
        """
        arguments = arguments or (
            "-m", "kiss.tests.remote_daemon", "--password", "pw", "--no-scheduler",
            "--seeded-file", str(self.home / "seeded.json"),
        )
        env = dict(os.environ, KISS_HOME=str(self.home), HOME=str(self.home))
        env["PYTHONPATH"] = os.pathsep.join(
            os.path.abspath(path)
            for path in os.environ.get("PYTHONPATH", "").split(os.pathsep) if path
        )
        # The machine has no tunnel client: a daemon runs the ``kiss-relay`` it finds on PATH.
        env["PATH"] = os.pathsep.join(
            folder for folder in os.get_exec_path() if not (Path(folder) / "kiss-relay").exists()
        )
        log = self.home / "daemon.log"
        with log.open("ab") as output:
            self.daemon = subprocess.Popen(
                [python, *arguments], env=env, cwd=self.home, stdout=output, stderr=output,
            )
        endpoint_file = self.home / local_endpoint.LOCAL_ENDPOINT_FILE
        deadline = time.monotonic() + 60
        while True:
            endpoint = local_endpoint.read_endpoint(endpoint_file)
            if endpoint is not None and endpoint.pid == self.daemon.pid:
                return
            assert self.daemon.poll() is None and time.monotonic() < deadline, log.read_text()
            time.sleep(0.1)

    def stop(self) -> None:
        """Kill the daemon, if one was started, and wait until it is gone."""
        if self.daemon is not None:
            self.daemon.kill()
            self.daemon.wait(timeout=20)


@pytest.fixture
def box(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Box]:
    """A machine that this machine can log in to; its daemon is killed after the test."""
    home = tmp_path / "box"
    home.mkdir()
    server = start_sshd(tmp_path / "sshd", home)
    monkeypatch.setenv(mach.SSH_CONFIG_ENV, str(server.config))
    machine = Box(home, server)
    yield machine
    machine.stop()
    server.stop()


def test_a_daemon_started_without_a_tunnel_says_so_and_no_daemon_is_said_too(box: Box) -> None:
    """What the daemon answers is told as it is, asked to turn the tunnel on or not."""
    box.start()
    before = box.config.read_text(encoding="utf-8")
    for rc in (".bashrc", ".zshenv"):  # a login shell that greets and has a last word
        (box.home / rc).write_text('echo Welcome.\ntrap "echo Goodbye." EXIT\n', encoding="utf-8")

    for confirm in (False, True):
        assert machine_setup_tunnel(box.login, confirm=confirm) == (
            f"Nothing was changed: the daemon of {box.login} (mode cloudflare, signed in as "
            "nobody) says: This server runs without a tunnel."
        )
    assert box.config.read_text(encoding="utf-8") == before

    box.stop()
    assert machine_setup_tunnel(box.login, confirm=True) == (
        f"Nothing done: no Sorcar daemon is running on {box.login}. Use machine_bootstrap_daemon "
        "first."
    )
    closed = f"nobody@127.0.0.1:{find_free_port()}"
    assert machine_setup_tunnel(closed).startswith(
        f"Nothing done: the daemon of {closed} could not be asked: ssh: connect to host 127.0.0.1"
    )
    assert machine_setup_tunnel("https://box:8787").startswith("Nothing done: ")
    assert machine_setup_tunnel(box.login, provider="github") == (
        "Nothing done: the sign-in provider is google or okta, not 'github'."
    )


def test_a_sign_in_is_started_where_nobody_is_signed_in_and_its_refusal_is_told(box: Box) -> None:
    """The daemon runs with a tunnel and its tunnel server is away: the sign-in says so."""
    box.start("-c", TUNNEL_DAEMON % find_free_port())
    refused = (
        f"Nothing was changed: nobody is signed in to the tunnel server of {box.login}, and a "
        f"sign-in could not be started: No tunnel client could be downloaded from {NO_SERVER}."
    )

    assert machine_setup_tunnel(box.login) == refused
    # Told to turn the tunnel on, it starts the sign-in again: none waits for its user.
    assert machine_setup_tunnel(box.login, confirm=True, provider="okta") == refused

    # A daemon whose remote password was cleared runs no tunnel: nobody is asked to sign in.
    settings = json.loads(box.config.read_text(encoding="utf-8"))
    box.config.write_text(json.dumps({**settings, "remote_password": ""}), encoding="utf-8")
    assert machine_setup_tunnel(box.login) == (
        f"Nothing was changed: the daemon of {box.login} has no remote password, and a daemon "
        "without one runs no tunnel. Its installer sets one, and so does the Settings page of "
        "that machine (Remote password)."
    )


def test_a_daemon_whose_python_its_command_line_does_not_tell_is_not_asked(
    box: Box, tmp_path: Path,
) -> None:
    """The daemon's Python is in a folder with a blank in its name: its first word is no program."""
    venv = tmp_path / "a venv"
    venv.symlink_to(sys.prefix, target_is_directory=True)
    box.start(python=str(venv / "bin" / Path(sys.executable).name))

    assert machine_setup_tunnel(box.login) == (
        f"Nothing done: the command line of the Sorcar daemon of {box.login} does not tell the "
        "Python that runs it, so its settings cannot be reached over ssh. Its tunnel is turned "
        "on in the Settings page of that machine."
    )
