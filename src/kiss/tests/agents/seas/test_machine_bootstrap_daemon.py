# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of ``machine_bootstrap_daemon``
(:mod:`kiss.agents.seas.machine.machine_bootstrap_daemon`).

The other machine is a real ``sshd`` (:mod:`kiss.tests.ssh_server`)
whose logins have a home of their own under the test's directory, as
``HOME`` and as ``KISS_HOME``.  An installed Sorcar is a ``kiss-web``
launcher where ``install.sh`` puts the app's
(``<home>/kiss/.venv/bin/kiss-web``) that runs the repository's real
daemon (:mod:`kiss.tests.remote_daemon`) in that home; such a login
reaches no systemd of the user (the test checks), so the tool starts
the launcher itself, as ``install.sh`` does there.

Not covered, because nothing here can produce it without a stand-in or
a change of the developer's own account: the install itself
(``confirm=True`` where no Sorcar is installed downloads the real
installer and about 1 GB), a start through systemd or launchd (the
unit and the LaunchAgent would be the developer's own), and a login
that outlasts its timeout while it starts or installs (two minutes and
more; ``_change``'s ``MachineError``).
"""

from __future__ import annotations

import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path

import pytest

from kiss.agents.seas.machine import machine_sea as sea
from kiss.agents.seas.machine.machine_bootstrap_daemon import (
    INSTALL_URL,
    LOG,
    UNIT,
    machine_bootstrap_daemon,
)
from kiss.agents.seas.machine.machine_remote import run_script
from kiss.agents.seas.machine.machine_sea import MachineSea
from kiss.agents.sorcar import local_endpoint, sea_commands
from kiss.agents.sorcar import machines as mach
from kiss.tests import ssh_server
from kiss.tests.agents.seas.conftest import run_sea
from kiss.tests.agents.seas.sea_contract import tool_names, tool_result_text, tool_results
from kiss.tests.agents.sorcar.local_model_server import finish_body, tool_call_body
from kiss.tests.conftest import find_free_port
from kiss.tests.ssh_server import SshServer, start_sshd

pytestmark = [
    pytest.mark.skipif(not ssh_server.SSHD, reason="no sshd on this host"),
    pytest.mark.usefixtures("empty_machines"),
]


class Box:
    """The other machine: its home (the logins' ``HOME`` and ``KISS_HOME``) and its ``sshd``."""

    def __init__(self, home: Path, server: SshServer) -> None:
        self.home = home
        self.login = server.login
        self.launcher = home / "kiss" / ".venv" / "bin" / "kiss-web"

    def install(self, port: int = 0) -> None:
        """Put the launcher of an installed app in the home: the real daemon, listening on *port*.

        The daemon gets this test session's ``KISS_*`` settings (no
        update check, a reboot command that restarts nothing) and its
        ``PYTHONPATH``; its home is the login's ``KISS_HOME``.
        """
        env = {
            name: value for name, value in os.environ.items()
            if name.startswith("KISS_") and name != "KISS_HOME"
        }
        env["PYTHONPATH"] = os.pathsep.join(
            os.path.abspath(path)
            for path in os.environ.get("PYTHONPATH", "").split(os.pathsep) if path
        )
        exports = " ".join(f"{name}={shlex.quote(value)}" for name, value in env.items())
        self.launcher.parent.mkdir(parents=True)
        self.launcher.write_text(
            f"#!/bin/sh\nexport {exports}\n"
            f"exec {shlex.quote(sys.executable)} -m kiss.tests.remote_daemon --password pw "
            f'--seeded-file "$KISS_HOME/seeded.json" --no-scheduler --port {port}\n',
            encoding="utf-8",
        )
        self.launcher.chmod(0o755)

    def daemon_pid(self) -> int | None:
        """The pid the home's endpoint file names; ``None`` without one."""
        endpoint = local_endpoint.read_endpoint(self.home / local_endpoint.LOCAL_ENDPOINT_FILE)
        return endpoint.pid if endpoint else None


@pytest.fixture
def box(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Box]:
    """A machine with an empty home that this machine can log in to; its daemon is killed after."""
    home = tmp_path / "box"
    home.mkdir()
    server = start_sshd(tmp_path / "sshd", home)
    monkeypatch.setenv(mach.SSH_CONFIG_ENV, str(server.config))
    machine = Box(home, server)
    yield machine
    pid = machine.daemon_pid()
    if pid is not None:
        with suppress(ProcessLookupError):  # the file of a daemon that is gone
            os.kill(pid, signal.SIGKILL)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and Path(f"/proc/{pid}").exists():
            time.sleep(0.05)
    server.stop()


def test_a_stopped_daemon_is_started_and_the_machine_can_then_be_added(box: Box) -> None:
    """The obstacle of 2026-12-26, for an installed Sorcar: looked at, started when told to."""
    box.install()
    # A unit whose systemd the login cannot reach: install.sh starts the launcher there.
    if run_script(box.login, "systemctl --user show-environment").returncode != 0:
        unit = box.home / ".config" / "systemd" / "user" / UNIT
        unit.parent.mkdir(parents=True)
        unit.write_text(f"[Service]\nExecStart={box.launcher}\n", encoding="utf-8")
    how = f"its launcher {box.launcher}, which no service manager runs there"
    refused = sea.machine_add("", box.login)
    assert refused.startswith(f"Not registered: no Sorcar daemon is running on {box.login}")
    # What a daemon that was killed leaves behind: its endpoint file, whose pid is another
    # program's by now.
    other = subprocess.Popen(["sleep", "300"])
    local_endpoint.write_endpoint(
        box.home / local_endpoint.LOCAL_ENDPOINT_FILE,
        local_endpoint.LocalEndpoint("ws://127.0.0.1:9/ws", "stale", None, other.pid),
    )
    try:
        looked = machine_bootstrap_daemon(box.login)

        assert looked == (
            f"Sorcar is installed on {box.login} and its daemon is not running; it is started "
            f"through {how}. Nothing was changed. Ask the user whether to start it; after a yes "
            "call this tool again with confirm=True."
        )
        assert box.daemon_pid() == other.pid

        started = machine_bootstrap_daemon(box.login, confirm=True)
    finally:
        other.kill()
        other.wait()

    pid = box.daemon_pid()
    running = f"Sorcar's daemon is running on {box.login} (pid {pid}, home {box.home})"
    assert started == f"Started through {how}. {running}. Call machine_add again."
    # The daemon outlives the login that started it, and a second start finds nothing to do.
    assert machine_bootstrap_daemon(box.login, confirm=True) == (
        f"{running}: there is nothing to install or start. Call machine_add again."
    )
    assert box.daemon_pid() == pid
    assert sea.machine_add("", box.login).startswith("Added 127.0.0.1: dialled at https://127.0.0.1:")
    mach.close_links()


class User:
    """The user of an agent's run: notes each question and says yes."""

    def __init__(self) -> None:
        self.questions: list[str] = []

    def __call__(self, question: str) -> str:
        self.questions.append(question)
        return "yes"


def test_the_agent_looks_asks_the_user_starts_the_daemon_and_adds_the_machine(
    box: Box, tmp_path: Path,
) -> None:
    """``/machine add user@host`` where the daemon is stopped: the SEA's tools, in its order."""
    box.install()
    add = {"name": "", "address": box.login, "password": ""}
    question = f"Start the Sorcar daemon of {box.login} through its launcher?"
    expected = "<p>Added 127.0.0.1.</p>"
    script = [
        tool_call_body("machine_add", add, prompt_tokens=300),
        tool_call_body("machine_bootstrap_daemon", {"address": box.login}, prompt_tokens=400),
        tool_call_body("ask_user_question", {"question": question}, prompt_tokens=500),
        tool_call_body(
            "machine_bootstrap_daemon", {"address": box.login, "confirm": True},
            prompt_tokens=600,
        ),
        tool_call_body("machine_add", add, prompt_tokens=700),
        finish_body(expected, prompt_tokens=800),
    ]
    user = User()
    run = sea_commands.evaluate_sea([MachineSea()], f"add {box.login}")

    parsed, agentic = run_sea(run, script, tmp_path, ask_user_question_callback=user)

    assert parsed["success"] is True and parsed["summary"] == expected
    assert user.questions == [question]
    assert "ask_user_question" in tool_names(agentic[0])
    assert "talk" not in tool_names(agentic[0])
    refused, looked, answer, started, added = map(tool_result_text, tool_results(agentic[-1]))
    assert refused.startswith(f"Not registered: no Sorcar daemon is running on {box.login}")
    assert looked.endswith("after a yes call this tool again with confirm=True.")
    assert answer == "yes"
    assert started.startswith("Started through its launcher ")
    assert started.endswith("Call machine_add again.")
    assert added.startswith("Added 127.0.0.1: dialled at https://127.0.0.1:")
    assert [machine.ssh for machine in mach.load_machines()] == [box.login]
    mach.close_links()


def test_a_daemon_that_does_not_come_up_is_reported_with_the_end_of_its_log(box: Box) -> None:
    """The real daemon cannot listen on a taken port; a home it cannot write leaves no log."""
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        box.install(port=taken.getsockname()[1])
        began = time.monotonic()

        failed = machine_bootstrap_daemon(box.login, confirm=True)

    assert time.monotonic() - began < 60  # the launcher is gone: the tool does not wait 90 s
    head, _, said = failed.partition("\n")
    assert head == (
        f"No Sorcar daemon is running on {box.login} after that (exit status 7). "
        "What the machine said last:"
    )
    lines = said.splitlines()
    assert lines[0] == f"No daemon came up. Its log {box.home}/{LOG} ends:"
    assert len(lines) <= 15
    assert "address already in use" in lines[-2].lower()  # the daemon's own last words
    assert box.daemon_pid() is None

    if os.geteuid() != 0:  # root writes where the mode forbids it
        (box.home / LOG).unlink()
        (box.home / "kiss-web-stdout.log").unlink()
        box.home.chmod(0o555)
        try:
            unwritable = machine_bootstrap_daemon(box.login, confirm=True)
        finally:
            box.home.chmod(0o755)
        assert f"No daemon came up, and it left no log ({LOG})." in unwritable
        assert "kiss-web-stdout.log" in unwritable  # the shell says what it could not create


def test_a_machine_without_sorcar_is_told_apart_and_nothing_is_installed_unasked(
    box: Box, tmp_path: Path,
) -> None:
    """Not installed, no downloader, no login: each is said, and the machine stays as it was."""
    looked = machine_bootstrap_daemon(box.login)

    assert looked == (
        f"Sorcar is not installed on {box.login}: no kiss-web service (kiss-web.service, "
        "com.kiss.web-server) and no kiss-web launcher in a Sorcar home. Nothing was changed. "
        f"Ask the user whether to install it with the public installer ({INSTALL_URL}; it "
        "downloads about 1 GB and takes several minutes); after a yes call this tool again "
        "with confirm=True."
    )
    assert list(box.home.iterdir()) == []

    # A login shell that greets and has a last word, and whose PATH has neither curl nor wget
    # (bash and zsh read these for ssh).
    tools = tmp_path / "tools"
    tools.mkdir()
    for tool in ("sh", "uname"):
        (tools / tool).symlink_to(f"/bin/{tool}")
    for rc in (".bashrc", ".zshenv"):
        (box.home / rc).write_text(
            'echo Welcome to the box.\ntrap "echo start=tomorrow" EXIT\n'
            f"PATH={shlex.quote(str(tools))}\n", encoding="utf-8",
        )
    if run_script(box.login, "command -v curl || command -v wget").returncode != 0:
        assert machine_bootstrap_daemon(box.login, confirm=True) == (
            f"Sorcar is not installed on {box.login}, and the machine has neither curl nor wget "
            "to fetch its installer with. Nothing was changed. Ask the user to install curl "
            "there, then call this tool again."
        )

    closed = f"nobody@127.0.0.1:{find_free_port()}"
    assert machine_bootstrap_daemon(closed).startswith(f"Nothing done: ssh {closed} failed: ")
    assert machine_bootstrap_daemon("https://box:8787").startswith("Nothing done: ")
