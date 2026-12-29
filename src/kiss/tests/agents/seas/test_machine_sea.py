# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the bundled ``/machine`` agent
(:mod:`kiss.agents.seas.machine.machine_sea`).

The registry tools run against a real remote daemon in its own process
(:mod:`kiss.tests.remote_daemon`); the agent-level test drives a real
:class:`ChatSorcarAgent` ReAct loop against the scripted local
chat-completions server with the SEA's configuration, so the tool's
text really flows into the finish summary.

What ``machine_remove`` answers while another process holds the
registry for its whole timeout is tested beside the lock's other
waiter, in ``sorcar/test_machines_registry_sweep1030.py``: the wait
takes a minute, which the suite pays for once.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.seas.machine import machine_sea as sea
from kiss.agents.seas.machine.machine_sea import MachineSea
from kiss.agents.sorcar import machine_channel, sea_commands
from kiss.agents.sorcar import machines as mach
from kiss.server import machine_specs, users
from kiss.server.web_server import _get_local_ips
from kiss.tests.agents.seas.conftest import run_sea
from kiss.tests.agents.seas.sea_contract import (
    assert_worker_contract,
    system_message,
    tool_names,
    tool_results,
)
from kiss.tests.agents.sorcar.local_model_server import finish_body, tool_call_body
from kiss.tests.link_stand_in import stand_in
from kiss.tests.remote_daemon import RemoteDaemon, require_test_home, start_remote_daemon
from kiss.tests.server.conftest import sign_in
from kiss.tests.ssh_server import SSHD, SshServer, start_sshd

# Every test starts with no registered machine (conftest ``empty_machines``).
pytestmark = pytest.mark.usefixtures("empty_machines")

REMOTE_CORES = 3
"""The cores the remote daemon counts: its process is told so, this one is not."""


@pytest.fixture(scope="module")
def remote(tmp_path_factory: pytest.TempPathFactory) -> Iterator[RemoteDaemon]:
    daemon = start_remote_daemon(
        tmp_path_factory.mktemp("sea-remote"), password="pw",
        seed=[{"chat_id": "chat-1", "task": "remote work"}],
        env={"PYTHON_CPU_COUNT": str(REMOTE_CORES)},
    )
    yield daemon
    daemon.stop()


@pytest.fixture(scope="module")
def sshd(remote: RemoteDaemon, tmp_path_factory: pytest.TempPathFactory) -> Iterator[SshServer]:
    """An sshd whose logins see the remote daemon's home as ``KISS_HOME``."""
    if not SSHD:
        pytest.skip("no sshd on this host")
    server = start_sshd(tmp_path_factory.mktemp("sshd"), remote.home)
    env = pytest.MonkeyPatch()
    env.setenv(mach.SSH_CONFIG_ENV, str(server.config))
    yield server
    env.undo()
    server.stop()


def _key(daemon: RemoteDaemon) -> str:
    """The public key *daemon* signs its links with, read from its own home.

    The daemon makes its keys when the first machine dials it: there is
    nothing to read before a machine was added.
    """
    return machine_channel.encoded((daemon.home / "keys" / "machine.sig.pub").read_bytes())


def _own_line() -> str:
    """The line ``machine_list`` starts with: this machine's name, key fingerprint and specs."""
    return (
        f"This machine: {mach.local_machine_name()}  key {mach.own_fingerprint()}"
        f"  {machine_specs.specs_text(machine_specs.specs())}"
    )


def _remote_specs() -> dict[str, int]:
    """What the remote daemon says of itself: this host, with the cores its process counts."""
    return {**machine_specs.specs(), "cores": REMOTE_CORES}


def _reachable() -> str:
    """How ``machine_list`` ends the remote daemon's line."""
    return f"reachable  {machine_specs.specs_text(_remote_specs())}"


def _scripted_pong(
    fields: dict[str, Any], asked: list[dict[str, Any]], cmd: dict[str, Any],
) -> list[dict[str, Any]]:
    """A stand-in's script: note each command in *asked*, answer a ``pong`` with *fields*."""
    asked.append(cmd)
    return [{"type": "pong", "generation": cmd["generation"], **fields}]


OWN_TOOLS = {
    "machine_add", "machine_remove", "machine_list",
    "machine_bootstrap_ssh", "machine_bootstrap_daemon", "machine_setup_tunnel",
}
"""The tools the SEA adds: the registry's three and one per obstacle of an add over ssh."""


def test_sea_methods_follow_the_contract() -> None:
    """A worker whose one built-in tool asks the user, its own six tools, a $3 budget."""
    agent = MachineSea()
    assert_worker_contract(
        sea, agent, {"tool_profile": "user", "locked": ["tool_profile"], "max_budget": 3.0}
    )
    assert agent.system_prompt("ASSEMBLED") == sea.SYSTEM_PROMPT
    own_tools = [
        sea.machine_add, sea.machine_remove, sea.machine_list,
        sea.machine_bootstrap_ssh, sea.machine_bootstrap_daemon, sea.machine_setup_tunnel,
    ]
    assert agent.tools([]) == own_tools
    assert agent.tools([print]) == [print, *own_tools]
    assert "/machine add user@host" in agent.description()
    assert "/machine add <name> <https://url> <password>" in agent.description()
    assert "rename" not in agent.description()


def test_tools_add_list_and_remove_against_a_real_daemon(remote: RemoteDaemon) -> None:
    """The tools report what they did; a failed add stores nothing."""
    assert sea.machine_list() == f"{_own_line()}\nNo remote machine is registered."
    assert sea.machine_add("box", remote.url, "nope") == (
        f"Not registered: box ({remote.url}) rejected the password"
    )
    assert mach.load_machines() == []
    added = sea.machine_add("box", f"127.0.0.1:{remote.port}", "pw")
    fingerprint = mach.key_fingerprint(_key(remote))
    assert added == f"Added box: dialled at {remote.url}, key {fingerprint}."
    box = mach.Machine("box", remote.url, key=_key(remote))
    assert mach.load_machines() == [box]
    # The specs are the remote daemon's own, and a daemon tells them only when asked.
    listed = sea.machine_list()
    assert listed == f"{_own_line()}\nbox  {remote.url}  key {fingerprint}  {_reachable()}"
    assert re.search(
        rf"  reachable  {REMOTE_CORES} cores, [\d.]+ [KMGTP]iB RAM, [\d.]+ [KMGTP]iB disk$", listed,
    ), listed
    asker = {"user": users.owner_now(), "isOwner": True}
    assert mach.ping_machine(box, specs=True, asker=asker)["specs"] == _remote_specs()
    assert "specs" not in mach.ping_machine(box)
    assert mach.machine_status(box) == "reachable"
    # Neither an old command nor another add of the same daemon can change its name.
    with pytest.raises(sea_commands.SeaError, match="Registered machines cannot be renamed"):
        sea_commands.evaluate_sea([MachineSea()], "rename box lab")
    assert sea.machine_add("lab", remote.url, "pw") == (
        "Not registered: This machine is already registered as 'box'. "
        "Registered machines cannot be renamed."
    )
    assert mach.load_machines() == [box]
    assert mach.machine_status(box) == "reachable"
    assert sea.machine_remove("other") == "No machine named 'other' is registered."
    assert sea.machine_remove("box") == "Removed machine 'box'."
    assert mach.load_machines() == []


def test_tools_add_an_ssh_machine_without_a_password(
    remote: RemoteDaemon, sshd: SshServer,
) -> None:
    """``add user@host`` exchanges the machines' keys over SSH; the host names the machine."""
    added = sea.machine_add("", sshd.login)
    fingerprint = mach.key_fingerprint(_key(remote))
    assert added == f"Added 127.0.0.1: dialled at {remote.url}, key {fingerprint}."
    assert mach.load_machines() == [
        mach.Machine("127.0.0.1", remote.url, ssh=sshd.login, key=_key(remote)),
    ]
    assert sea.machine_list() == (
        f"{_own_line()}\n"
        f"127.0.0.1  ssh {sshd.login} ({remote.url})  key {fingerprint}  {_reachable()}"
    )
    rows = mach.fetch_history(mach.load_machines()[0], "", "", 10).rows
    assert [r["title"] for r in rows] == ["remote work"]
    mach.close_links()
    assert sea.machine_add("", f"nobody-x@127.0.0.1:{sshd.port}").startswith(
        f"Not registered: ssh nobody-x@127.0.0.1:{sshd.port} failed: "
    )
    assert sea.machine_remove("127.0.0.1") == "Removed machine '127.0.0.1'."
    assert mach.load_machines() == []


def test_a_machine_that_is_added_and_cannot_be_dialled_is_not_called_unregistered(
    remote: RemoteDaemon, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The daemon took the enrolment over ssh and listens where this machine cannot dial it.

    ``machine_add`` says that the machine is added, not that it is not
    registered; ``machine_remove`` says that the machine, which does
    not answer, could not be told.
    """
    addresses = sorted(_get_local_ips())
    if not SSHD or not addresses:
        pytest.skip("no sshd on this host, or no LAN address")
    server = start_sshd(tmp_path, remote.home, host=addresses[0])
    monkeypatch.setenv(mach.SSH_CONFIG_ENV, str(server.config))
    try:
        added = sea.machine_add("far", server.login)
        listed = sea.machine_list()
        tunnel = sea.machine_setup_tunnel(server.login)
        removed = sea.machine_remove("far")
    finally:
        server.stop()

    url = f"https://{addresses[0]}:{remote.port}"
    assert added.startswith(
        f"far is added, but its daemon answered the enrolment and cannot be dialled at {url} ("
    )
    # It is registered without an address: the list shows its login alone.
    assert f"\nfar  ssh {server.login}  key " in listed
    # The tool for that obstacle asks the daemon over the same login: this one has no tunnel.
    assert tunnel == (
        f"Nothing was changed: the daemon of {server.login} (mode cloudflare, signed in as "
        "nobody) says: This server runs without a tunnel."
    )
    assert re.fullmatch(
        r"Removed machine 'far' from this machine only\. It could not be told \(.+\), so it "
        r"still has this machine registered: remove this machine there as well\.",
        removed,
    ), removed


def test_list_reads_the_specs_a_daemon_answers_or_says_why_not(tmp_path: Path) -> None:
    """An older daemon tells no specs, a part a daemon could not read is left out."""
    fields: dict[str, Any] = {}
    asked: list[dict[str, Any]] = []
    server, machine, ca_file = stand_in(tmp_path, partial(_scripted_pong, fields, asked))
    machine.cert_file().parent.mkdir(parents=True, exist_ok=True)
    machine.cert_file().write_bytes(ca_file.read_bytes())
    mach.save_machines([machine])
    line = f"{_own_line()}\nstand-in  {machine.url}  key {machine.fingerprint()}  "
    try:
        # A daemon from before the question answers the ping it knows.
        assert sea.machine_list() == line + "reachable  specs unknown (its daemon is older)"
        # The question names who asks: the owner of this machine, which is signed in nowhere.
        assert [(cmd["type"], cmd["specs"], cmd["user"], cmd["isOwner"]) for cmd in asked] == [
            ("ping", True, "", True),
        ]
        # A question about the specs that names nobody is not sent.  The probe that reads
        # nothing of the answer is, and names nobody.
        with pytest.raises(ValueError, match="names the user who asks"):
            mach.ping_machine(machine, specs=True)
        assert len(asked) == 1
        mach.ping_machine(machine)
        assert [(cmd["specs"], "user" in cmd) for cmd in asked[1:]] == [(False, False)]
        # A daemon that took the question for somebody who is not its owner tells no specs.
        fields["user"] = "guest@example.org"
        assert sea.machine_list() == line + "reachable  specs untold (they are its owner's)"
        fields["specs"] = {"cores": 4, "ram": 0, "disk": 3 * 2**40}
        assert sea.machine_list() == line + "reachable  4 cores, 3 TiB disk"
        fields["specs"] = "not specs"
        assert sea.machine_list() == line + "reachable"
    finally:
        server.shutdown()
    # A daemon that is gone is listed with the reason, as before.  It is not dialled for a
    # question that names no user: the stamp of an owner alone is no asker.
    try:
        gone, reason = sea.machine_list(), mach.machine_status(machine)
        with pytest.raises(ValueError, match="names the user who asks"):
            mach.ping_machine(machine, specs=True, asker={"isOwner": True})
    finally:
        machine.cert_file().unlink()
    assert gone == line + reason and reason != "reachable", gone


def test_list_asks_each_machine_for_the_owner_of_this_one(tmp_path: Path) -> None:
    """A machine tells its specs to its own owner: one of another account refuses the question."""
    home = require_test_home()
    sign_in(home, email="me@example.org")
    sign_in(tmp_path, email="keeper@example.net")
    theirs = start_remote_daemon(tmp_path, password="pw", env={"KISS_SINGULARITY": "0"})
    try:
        sea.machine_add("theirs", theirs.url, "pw")
        listed = sea.machine_list()
    finally:
        theirs.stop()
        (home / "relay" / "credentials.json").unlink()
    assert listed.endswith(f"  theirs ({theirs.url}) refused: {users.OWNER_ONLY}"), listed


def test_agent_lists_the_machines_and_finishes_with_the_text(
    remote: RemoteDaemon, tmp_path: Path,
) -> None:
    """With the SEA's configuration the model gets finish, the question and the SEA's tools."""
    mach.add_and_introduce("box", remote.url, "pw")
    listed = (
        f"{_own_line()}\n"
        f"box  {remote.url}  key {mach.key_fingerprint(_key(remote))}  {_reachable()}"
    )
    expected = f"<p>{listed}</p>"
    script = [
        tool_call_body("machine_list", {}, prompt_tokens=300),
        finish_body(expected, prompt_tokens=400),
    ]
    run = sea_commands.evaluate_sea([MachineSea()], "list")
    assert run.tools_hook is not None and run.system_prompt_hook is not None
    parsed, agentic = run_sea(run, script, tmp_path, max_steps=4)
    assert parsed["success"] is True
    assert parsed["summary"] == expected

    assert len(agentic) == 2
    for request in agentic:
        names = tool_names(request)
        assert names == {"finish", "ask_user_question", *OWN_TOOLS}, names  # no ``talk``
        system = system_message(request)
        assert system.startswith(sea.SYSTEM_PROMPT)
    results = tool_results(agentic[1])
    assert len(results) == 1
    # The tool result is followed by the step/usage footer the agent appends.
    assert results[0].startswith(f"{listed}\n")


def test_agent_adds_an_ssh_machine_from_the_short_request(
    remote: RemoteDaemon, sshd: SshServer, tmp_path: Path,
) -> None:
    """``add user@host`` reaches ``machine_add`` with an empty name and no password."""
    expected = "<p>Added 127.0.0.1.</p>"
    script = [
        tool_call_body(
            "machine_add", {"name": "", "address": sshd.login, "password": ""},
            prompt_tokens=300,
        ),
        finish_body(expected, prompt_tokens=400),
    ]
    run = sea_commands.evaluate_sea([MachineSea()], f"add {sshd.login}")
    assert run.tools_hook is not None and run.system_prompt_hook is not None
    parsed, agentic = run_sea(run, script, tmp_path, max_steps=4)
    assert parsed["success"] is True and parsed["summary"] == expected
    assert mach.load_machines() == [
        mach.Machine("127.0.0.1", remote.url, ssh=sshd.login, key=_key(remote)),
    ]
    results = tool_results(agentic[1])
    assert results[0].startswith(
        f"Added 127.0.0.1: dialled at {remote.url}, "
        f"key {mach.key_fingerprint(_key(remote))}.\n"
    )
