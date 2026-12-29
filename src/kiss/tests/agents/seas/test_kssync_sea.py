# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of ``/kssync`` (:mod:`kiss.agents.seas.kssync.kssync_sea`).

The agent-level tests type ``/kssync`` into a tab of a real local daemon
(with the real ``box`` daemon registered as a machine, see
:class:`TwoDaemonsCase`) on the scripted model: ``/sync`` commits, merges
and pushes real git clones, here and on the machines,
``/sync_history_and_memory`` reports, and the reinstall tool sends a
customer's ssh login this machine's checkout, installs it there, and
reports that ``box`` has no ssh login. The machine check for a machine
that does not answer is tested in ``test_reregister.py``.

Not reached by any test: a round that lasts its whole hour (the stop at
the deadline is the stop of a call the user ends, which is tested), an
install that lasts its whole hour or loses its shell once the checkout is
found, and a payload that is not made or sent for want of a temporary
folder or of time (a machine without Bash finds no checkout to make one of).

The mode tests use the real installer in disposable checkouts, locally
and over loopback ssh. Without ``src/kiss`` it logs the selected mode
then refuses to install, before it would download dependencies, restart
a daemon or delete the customer's source. A payload is made of a checkout
that has ``src/kiss``, which the real installer would install: the
checkout of those tests has an installer that only records where and how
it was run (:func:`_app_checkout`). A complete installation and its
hour-long timeout require a disposable deployment machine.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.seas.install.install_sea import PRIVATE_REPO_URL
from kiss.agents.seas.kssync import checkout_sync
from kiss.agents.seas.kssync import kssync_sea as sea
from kiss.agents.seas.kssync.kssync_sea import KssyncSea
from kiss.agents.seas.kssync.reinstall import Install, at_once, find_install
from kiss.agents.seas.sync import sync_sea
from kiss.agents.seas.sync_history_and_memory.sync_history_and_memory_sea import NOT_A_DEV_INSTALL
from kiss.agents.sorcar.local_endpoint import LOCAL_ENDPOINT_FILE
from kiss.agents.sorcar.machines import SSH_CONFIG_ENV, Machine, load_machines, save_machines
from kiss.agents.sorcar.sea_commands import evaluate_sea
from kiss.core.config import DEV_INSTALL_MARK, machine_home
from kiss.core.tool_interrupt import USER_INTERRUPTED_MESSAGE
from kiss.core.utils import atomic_write_text
from kiss.tests.agents.seas.conftest import (
    commit,
    git,
    hermetic_git_env,
    remote_and_clones,
    set_test_identity,
)
from kiss.tests.agents.seas.sea_contract import (
    assert_worker_contract,
    tool_names,
    tool_result_text,
    tool_results,
)
from kiss.tests.agents.seas.test_sync_sea_machines import _user_text
from kiss.tests.conftest import posix_only
from kiss.tests.remote_daemon import RemoteDaemon, start_remote_daemon
from kiss.tests.server.parallel_agent_harness import restore_env
from kiss.tests.server.test_run_agent_machine import (
    TwoDaemonsCase,
    _call,
    _DelegatingModel,
    _finish,
)
from kiss.tests.ssh_server import SSHD, start_sshd

EVERY = "every registered machine"
"""The history step's task; the history tool filters out customer machines."""

INSTALLER = Path(__file__).parents[5] / "install.sh"
"""The real installer: without ``src/kiss`` beside it, it names its mode and stops."""

RECORD = (
    "mkdir -p \"$HOME/.kiss\"; lock=held; perl -e 'use Fcntl qw(:flock); "
    'open(my $f, ">>", "$ENV{HOME}/.kiss/.update.lock") or exit 1; '
    "exit(flock($f, LOCK_EX | LOCK_NB) ? 0 : 1)' && lock=free\n"
    'cd "${0%/*}" && echo "$PWD: $*: lock $lock, app $(cat src/kiss/__init__.py)" '
    '>> "$HOME/installs.txt"\necho installed\n'
)
"""The whole install of a checkout a payload is made of (:func:`_app_checkout`).

It records where the installer is, its arguments, whether somebody holds
the update lock (the installer of a payload runs under it) and the app it
would install.
"""

MEET = (
    '[ -d "{slots}" ] || exit 2; n=0; until mkdir "{slots}/$n" 2>/dev/null; do n=$((n+1)); done; '
    'i=0; until [ -d "{slots}/$((n^1))" ]; do i=$((i+1)); '
    '[ $i -gt 600 ] && {{ touch "{slots}/alone-$n"; exit 1; }}; sleep 0.1; done; echo met'
)
"""Shell that takes the next free slot of a folder and waits a minute for its pair's.

Slots pair up as 0 and 1, 2 and 3: two runs that overlap meet, and of two
runs one after the other the first waits alone and leaves ``alone-<slot>``.
"""


@pytest.fixture
def home(tmp_path: Path) -> Iterator[Path]:
    """Give git, the installer and the machine registry their own temporary home."""
    local = tmp_path / "local"
    state = local / ".kiss"
    state.mkdir(parents=True)
    with ExitStack() as cleanup:
        for name, value in {
            "HOME": local, "KISS_HOME": state, "KISS_DEV_INSTALL": "1",
            SSH_CONFIG_ENV: tmp_path / "sshd" / "ssh_config",
        }.items():
            cleanup.callback(restore_env, name, os.environ.get(name))
            os.environ[name] = str(value)
        yield local


@pytest.mark.parametrize("development", [False, True])
def test_sea_methods_follow_the_contract(home: Path, development: bool) -> None:
    """Only a dev machine can launch the history sub-task, even with a stale tool call."""
    if development:
        (machine_home() / DEV_INSTALL_MARK).touch()
    agent = KssyncSea()
    run = evaluate_sea([agent], "this machine only")
    prompt = run.system_prompt_hook("ASSEMBLED")
    assert prompt.index("`reregister_machines()`") < prompt.index("`sync_checkouts`")
    history = {"agent": "sync_history_and_memory", "task": EVERY}
    verdict = run.tool_call_hook("run_agent", history)
    assert verdict.allowed is development
    if development:
        assert f'run_agent(agent="sync_history_and_memory", task="{EVERY}")' in prompt
    else:
        assert NOT_A_DEV_INSTALL in prompt
        assert verdict.text == NOT_A_DEV_INSTALL
        assert 'run_agent(agent="sync_history_and_memory"' not in prompt
    # The sync step and the install are tools: the model starts neither as a sub-task.
    for refused in ({"agent": "sync"}, {"agent": "install"}, {**history, "machine": "client"}):
        assert not run.tool_call_hook("run_agent", refused).allowed
    assert not run.tool_call_hook("run_parallel", history).allowed
    assert run.tool_call_hook("sync_checkouts", {}).allowed
    assert run.tool_call_hook("reinstall_machines", {}).allowed
    assert [tool.__name__ for tool in agent.tools([print])] == [
        "print", "reregister_machines", "sync_checkouts", "reinstall_machines",
    ]
    assert agent.prompt("  this machine only ") == (
        f"{sea.PROMPT}\n\nMessage for /sync: this machine only"
    )
    assert agent.prompt("").endswith("\n\nMessage for /sync: (empty)")
    # Only the dev run needs a second sub-task. The time: two searches, four rounds on the
    # machines with /sync here after each, a payload made, an install and, on a dev run,
    # the history sync.
    assert_worker_contract(sea, agent, {
        "tool_profile": "agents", "locked": ["tool_profile"],
        "max_budget": 4.0 if development else 3.0,
        "timeout": 37320 if development else 33720,
    })
    assert "customer" in agent.description()
    # With a machine registered, it and this checkout may be synced in each of four rounds.
    save_machines([Machine("box", url="https://box.example")])
    assert agent.settings({})["max_budget"] == (18.0 if development else 17.0)


def _checkout(home: Path, where: str = "owner's checkout") -> Path:
    """Put the real installer in a private-origin git checkout without the source tree."""
    repo = home / where
    repo.mkdir(parents=True)
    git(repo, "init", "-q")
    git(repo, "remote", "add", "origin", PRIVATE_REPO_URL)
    shutil.copy2(INSTALLER, repo)
    return repo


def _app_checkout(repo: Path) -> Path:
    """Commit a tiny app in the checkout *repo*, which a payload can then be made of.

    The checkout's own ``scripts/customer-payload.sh`` makes the payload.
    ``scripts/installer-payload.sh`` lists it with the installer's own
    list of the app's files, so the installer here is that list followed
    by :data:`RECORD`. The tests and the papers are in the commit and in
    no payload; the private package is in a customer's.
    """
    real = INSTALLER.read_text()
    end = real.index("\n", real.index("# END: kiss-app-files")) + 1
    files = real[real.index("# BEGIN: kiss-app-files") : end]
    (repo / "install.sh").write_text(f"#!/bin/bash\n{files}{RECORD}")
    (repo / "install.sh").chmod(0o755)
    (repo / "scripts").mkdir()
    for script in ("customer-payload.sh", "installer-payload.sh"):
        shutil.copy2(INSTALLER.parent / "scripts" / script, repo / "scripts")
    set_test_identity(repo)
    commit(repo, "a tiny app", dict.fromkeys((
        "src/kiss/__init__.py", "src/kiss/core/_version.py", "src/kiss/retired.py",
        "src/kiss/tests/test_app.py", "papers/paper.txt", "singularity/__init__.py",
    ), ""))
    return repo


def _files(root: Path) -> list[str]:
    """The files under *root*, by relative path."""
    return sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file())


@pytest.mark.skipif(not SSHD, reason="no sshd on this host")
def test_a_customer_without_source_code_is_sent_this_checkout_and_installs_it(
    home: Path, tmp_path: Path,
) -> None:
    """One ssh session unpacks what an installer would carry and runs it under the update lock."""
    import fcntl  # here: Windows has none, and no sshd either

    customer, developer = tmp_path / "customer", tmp_path / "developer"
    payload = customer / ".kiss/kiss_pkg"
    payload.mkdir(parents=True)
    # What an install that failed left there: it is never run, and replaced whole.
    (payload / "install.sh").write_text('echo stale >> "$HOME/installs.txt"\n')
    (payload / "left behind").touch()
    (developer / ".kiss").mkdir(parents=True)
    (developer / ".kiss" / DEV_INSTALL_MARK).touch()
    none = f"FAILED: no clone of {PRIVATE_REPO_URL} with install.sh."
    with ExitStack() as cleanup:
        logins = []
        for owner in (customer, developer):
            server = start_sshd(tmp_path / "sshd", None, home=owner)
            cleanup.callback(server.stop)
            logins.append(server.login)
        save_machines([Machine("client", ssh=logins[0]), Machine("work", ssh=logins[1])])
        # A developer's machine without a checkout is sent nothing, whatever this machine has.
        client, work = f"client ({logins[0]})", f"work ({logins[1]}): {none}"

        # This machine has no checkout: nothing to install here, nothing to send.
        assert sea.reinstall_machines().split("\n\n") == [
            f"This machine: {none}",
            f"{client}: FAILED: a customer install keeps no source code, and this machine "
            f"has no clone of {PRIVATE_REPO_URL} to send it.",
            work,
        ]
        # A checkout without the script that makes a customer's payload (the real installer
        # alone, as a checkout from before the script): nothing is made up for it here.
        repo = _checkout(home, "kiss")
        report = sea.reinstall_machines()
        assert f"\n\n{client}: FAILED: no payload could be made of {repo}\n" in report, report
        assert "customer-payload.sh: No such file" in report, report
        assert report.endswith(f"\n\n{work}"), report
        assert _files(payload) == ["install.sh", "left behind"]

        _app_checkout(repo)
        (repo / "src/kiss/draft.py").touch()  # git does not track it: no payload has it
        head = git(repo, "log", "-1", "--format=%h")
        sent = f"{client}: ok (customer) in ~/.kiss/kiss_pkg, sent commit {head} of {repo}"
        assert sea.reinstall_machines().split("\n\n") == [
            f"This machine: ok (customer) in {repo}\ninstalled", f"{sent}\ninstalled", work,
        ]
        carried = [
            "install.sh", "scripts/customer-payload.sh", "scripts/installer-payload.sh",
            "singularity/__init__.py", "src/kiss/__init__.py", "src/kiss/core/_commit.txt",
            "src/kiss/core/_version.py", "src/kiss/retired.py",
        ]
        assert _files(payload) == carried
        assert (payload / "src/kiss/core/_commit.txt").read_text().strip() == head
        # The installer sent ran there, under the update lock; the one here needs no lock.
        ran = f"{payload}: --non-interactive: lock held, app \n"
        assert (customer / "installs.txt").read_text() == ran
        here = f"{repo}: --non-interactive: lock free, app \n"
        assert (home / "installs.txt").read_text() == here

        # The next payload replaces it whole, and holds the files as they are on disk.
        git(repo, "rm", "-q", "src/kiss/retired.py")
        git(repo, "commit", "-q", "-m", "retire a module")
        head = git(repo, "log", "-1", "--format=%h")
        (repo / "src/kiss/__init__.py").write_text("edited\n")
        sent = f"{client}: ok (customer) in ~/.kiss/kiss_pkg, sent commit {head} of {repo}"
        assert f"\n\n{sent}\ninstalled\n\n" in sea.reinstall_machines()
        carried.remove("src/kiss/retired.py")
        assert _files(payload) == carried
        ran += f"{payload}: --non-interactive: lock held, app edited\n"
        assert (customer / "installs.txt").read_text() == ran

        # An installer at work on the machine holds the update lock: nothing is replaced or run.
        with open(payload.parent / ".update.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            report = sea.reinstall_machines()
        refused = (
            f"{client}: FAILED: unpack and install exited 1 (customer) in ~/.kiss/kiss_pkg, "
            f"sent commit {head} of {repo}\nan install or update is running on the machine"
        )
        assert f"\n\n{refused}\n\n" in report, report
        assert _files(payload) == carried

        # A lock file that cannot be opened: the shell's complaint is the report, nothing more
        # (one line: bash names the file before "Is a directory", zsh after "is a directory").
        where = re.escape(f" (customer) in ~/.kiss/kiss_pkg, sent commit {head} of {repo}\n")
        failed = rf"\n\n{re.escape(client)}: FAILED: unpack and install exited \d+{where}"
        lock_file = payload.parent / ".update.lock"
        lock_file.unlink()
        lock_file.mkdir()
        report = sea.reinstall_machines()
        assert re.search(rf"{failed}.*s a directory.*\n\n", report), report
        assert _files(payload) == carried
        lock_file.rmdir()
        if os.geteuid():  # root replaces a payload in a folder nobody may write to
            # An old payload that cannot be replaced: no installer is left there, and none runs.
            lock_file.touch()
            payload.parent.chmod(0o555)
            try:
                report = sea.reinstall_machines()
            finally:
                payload.parent.chmod(0o755)
            assert re.search(rf"{failed}.*Permission denied\n\n", report), report
            assert _files(payload) == []
    assert (customer / "installs.txt").read_text() == ran


@pytest.mark.skipif(not SSHD, reason="no sshd on this host")
def test_the_checkout_says_what_a_customer_is_sent(home: Path, tmp_path: Path) -> None:
    """The payload is made by the script of the checkout sent, not by a rule loaded before it.

    ``/kssync`` runs in a daemon that loaded its code before the sync step
    brought the commits it installs. A commit that changes what a customer
    is sent changes ``scripts/customer-payload.sh``, and the payload of
    the very run that brought the commit is the one that script makes. On
    2026-12-27 the rule was a text of the install step itself: a daemon
    that had loaded the one without the private package sent two customers
    the commit that puts the package in their installs, without the package.
    """
    customer = tmp_path / "customer"
    (customer / ".kiss").mkdir(parents=True)
    repo = _app_checkout(_checkout(home, "kiss"))
    # The commit the sync brought sends a customer one more file.
    script = repo / "scripts/customer-payload.sh"
    staged = 'stage_payload "$PWD/payload"\n'
    assert script.read_text().count(staged) == 1
    script.write_text(script.read_text().replace(staged, f"{staged}echo new > payload/more.txt\n"))
    commit(repo, "send a customer one more file")
    head = git(repo, "log", "-1", "--format=%h")
    server = start_sshd(tmp_path / "sshd", None, home=customer)
    try:
        save_machines([Machine("client", ssh=server.login)])
        report = sea.reinstall_machines()
    finally:
        server.stop()
    sent = f"ok (customer) in ~/.kiss/kiss_pkg, sent commit {head} of {repo}"
    assert report.endswith(f"\n\nclient ({server.login}): {sent}\ninstalled"), report
    assert (customer / ".kiss/kiss_pkg/more.txt").read_text() == "new\n"


@pytest.mark.skipif(not SSHD, reason="no sshd on this host")
def test_every_install_runs_at_the_same_time(home: Path, tmp_path: Path) -> None:
    """The install here and the one over ssh each wait for the other to have started."""
    slots = tmp_path / "slots"
    slots.mkdir()
    remote = tmp_path / "remote"
    for owner in (home, remote):
        installer = _checkout(owner) / "install.sh"
        meet = MEET.format(slots=slots)
        installer.write_text(f'#!/bin/sh\n{meet}\necho "$HOME" > "{slots}/$n/home"\n')
        (owner / ".kiss").mkdir(exist_ok=True)
    server = start_sshd(tmp_path / "sshd", None, home=remote)
    try:
        save_machines([Machine("peer", ssh=server.login)])
        report = sea.reinstall_machines()
    finally:
        server.stop()
    assert report.count(": ok (customer) in ") == 2 and report.count("\nmet") == 2, report
    assert sorted(path.name for path in slots.iterdir()) == ["0", "1"]
    # One ran here, the other in the home of the ssh login.
    homes = {(slots / slot / "home").read_text().strip() for slot in "01"}
    assert homes == {str(home), str(remote)}


@posix_only("install.sh requires a POSIX shell")
@pytest.mark.parametrize("development", [False, True])
def test_reinstall_on_this_machine_with_no_remotes(home: Path, development: bool) -> None:
    """The local marker, not an inherited KISS_DEV_INSTALL, selects the command.

    The dev run keeps its clone as ``~/work/kiss`` in a folder the search
    cannot list, as on a developer's Mac: it is found by name all the same.
    """
    repo = _checkout(home, "work/kiss" if development else "owner's checkout")
    if development:
        (machine_home() / DEV_INSTALL_MARK).touch()
        repo.parent.chmod(0o300)
    try:
        report = sea.reinstall_machines()
    finally:
        repo.parent.chmod(0o755)
    assert f"in {repo}\n" in report and "src/kiss not found" in report, report
    log = (home / ".kiss/install.log").read_text()
    assert "Mode: non-interactive" in log
    assert ("Install: a developer's (--dev)" if development else "Install: a customer's") in log


@posix_only("on Windows Git Bash is also looked up outside PATH")
def test_no_local_bash(home: Path) -> None:
    """Never fall back to running an install in an unrelated shell environment."""
    path = os.environ.get("PATH")
    try:
        os.environ["PATH"] = str(home)
        report = sea.reinstall_machines()
    finally:
        restore_env("PATH", path)
    assert "This machine: FAILED" in report and "requires Bash" in report


@pytest.mark.skipif(not SSHD, reason="no sshd on this host")
def test_mixed_ssh_machines_use_their_own_daemon_home(home: Path, tmp_path: Path) -> None:
    """A customer here does not suppress a remote dev install or upgrade another customer.

    The customer's login writes a warning to stderr first, as a shell startup
    file can: the probe's answer must still be read past it.
    """
    dev, customer = tmp_path / "dev", tmp_path / "customer"
    _checkout(dev)
    _checkout(customer)
    brand = dev / ".brand"
    brand.mkdir()
    (brand / DEV_INSTALL_MARK).touch()
    (brand / LOCAL_ENDPOINT_FILE).write_text("https://127.0.0.1:4321/")
    (dev / ".kiss").mkdir()
    (customer / ".kiss").mkdir()
    (customer / ".bashrc").write_text("echo 'bash: warning: setlocale: LC_ALL' >&2\n")
    with ExitStack() as cleanup:
        first = start_sshd(tmp_path / "sshd", None, home=dev)
        cleanup.callback(first.stop)
        second = start_sshd(tmp_path / "sshd", None, home=customer)
        cleanup.callback(second.stop)
        save_machines([
            Machine("work", url="https://localhost:4321", ssh=first.login),
            Machine("client", ssh=second.login),
            Machine("url", url="https://localhost:6789"),
        ])
        report = sea.reinstall_machines()
    assert "no clone of" in report and "registered by URL" in report, report
    assert report.count("src/kiss not found") == 2, report
    work_log = (dev / ".kiss/install.log").read_text()
    assert "Install: a developer's (--dev)" in work_log and str(brand) in work_log
    assert "Install: a customer's" in (customer / ".kiss/install.log").read_text()


@pytest.mark.skipif(not SSHD, reason="no sshd on this host")
def test_bad_peer_cannot_block_the_other_reports(home: Path, tmp_path: Path) -> None:
    """An invalid port, unavailable login or ambiguous probe must not choose an install mode."""
    remote = tmp_path / "remote"
    _checkout(remote)
    invalid = remote / ".bad\nname"
    invalid.mkdir()
    (invalid / LOCAL_ENDPOINT_FILE).write_text("https://127.0.0.1:4321/")
    server = start_sshd(tmp_path / "sshd", None, home=remote)
    try:
        closed = start_sshd(tmp_path / "sshd", None, home=remote)
        closed.stop()
        save_machines([
            Machine("invalid", url="https://localhost:bad", ssh=server.login),
            Machine("offline", ssh=closed.login),
            Machine("ambiguous", url="https://localhost:4321", ssh=server.login),
        ])
        report = sea.reinstall_machines()
    finally:
        server.stop()
    assert "invalid (" in report and "offline (" in report and "ambiguous (" in report, report
    assert "checkout search" in report and "unexpected KISS home" in report, report
    assert not (remote / ".kiss/install.log").exists()


def _has_opened(daemon: RemoteDaemon, checkout: Path) -> None:
    """Record *checkout* as a folder *daemon* worked in: where its ``/sync`` finds the repository.

    Swapped in whole: the daemon reads the file on every lookup.
    """
    config = daemon.home / "config.json"
    data = json.loads(config.read_text()) if config.exists() else {}
    data["recent_work_dirs"] = [{"path": str(checkout), "ts": 1.0}]
    atomic_write_text(config, json.dumps(data))


def _machine_answer(*calls: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    """The one reply of a machine's ``/sync``: *calls* in order, then ``finish``."""
    done = ("finish", {"success": True, "summary_in_html": "<p>machine synced.</p>"})
    return {"pause": 0.0, "calls": [*calls, done]}


class KssyncCase(TwoDaemonsCase):
    """``/kssync`` typed on a developer's machine whose home is the test's folder.

    The sync step looks on this machine for the checkout a customer's
    machine is sent, and the install step for one to install from:
    neither may find the home of whoever runs the tests.
    """

    async def asyncSetUp(self) -> None:
        env = pytest.MonkeyPatch()
        self.addCleanup(env.undo)
        hermetic_git_env(env)
        await super().asyncSetUp()
        env.setenv("HOME", self.tmpdir)
        marker = machine_home() / DEV_INSTALL_MARK
        marker.touch(exist_ok=False)
        self.addCleanup(marker.unlink)

    async def _kssync(self, tab: str, message: str, work_dir: Path) -> list[dict[str, Any]]:
        """Type ``/kssync <message>`` into *tab*; the sub-tasks it opened under that tab."""
        prompt = f"/kssync {message}".strip()
        seen, _ = await self._delegate(tab, prompt=prompt, work_dir=str(work_dir))
        return [m for m in seen if m["type"] == "new_tab" and m.get("parent_tab_id") == tab]


class TestKssync(KssyncCase):
    """A developer's ``/kssync`` checks the machines, syncs, then reinstalls."""

    async def test_the_steps_run_in_order(self) -> None:
        mine, colleague = remote_and_clones(Path(self.tmpdir), "mine", "colleague")
        pushed = commit(colleague, "colleague", {"a.txt": "a\n"})
        git(colleague, "push", "-q", "origin", "main")
        (mine / "d.txt").write_text("left uncommitted here\n", encoding="utf-8")
        _DelegatingModel.script = [
            _call("reregister_machines"),
            _call("sync_checkouts", repo=str(mine), ref="origin/main", this_machine_only=True),
            _call("git_sync", repo=str(mine), ref="origin/main"),
            _finish("<p>sync: committed d.txt, merged and pushed.</p>"),
            _call("run_agent", agent="sync_history_and_memory", task=EVERY),
            _finish("<p>history and memory already in sync.</p>"),
            _call("reinstall_machines"),
            _finish("<p>/sync ok, /sync_history_and_memory ok, /install failed on box.</p>"),
        ]
        tab = "tab-kssync"
        prompt = f"/kssync {sync_sea.THIS_MACHINE_ONLY}"
        seen, child = await self._delegate(tab, prompt=prompt, work_dir=str(mine))
        self.assertTrue(child, f"no new_tab; the model saw {_DelegatingModel.tool_results}")
        result = next(m for m in seen if m["type"] == "result" and m.get("tabId") == tab)
        self.assertIn("/install failed on box", json.dumps(result))
        spawned = [m for m in seen if m["type"] == "new_tab" and m.get("parent_tab_id") == tab]
        self.assertEqual(len(spawned), 2, spawned)

        # /sync really ran here: d.txt committed on top of the colleague's commit, pushed.
        head = git(mine, "rev-parse", "HEAD")
        self.assertEqual(git(mine, "ls-remote", "origin", "refs/heads/main").split()[0], head)
        self.assertEqual(git(mine, "rev-parse", "HEAD^2"), pushed)
        self.assertEqual(git(mine, "status", "--porcelain"), "")

        requests = _DelegatingModel.requests
        self.assertEqual(len(requests), 8)
        first = requests[0]
        self.assertTrue(first["messages"][0]["content"].startswith(KssyncSea().system_prompt("")))
        self.assertIn(f"Message for /sync: {sync_sea.THIS_MACHINE_ONLY}", json.dumps(first))
        self.assertLessEqual(
            {"reregister_machines", "sync_checkouts", "run_agent", "finish"}, tool_names(first),
        )
        self.assertNotIn("Bash", tool_names(first))
        # The work dir the model is told to pass as ``repo`` is named in its system prompt.
        self.assertIn(str(mine), first["messages"][0]["content"])
        # Each sub-task is the SEA it names, with its own system prompt.
        self.assertTrue(requests[2]["messages"][0]["content"].startswith(sync_sea.SYSTEM_PROMPT))
        self.assertIn("reinstall_machines", tool_names(first))
        checked, *reports, installed = tool_results(requests[7])
        self.assertIn("box (no ssh): FAILED: registered by URL", installed)
        # The machine check ran first, in the daemon, and found the box answering.
        self.assertTrue(
            checked.startswith("Dialled 1 registered machine(s): 1 answered, 0 did not.\n"),
            checked,
        )
        self.assertEqual(len(reports), 2, reports)
        # "this machine only": no round on the box, and no machine to leave out of one.
        self.assertTrue(reports[0].startswith(f"{checkout_sync.HERE}\n"), reports[0])
        self.assertNotIn(checkout_sync.NOT_SYNCED, reports[0])
        for report, name, text in zip(
            reports,
            ("sync", "sync_history_and_memory"),
            ("committed d.txt", "already in sync"),
            strict=True,
        ):
            self.assertIn(f"ran: {name} ", report)
            self.assertIn(text, report)

    @pytest.mark.skipif(not SSHD, reason="no sshd on this host")
    async def test_a_customer_is_sent_the_latest_commit_and_installs_it(self) -> None:
        """The box syncs in both rounds; the customer's login is left out, then sent the app."""
        root = Path(self.tmpdir)
        # /kssync is typed in ~/kiss, the checkout this machine installs from: its origin
        # names the private repository, and git talks to the remote "local" instead.
        (kiss,) = remote_and_clones(root, "kiss")
        git(kiss, "remote", "rename", "origin", "local")
        git(kiss, "remote", "add", "origin", PRIVATE_REPO_URL)
        _app_checkout(kiss)
        git(kiss, "push", "-q", "local", "main")
        before = git(kiss, "log", "-1", "--format=%h")
        app = "left uncommitted here"
        (kiss / "src/kiss/__init__.py").write_text(f"{app}\n", encoding="utf-8")
        customer = root / "customer"
        (customer / ".kiss").mkdir(parents=True)
        self.addCleanup(restore_env, SSH_CONFIG_ENV, os.environ.get(SSH_CONFIG_ENV))
        os.environ[SSH_CONFIG_ENV] = str(root / "sshd" / "ssh_config")
        server = await asyncio.to_thread(start_sshd, root / "sshd", None, home=customer)
        self.addCleanup(server.stop)
        save_machines([*load_machines(), Machine("client", ssh=server.login)])
        _DelegatingModel.script = [
            _call("sync_checkouts", repo=str(kiss), ref="local/main", url=PRIVATE_REPO_URL),
            _finish("<p>box: up to date.</p>"),
            _call("git_sync", repo=str(kiss), ref="local/main"),
            _finish("<p>here: committed the app, merged and pushed.</p>"),
            _finish("<p>box: up to date again.</p>"),
            _call("reinstall_machines"),
            _finish("<p>/sync ok, client sent the latest commit, /install ok.</p>"),
        ]
        message = f"local/main of {PRIVATE_REPO_URL}"
        spawned = await self._kssync("tab-kssync-customer", message, kiss)
        # The box in round 1, this checkout, the box in round 2: the client never.
        self.assertEqual(len(spawned), 3, spawned)
        requests = _DelegatingModel.requests
        # (This checkout's /sync is told the chat so far above the same task.)
        task = f"{message} {sync_sea.THIS_MACHINE_ONLY}\n\n{sync_sea.ADD_TO_PROMPT}"
        for request in requests[1:5]:
            self.assertTrue(_user_text(request).endswith(task), _user_text(request))
        synced, installed = (tool_result_text(result) for result in tool_results(requests[6]))
        client = f"client ({server.login})"
        rounds, _, left_out = synced.partition(f"\n\n{checkout_sync.NOT_SYNCED}\n")
        # This checkout's "local" is not the repository the message names, so the remote was
        # not asked whether the box pushed in round 2: the report says so after that round.
        unchecked = checkout_sync.UNCHECKED.format(number=2, error="")
        rounds, _, why = rounds.partition(f"\n\n{unchecked}")
        self.assertTrue(why.startswith(f"{kiss} is a clone of "), synced)
        self.assertRegex(rounds, (
            r"(?s)\ARound 1, .*\nbox:\n  .*\n\nThis checkout:\n.*"
            r"\n\nRound 2, .*\nbox:\n  .*\Z"
        ))
        self.assertEqual(rounds.count("success: true"), 3, synced)
        self.assertNotIn("client", rounds)
        self.assertEqual(left_out, client)
        # The install step sends the client what this machine installs from: the commit
        # /sync made here of the app, which is the one it pushed.
        head = git(kiss, "log", "-1", "--format=%h")
        self.assertNotEqual(head, before)
        self.assertTrue(git(kiss, "ls-remote", "local", "refs/heads/main").startswith(head))
        payload = customer / ".kiss/kiss_pkg"
        self.assertEqual(installed, (
            f"This machine: ok (development) in {kiss}\ninstalled\n\n"
            "box (no ssh): FAILED: registered by URL, not as an ssh login; skipped.\n\n"
            f"{client}: ok (customer) in ~/.kiss/kiss_pkg, sent commit {head} of {kiss}\ninstalled"
        ))
        self.assertEqual((payload / "src/kiss/core/_commit.txt").read_text().strip(), head)
        # The client ran the installer it was sent as a customer's, under the update lock,
        # and this machine its checkout's as a developer's: the same app.
        ran = {home: (home / "installs.txt").read_text() for home in (customer, root)}
        self.assertEqual(ran, {
            customer: f"{payload}: --non-interactive: lock held, app {app}\n",
            root: f"{kiss}: --non-interactive --dev: lock free, app {app}\n",
        })

    async def test_machines_are_left_alone_when_the_work_dir_is_no_checkout(self) -> None:
        folder = Path(self.tmpdir) / "notes"
        folder.mkdir()
        _DelegatingModel.script = [
            _call("sync_checkouts", repo=str(folder), ref="origin/main"),
            _finish("<p>not a git checkout.</p>"),
            _finish("<p>/sync failed here, the machines were not synced.</p>"),
        ]
        spawned = await self._kssync("tab-kssync-no-checkout", "", folder)
        self.assertEqual(len(spawned), 1, spawned)
        (report,) = (tool_result_text(r) for r in tool_results(_DelegatingModel.requests[2]))
        why = (
            f"The registered machines were not synced: {folder} is not a git checkout with a "
            "remote 'origin'"
        )
        self.assertTrue(report.startswith(f"{why}\n\n{checkout_sync.HERE}\n"), report)
        self.assertIn("not a git checkout.", report)
        self.assertNotIn("Round ", report)

    async def test_a_machine_that_pushes_in_every_round_ends_the_sync_at_the_last_one(self) -> None:
        """The box has a commit of its own in each round: the fourth is the last one.

        Both checkouts are on a branch of their own, so the box pushes to that branch and
        never to the one that is merged. This checkout, which a customer's machine is
        sent, is synced after the last round once more.
        """
        mine, one = remote_and_clones(Path(self.tmpdir), "mine", "one")
        for clone in (mine, one):
            git(clone, "checkout", "-q", "-b", "feature")
        _has_opened(self.remote, one)
        origin_url = git(mine, "remote", "get-url", "origin")
        tick = f'echo tick >> "{one}/ticks.txt"'
        _DelegatingModel.by_task = {
            f"origin/main of {origin_url} {sync_sea.THIS_MACHINE_ONLY}": _machine_answer(
                ("Bash", {"command": tick, "description": "a change of the box's own"}),
                ("git_sync", {
                    "repo": os.environ["KISS_WORKDIR"], "ref": "origin/main", "url": origin_url,
                }),
            ),
        }
        here = [
            _call("git_sync", repo=str(mine), ref="origin/main"),
            _finish("<p>here: merged the box's commit.</p>"),
        ]
        _DelegatingModel.script = [
            _call("sync_checkouts", repo=str(mine), ref="origin/main"),
            *here * 4,
            _finish("<p>/sync: the box pushed in every round.</p>"),
        ]
        spawned = await self._kssync("tab-kssync-ticks", "", mine)
        # Four rounds on the box, each followed by this checkout.
        self.assertEqual(len(spawned), 8, spawned)
        self.assertEqual((mine / "ticks.txt").read_text(encoding="utf-8"), "tick\n" * 4)
        self.assertEqual(git(mine, "rev-parse", "HEAD"), git(one, "rev-parse", "HEAD"))
        (report,) = (tool_result_text(r) for r in tool_results(_DelegatingModel.requests[-1]))
        # The report says why each round after the second ran, and that the fourth is the last.
        main = git(mine, "rev-parse", "origin/main")
        said = [
            pushed.format(number=number, tips=(
                f"feature is now at {git(one, 'rev-parse', at)}, main is now at {main}"
            ))
            for number, at, pushed in (
                (2, "HEAD~2", checkout_sync.PUSHED),
                (3, "HEAD~1", checkout_sync.PUSHED),
                (4, "HEAD", checkout_sync.LAST_PUSHED),
            )
        ]
        for line in said:
            self.assertIn(f"\n\n{line}\n\n{checkout_sync.HERE}\n", report)
        self.assertEqual(report.count(f"{checkout_sync.HERE}\n"), 4, report)
        self.assertNotIn("Round 5", report)

    async def test_a_remote_that_stops_answering_ends_the_sync_with_that_round(self) -> None:
        """Whether round 2 pushed cannot be asked once the remote is gone: no round follows."""
        root = Path(self.tmpdir)
        mine, one = remote_and_clones(root, "mine", "one")
        _has_opened(self.remote, one)
        origin_url = git(mine, "remote", "get-url", "origin")
        over = root / "round-1-is-over"
        # The box's second /sync finds the remote gone.
        away = f'[ -e "{over}" ] && mv "{root}/origin.git" "{root}/gone.git"; touch "{over}"'
        _DelegatingModel.by_task = {
            f"origin/main of {origin_url} {sync_sea.THIS_MACHINE_ONLY}": _machine_answer(
                ("Bash", {"command": away, "description": "the remote goes away"}),
                ("git_sync", {
                    "repo": os.environ["KISS_WORKDIR"], "ref": "origin/main", "url": origin_url,
                }),
            ),
        }
        _DelegatingModel.script = [
            _call("sync_checkouts", repo=str(mine), ref="origin/main"),
            _call("git_sync", repo=str(mine), ref="origin/main"),
            _finish("<p>here: up to date.</p>"),
            _finish("<p>/sync: the remote stopped answering in round 2.</p>"),
        ]
        spawned = await self._kssync("tab-kssync-gone", "", mine)
        # Round 1, this checkout, round 2.
        self.assertEqual(len(spawned), 3, spawned)
        (report,) = (tool_result_text(r) for r in tool_results(_DelegatingModel.requests[-1]))
        unchecked = checkout_sync.UNCHECKED.format(number=2, error="")
        rounds, _, why = report.partition(f"\n\n{unchecked}")
        self.assertTrue(why.startswith("git ls-remote origin refs/heads/main failed:"), report)
        self.assertEqual(rounds.count(f"{checkout_sync.HERE}\n"), 1, report)
        self.assertIn("\n\nRound 2, ", rounds)

    async def _press_stop(self, held: Path, tab: str, tool: str) -> None:
        """Press the Stop of *tab*'s running *tool* call once the file *held* exists."""
        async with asyncio.timeout(300):
            while not held.exists():
                await asyncio.sleep(0.1)
        await self._send({"type": "interruptTool", "tabId": tab, "toolName": tool})

    async def test_a_stop_of_the_sync_step_stops_the_sync_on_the_machine(self) -> None:
        (mine,) = remote_and_clones(Path(self.tmpdir), "mine")
        origin_url = git(mine, "remote", "get-url", "origin")
        flags = Path(self.tmpdir) / "flags"
        flags.mkdir()
        hold = (
            f'touch "{flags}/held"; i=0; until [ -e "{flags}/go" ]; do i=$((i+1)); '
            f'[ $i -gt 2500 ] && exit 1; sleep 0.1; done; touch "{flags}/went"'
        )
        _DelegatingModel.by_task = {
            f"origin/main of {origin_url} {sync_sea.THIS_MACHINE_ONLY}": _machine_answer(
                ("Bash", {"command": hold, "description": "hold the sync of the box"}),
            ),
        }
        _DelegatingModel.script = [
            _call("sync_checkouts", repo=str(mine), ref="origin/main"),
            _finish("<p>/sync was stopped.</p>"),
        ]
        tab = "tab-kssync-stop"
        stop = asyncio.create_task(self._press_stop(flags / "held", tab, "sync_checkouts"))
        spawned = await self._kssync(tab, "", mine)
        await stop
        # The call ended in round 1: this checkout was not synced after it.
        self.assertEqual(len(spawned), 1, spawned)
        (result,) = tool_results(_DelegatingModel.requests[-1])
        self.assertIn(USER_INTERRUPTED_MESSAGE, result)
        # The box's /sync was stopped with the call: nothing waits for the go any more.
        (flags / "go").touch()
        await asyncio.sleep(1)
        self.assertFalse((flags / "went").exists(), "the box's /sync outlived the stopped call")


class TestKssyncOnTwoMachines(KssyncCase):
    """Each round of the sync step runs on both registered machines at the same time."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        config = {
            "custom_endpoint": f"http://127.0.0.1:{self.model_port}/v1", "custom_api_key": "k",
            "max_budget": 100,
        }
        self.second = await asyncio.to_thread(
            start_remote_daemon, Path(self.tmpdir) / "second-home", password="pw-second",
            config=config,
        )
        self.addCleanup(self.second.stop)
        await self._send({
            "type": "machineAction", "action": "add", "name": "box2",
            "address": self.second.url, "machinePassword": "pw-second",
        })
        added = await anext(
            m async for m in self._frames("the second add's answer")
            if m.get("type") == "machines" and m.get("action") == "add"
        )
        self.assertEqual(added["error"], "")

    async def test_both_rounds_run_on_the_two_machines_at_once(self) -> None:
        """Each machine's /sync waits for the other's before it commits, merges and pushes."""
        root = Path(self.tmpdir)
        clones = remote_and_clones(root, "mine", "one", "two")
        mine, one, two = clones
        for clone in clones:
            (clone / f"{clone.name}.txt").write_text("left uncommitted\n", encoding="utf-8")
        _has_opened(self.remote, one)
        _has_opened(self.second, two)
        origin_url = git(mine, "remote", "get-url", "origin")
        slots = root / "slots"
        slots.mkdir()
        machine_task = f"origin/main of {origin_url} {sync_sea.THIS_MACHINE_ONLY}"
        # Each box's daemon runs the sub-task in its own folder and finds its checkout from
        # the URL, so the two machines, asking in any order, get the same answer.
        box_work_dir = os.environ["KISS_WORKDIR"]
        _DelegatingModel.by_task = {machine_task: _machine_answer(
            ("Bash", {"command": MEET.format(slots=slots), "description": "meet the peer"}),
            ("git_sync", {"repo": box_work_dir, "ref": "origin/main", "url": origin_url}),
        )}
        _DelegatingModel.script = [
            _call("sync_checkouts", repo=str(mine), ref="origin/main"),
            _call("git_sync", repo=str(mine), ref="origin/main"),
            _finish("<p>here: committed mine.txt, merged and pushed.</p>"),
            _finish("<p>/sync ok on box, box2 and here.</p>"),
        ]
        spawned = await self._kssync("tab-kssync-two", "", mine)
        self.assertEqual(len(spawned), 5, spawned)
        # The two /sync of a round ran at once: each found the other's slot, none waited alone.
        self.assertEqual(sorted(path.name for path in slots.iterdir()), ["0", "1", "2", "3"])
        # The machines, this checkout, the machines again.
        requests = _DelegatingModel.requests
        asked = [_user_text(request) for request in requests]
        here = f"origin/main {sync_sea.THIS_MACHINE_ONLY}"
        self.assertEqual(
            ["box" if machine_task in text else "here" if here in text else "" for text in asked],
            ["", "box", "box", "here", "here", "box", "box", ""],
        )
        (report,) = (tool_result_text(result) for result in tool_results(requests[-1]))
        self.assertRegex(report, (
            r"(?s)\ARound 1, .*\nbox:\n  .*\nbox2:\n  .*\n\nThis checkout:\n.*"
            r"\n\nRound 2, .*\nbox:\n  .*\nbox2:\n  .*\Z"
        ))
        self.assertEqual(report.count("success: true"), 5, report)
        self.assertNotIn(checkout_sync.NOT_SYNCED, report)
        # Every checkout ends with what the others pushed, whichever machine pushed first.
        head = git(mine, "rev-parse", "HEAD")
        self.assertEqual(git(mine, "ls-remote", "origin", "refs/heads/main").split()[0], head)
        for clone in clones:
            self.assertEqual(git(clone, "rev-parse", "HEAD"), head, clone.name)
            self.assertEqual(git(clone, "status", "--porcelain"), "", clone.name)
            texts = sorted(path.name for path in clone.glob("*.txt"))
            self.assertEqual(texts, ["mine.txt", "one.txt", "two.txt"], clone.name)

    async def test_a_round_that_pushes_is_followed_by_this_checkout_and_another_round(self) -> None:
        """The box pushes its commit in round 2 only: this checkout and box2 take it in a third.

        On 2026-12-27 a machine whose daemon was being updated refused the /sync of round 1
        and pushed its commit in round 2, after this checkout and the other machines had been
        synced. All were installed without it, and so was each customer's machine, which is
        sent this checkout.
        """
        root = Path(self.tmpdir)
        clones = remote_and_clones(root, "mine", "one", "two")
        mine, one, two = clones
        _has_opened(self.remote, one)
        _has_opened(self.second, two)
        origin_url = git(mine, "remote", "get-url", "origin")
        over = root / "round-1-is-over"
        # The box's file appears once its first /sync is over; box2 never has one.
        late = (
            f'[ "$KISS_HOME" = "{self.second.home}" ] && exit 0; '
            f'[ -e "{over}" ] && echo late > "{one}/late.txt"; touch "{over}"'
        )
        _DelegatingModel.by_task = {
            f"origin/main of {origin_url} {sync_sea.THIS_MACHINE_ONLY}": _machine_answer(
                ("Bash", {"command": late, "description": "the box's late change"}),
                ("git_sync", {
                    "repo": os.environ["KISS_WORKDIR"], "ref": "origin/main", "url": origin_url,
                }),
            ),
        }
        here = [
            _call("git_sync", repo=str(mine), ref="origin/main"),
            _finish("<p>here: synced.</p>"),
        ]
        _DelegatingModel.script = [
            _call("sync_checkouts", repo=str(mine), ref="origin/main"),
            *here * 2,
            _finish("<p>/sync ok on box, box2 and here, in three rounds.</p>"),
        ]
        spawned = await self._kssync("tab-kssync-late", "", mine)
        # Round 1, this checkout, round 2, this checkout again, round 3.
        self.assertEqual(len(spawned), 8, spawned)
        head = git(one, "rev-parse", "HEAD")
        self.assertEqual(git(mine, "ls-remote", "origin", "refs/heads/main").split()[0], head)
        for clone in clones:
            self.assertEqual(git(clone, "rev-parse", "HEAD"), head, clone.name)
            self.assertEqual((clone / "late.txt").read_text(encoding="utf-8"), "late\n")
        (report,) = (tool_result_text(r) for r in tool_results(_DelegatingModel.requests[-1]))
        pushed = checkout_sync.PUSHED.format(number=2, tips=f"main is now at {head}")
        self.assertRegex(report, (
            r"(?s)\ARound 1, .*\n\nThis checkout:\n.*\n\nRound 2, .*\n\n"
            + re.escape(f"{pushed}\n\n{checkout_sync.HERE}\n")
            + r".*\n\nRound 3, .*\nbox:\n  .*\nbox2:\n  .*\Z"
        ))
        # Round 3 pushed nothing: it is the last one, and the report ends with it.
        self.assertNotIn("Round 4", report)
        self.assertNotIn("is not known", report)

    @pytest.mark.skipif(not SSHD, reason="no sshd on this host")
    async def test_a_sync_of_kiss_leaves_out_only_a_customer_without_a_clone(self) -> None:
        """A developer's machine and a customer's that has a clone stay in both rounds.

        The daemon of the customer's went silent: each round reports why its /sync did
        not start, and syncs the other machine and this checkout all the same.
        """
        root = Path(self.tmpdir)
        (kiss,) = remote_and_clones(root, "kiss")
        git(kiss, "remote", "rename", "origin", "local")
        git(kiss, "remote", "add", "origin", PRIVATE_REPO_URL)
        self.addCleanup(restore_env, SSH_CONFIG_ENV, os.environ.get(SSH_CONFIG_ENV))
        os.environ[SSH_CONFIG_ENV] = str(root / "sshd" / "ssh_config")
        logins = []
        for owner in ("developer", "owner", "customer"):
            (root / owner / ".kiss").mkdir(parents=True)
            server = await asyncio.to_thread(start_sshd, root / "sshd", None, home=root / owner)
            self.addCleanup(server.stop)
            logins.append(server.login)
        (root / "developer/.kiss" / DEV_INSTALL_MARK).touch()
        _checkout(root / "owner", "kiss")
        box, box2 = load_machines()
        save_machines([
            replace(box, ssh=logins[0]), replace(box2, ssh=logins[1]),
            Machine("client", ssh=logins[2]),
        ])
        # What the sync step's search finds on each: why the two boxes stay in the rounds.
        home = '"$HOME"/.kiss'
        self.assertEqual(await asyncio.to_thread(at_once, find_install, load_machines()), [
            Install(home, True, ""), Install(home, False, str(root / "owner/kiss")),
            Install(home, False, ""),
        ])
        await asyncio.to_thread(self.second.stop)
        message = f"local/main of {PRIVATE_REPO_URL}"
        _DelegatingModel.by_task = {f"{message} {sync_sea.THIS_MACHINE_ONLY}": _machine_answer()}
        _DelegatingModel.script = [
            _call("sync_checkouts", repo=str(kiss), ref="local/main", url=PRIVATE_REPO_URL),
            _finish("<p>/sync ok on box and here; box2 does not answer.</p>"),
        ]
        spawned = await self._kssync("tab-kssync-kept", message, kiss)
        # The box in round 1, this checkout, the box in round 2: box2 opened no tab.
        self.assertEqual(len(spawned), 3, spawned)
        (report,) = (tool_result_text(r) for r in tool_results(_DelegatingModel.requests[-1]))
        rounds, _, left_out = report.partition(f"\n\n{checkout_sync.NOT_SYNCED}\n")
        self.assertRegex(rounds, (
            r"(?s)\ARound 1, .*\nbox:\n  .*\nbox2:\n  .*\n\nThis checkout:\n.*"
            r"\n\nRound 2, .*\nbox:\n  .*\nbox2:\n  .*\Z"
        ))
        self.assertEqual(rounds.count("success: true"), 3, report)
        self.assertNotIn("client", rounds)
        self.assertEqual(left_out, f"client ({logins[2]})", report)
        # Each round says why box2 was not synced: a dial that the stopped daemon's port
        # refuses, or the ping that the registry watch started for the machines saved
        # above, if the stop cut its handshake short (the link answers with that failure
        # until its back-off is over).
        silent = (
            r"\nbox2:\n  Error: the sync agent task could not run: "
            r".* (?:is unreachable|did not complete the handshake): "
        )
        self.assertEqual(len(re.findall(silent, rounds)), 2, report)
