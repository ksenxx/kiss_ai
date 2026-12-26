# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of ``/kssync`` (:mod:`kiss.agents.seas.kssync.kssync_sea`).

The agent-level test types ``/kssync this machine only`` into a tab of a
real local daemon (with the real ``box`` daemon registered as a machine,
see :class:`TwoDaemonsCase`) on the scripted model: ``/sync`` commits,
merges and pushes a real git clone, ``/sync_history_and_memory`` reports,
and the reinstall tool reports that ``box`` has no ssh login. The machine
check for a machine that does not answer is tested in ``test_reregister.py``.

The mode tests use the real installer in disposable checkouts, locally
and over loopback ssh. Without ``src/kiss`` it logs the selected mode
then refuses to install, before it would download dependencies, restart
a daemon or delete the customer's source. A complete installation and
its hour-long timeout require a disposable deployment machine.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path

import pytest

from kiss.agents.seas.install.install_sea import PRIVATE_REPO_URL
from kiss.agents.seas.kssync import kssync_sea as sea
from kiss.agents.seas.kssync.kssync_sea import KssyncSea
from kiss.agents.seas.kssync.reregister import reregister_machines
from kiss.agents.seas.sync import sync_sea
from kiss.agents.seas.sync_history_and_memory.sync_history_and_memory_sea import NOT_A_DEV_INSTALL
from kiss.agents.sorcar.local_endpoint import LOCAL_ENDPOINT_FILE
from kiss.agents.sorcar.machines import SSH_CONFIG_ENV, Machine, save_machines
from kiss.agents.sorcar.sea_commands import evaluate_sea
from kiss.core.config import DEV_INSTALL_MARK, machine_home
from kiss.tests.agents.seas.conftest import commit, git, hermetic_git_env, remote_and_clones
from kiss.tests.agents.seas.sea_contract import assert_worker_contract, tool_names, tool_results
from kiss.tests.conftest import posix_only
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
    assert prompt.index("`reregister_machines()`") < prompt.index('`run_agent(agent="sync"')
    history = {"agent": "sync_history_and_memory", "task": EVERY}
    verdict = run.tool_call_hook("run_agent", history)
    assert verdict.allowed is development
    if development:
        assert f'run_agent(agent="sync_history_and_memory", task="{EVERY}")' in prompt
    else:
        assert NOT_A_DEV_INSTALL in prompt
        assert verdict.text == NOT_A_DEV_INSTALL
        assert 'run_agent(agent="sync_history_and_memory"' not in prompt
    assert run.tool_call_hook("run_agent", {"agent": "sync"}).allowed
    assert not run.tool_call_hook("run_agent", {**history, "machine": "client"}).allowed
    assert not run.tool_call_hook("run_parallel", history).allowed
    assert not run.tool_call_hook("run_agent", {"agent": "install"}).allowed
    assert run.tool_call_hook("reinstall_machines", {}).allowed
    assert agent.tools([print]) == [print, reregister_machines, sea.reinstall_machines]
    assert agent.prompt("  this machine only ") == (
        f"{sea.PROMPT}\n\nMessage for /sync: this machine only"
    )
    assert agent.prompt("").endswith("\n\nMessage for /sync: (empty)")
    # Only the dev run needs a second sub-task. Reinstall is a tool, not a model call.
    assert_worker_contract(sea, agent, {
        "tool_profile": "agents", "locked": ["tool_profile"],
        "max_budget": 4.0 if development else 3.0,
        "timeout": 11460 if development else 7860,
    })
    assert "customer" in agent.description()


def _checkout(home: Path, where: str = "owner's checkout") -> Path:
    """Put the real installer in a private-origin git checkout without the source tree."""
    repo = home / where
    repo.mkdir(parents=True)
    git(repo, "init", "-q")
    git(repo, "remote", "add", "origin", PRIVATE_REPO_URL)
    shutil.copy2(Path(__file__).parents[5] / "install.sh", repo)
    return repo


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


class TestKssync(TwoDaemonsCase):
    """A developer's ``/kssync`` checks the machines, syncs, then reinstalls."""

    async def asyncSetUp(self) -> None:
        env = pytest.MonkeyPatch()
        self.addCleanup(env.undo)
        hermetic_git_env(env)
        await super().asyncSetUp()

    async def test_the_steps_run_in_order(self) -> None:
        self.addCleanup(restore_env, "HOME", os.environ.get("HOME"))
        os.environ["HOME"] = self.tmpdir
        marker = machine_home() / DEV_INSTALL_MARK
        marker.touch(exist_ok=False)
        self.addCleanup(marker.unlink)
        mine, colleague = remote_and_clones(Path(self.tmpdir), "mine", "colleague")
        pushed = commit(colleague, "colleague", {"a.txt": "a\n"})
        git(colleague, "push", "-q", "origin", "main")
        (mine / "d.txt").write_text("left uncommitted here\n", encoding="utf-8")
        _DelegatingModel.script = [
            _call("reregister_machines"),
            _call("run_agent", agent="sync", task=sync_sea.THIS_MACHINE_ONLY),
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
        self.assertLessEqual({"reregister_machines", "run_agent", "finish"}, tool_names(first))
        self.assertNotIn("Bash", tool_names(first))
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
        for report, name, text in zip(
            reports,
            ("sync", "sync_history_and_memory"),
            ("committed d.txt", "already in sync"),
            strict=True,
        ):
            self.assertIn(f"ran: {name} ", report)
            self.assertIn(text, report)
