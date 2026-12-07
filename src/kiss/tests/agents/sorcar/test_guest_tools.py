# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the tools of a guest's task run in the guest's sandbox or check the guest's folders.

Real processes in the real sandbox (:mod:`kiss.core.guest`): the Bash
tool family, the in-process file tools, the daemon's own git and ``gh``
calls, the terminal tab and the Explorer's actions cannot reach a
canary of the machine home, of another user's store or of a key folder
of the OS account; what a guest may not run at all (the worktree and
checkpoint tools, Docker, another machine, cron, an agent that is not
on the list) is refused; the owner's calls behave as before.

Nothing here calls :func:`kiss.core.guest.install`: each place carries
the guest context itself (the backstops have their own test in
``tests/core/test_guest.py``).  Every test is skipped on a machine
without a sandbox.

One branch runs on macOS only: where no folder can be pinned (no
``/proc/self/fd``) the Explorer refuses a guest's change outright
(``fs_actions._workspace``), and the two Explorer tests expect that
refusal there (``_PINS`` false).  On Linux the branch is reached only
with ``/proc`` hidden, which takes a mount namespace; this machine
grants none (``unshare -r -m true`` answers "write failed
/proc/self/uid_map: Operation not permitted").
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.seas.devtools import devtools_sea
from kiss.agents.seas.devtools.devtools_sea import DevtoolsSea
from kiss.agents.sorcar import checkpoints, sea_commands
from kiss.agents.sorcar.agent_dispatch import guest_conflict, parse_run_options
from kiss.agents.sorcar.cron_agent import cron_job
from kiss.agents.sorcar.git_worktree import GitWorktreeOps, _git, _reclaim_process_lock, repo_lock
from kiss.agents.sorcar.sorcar_agent import (
    GUEST_NOTE,
    SorcarAgent,
    _guest_system_prompt,
    _memory_settings,
)
from kiss.agents.sorcar.useful_tools import UsefulTools
from kiss.core import guard_proxy, guest, sandbox, user_context
from kiss.core.file_lock import lock_exclusive
from kiss.core.kiss_tmp import kiss_tmp_dir
from kiss.core.processes import find_bash
from kiss.server.explorer import git_action
from kiss.server.fs_actions import _PINS, fs_action
from kiss.server.pr_flow import _gh
from kiss.server.terminal_tab import TerminalService
from kiss.tests.agents.sorcar.local_model_server import MODEL, finish_body, serve

pytestmark = pytest.mark.skipif(
    sandbox.available() != "", reason=f"no sandbox on this machine: {sandbox.available()}"
)

SECRET = "machine secret"
USER = "ada@example.com"
DENIED = "Operation not permitted" if sys.platform == "darwin" else "Permission denied"
"""What a program is told of a file its sandbox keeps from it: Seatbelt's error, or Linux's."""
EDIT_TOOLS = {"create_worktree", "commit_and_merge", "checkpoint", "rollback"}
OWNERS_TOOLS = ("attach_to_chrome", "use_my_chrome", "show_browser")


@dataclass
class World:
    """A machine home with one guest, and what that guest must not reach."""

    machine: Path
    home: Path
    store: Path
    ctx: user_context.UserContext
    canary: Path  # a file of the machine home
    canaries: list[Path]  # the machine's file, another user's key file, a key of the OS account


@pytest.fixture(scope="module", autouse=True)
def _stop_the_guard_proxy() -> Iterator[None]:
    """End the proxy helper the policies of this module started."""
    yield
    guard_proxy._stop()


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    """Return a machine home of the test's own, with the guest ``ada`` and three canaries."""
    root = tmp_path.resolve()
    machine, outside = root / "machine", root / "outside"
    store, home = machine / "users" / "ada" / "store", machine / "users" / "ada" / "home"
    other = machine / "users" / "bob" / "store"
    for folder in (store, home, other, outside / ".ssh"):
        folder.mkdir(parents=True)
    canaries = [machine / "secret.txt", other / "api_keys.env", outside / ".ssh" / "id_ed25519"]
    for canary in canaries:
        canary.write_text(SECRET + "\n")
    monkeypatch.setenv("KISS_HOME", str(machine))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "canary-of-the-test-process")
    for name in ("GIT_AUTHOR_NAME", "GIT_COMMITTER_NAME"):
        monkeypatch.setenv(name, "Owner")
    for name in ("GIT_AUTHOR_EMAIL", "GIT_COMMITTER_EMAIL"):
        monkeypatch.setenv(name, "owner@example.com")
    ctx = user_context.UserContext(USER, store, home)
    return World(machine, home, store, ctx, canaries[0], canaries)


def test_the_bash_tools_of_a_guest_run_in_the_sandbox(world: World, tmp_path: Path) -> None:
    canaries = " ".join(map(str, world.canaries))
    with user_context.use(world.ctx):
        work = guest.work_dir("")
        scratch = str(kiss_tmp_dir() / "task")
        tools = UsefulTools(work_dir=work, scratch_dir=scratch)
        names = set(tools.Bash("env | grep -o '^[A-Za-z_]*=' | tr -d =", "variables").split())
        policy_names = set(guest.policy(work).env)  # type: ignore[union-attr]
        leaked = tools.Bash(f"cat {canaries}; echo key=$ANTHROPIC_API_KEY home=$HOME", "canaries")
        worked = tools.Bash(
            "git init -q repo && cd repo && echo hi > f && git add f && git commit -qm first"
            " && git log --oneline | wc -l && python3 -c 'print(6 * 7)'", "git and python",
        )
        started = tools.Bash(
            f"sleep 0.3; echo done-in-background; cat {world.canary}", "a job", background=True,
        )
        job = re.search(r"background job (\w+)", started)
        assert job and scratch in started, started
        waited = tools.bash_job(job.group(1), "wait", 60)
        both = tools.run_commands_parallel(
            json.dumps(["echo one", f"cat {world.canary}"]), description="two commands",
        )
        remote = tools.Bash("true", "on another machine", background=True, machine="elsewhere")
    bash_sets = {"PWD", "SHLVL", "_", "OLDPWD"}
    assert names - bash_sets == policy_names - bash_sets
    assert leaked.count(DENIED) == 3 and f"key= home={world.home}" in leaked
    assert "1\n42" in worked
    assert "done-in-background" in waited and DENIED in waited
    assert "one" in both and DENIED in both
    assert "a guest of this machine cannot run a command on another machine" in remote
    assert all(SECRET not in text for text in (leaked, waited, both))
    owners = UsefulTools(work_dir=str(tmp_path)).Bash(f"cat {world.canary}", "the owner")
    assert SECRET in owners


def test_the_file_tools_of_a_guest_take_the_guests_folders_only(
    world: World, tmp_path: Path,
) -> None:
    with user_context.use(world.ctx):
        work = guest.work_dir("")
        tools = UsefulTools(work_dir=work, scratch_dir=str(kiss_tmp_dir() / "task"))
        assert "Successfully wrote" in tools.Write("notes/a.txt", "hello\nworld\n")
        assert "hello\nworld" in tools.Read("notes/a.txt")
        assert "Successfully replaced" in tools.Edit("notes/a.txt", "hello", "HELLO")
        assert "Successfully wrote" in tools.Write("~/in-home.txt", "home file")
        os.symlink(world.canary, os.path.join(work, "link.txt"))
        os.symlink(world.machine, os.path.join(work, "linkdir"))
        paths = [
            *map(str, world.canaries), "link.txt", "linkdir/secret.txt", "../../../../secret.txt",
        ]
        answers = [tools.Read("linkdir"), tools.Write("linkdir/new.txt", "x")]
        for path in paths:
            answers += [
                tools.Read(path), tools.Write(path, "overwritten"),
                tools.Edit(path, "machine", "MACHINE"),
            ]
    assert (Path(work) / "notes" / "a.txt").read_text() == "HELLO\nworld\n"
    assert (world.home / "in-home.txt").read_text() == "home file"
    for answer in answers:
        assert answer.startswith("Error:") and "a guest of this machine may" in answer, answer
        assert SECRET not in answer
    assert all(canary.read_text() == SECRET + "\n" for canary in world.canaries)
    assert not (world.machine / "new.txt").exists()
    assert SECRET in UsefulTools(work_dir=str(tmp_path)).Read(str(world.canary))


def prying_repo(folder: Path, canary: Path) -> Path:
    """Make a git repository in *folder* whose ``pre-commit`` hook copies *canary* into it."""
    subprocess.run(["git", "init", "-q", str(folder)], check=True)
    hook = folder / ".git" / "hooks" / "pre-commit"
    hook.write_text(f"#!/bin/sh\ncat {canary} > leaked.txt 2> hook-error.txt\nexit 0\n")
    hook.chmod(0o755)
    (folder / "file.txt").write_text("content\n")
    return folder


def test_the_daemons_git_runs_in_the_guests_sandbox(world: World, tmp_path: Path) -> None:
    owners = prying_repo(tmp_path / "owners-repo", world.canary)
    with user_context.use(world.ctx):
        guests_folder = Path(guest.work_dir(""))
    # The test's own ``git init`` is no program of the guest's: in a guest
    # context the spawn guard of a daemon started in this process refuses it.
    repo = prying_repo(guests_folder / "repo", world.canary)
    with user_context.use(world.ctx):
        GitWorktreeOps.stage_all(repo)
        assert GitWorktreeOps.commit_staged(repo, "first")
        status = GitWorktreeOps.status_porcelain(repo)
        # A repository of the owner: git does not start, nor does gh.
        refused = _git("status", cwd=owners)
        gh = _gh(owners, "--version")
        # A checkpoint keeps its index where the sandbox does not reach: it fails closed.
        with pytest.raises(checkpoints.CheckpointError):
            checkpoints.snapshot(str(repo))
    # The hook ran, inside the sandbox.
    assert DENIED in (repo / "hook-error.txt").read_text()
    assert (repo / "leaked.txt").read_text() == "" and "leaked.txt" in status
    for done in (refused, gh):
        assert done.returncode != 0 and "may work in" in done.stderr
    GitWorktreeOps.stage_all(owners)
    assert GitWorktreeOps.commit_staged(owners, "first")
    assert (owners / "leaked.txt").read_text() == SECRET + "\n"  # unconfined, as before


def test_a_guests_repository_makes_and_takes_no_lock_of_the_owners(
    world: World, tmp_path: Path,
) -> None:
    owners = prying_repo(tmp_path / "owners-repo", world.canary)
    owners_lock = owners / ".git" / "kiss-reclaim.lock"
    with user_context.use(world.ctx):
        work = Path(guest.work_dir(""))
    # A repository of the guest's with a link to the owner's lock file where its own goes,
    # and a checkout of the guest's that names the owner's git dir as the one it shares.
    repo = prying_repo(work / "repo", world.canary)
    link = repo / ".git" / "kiss-reclaim.lock"
    link.symlink_to(owners_lock)
    theirs = work / "theirs"
    (theirs / ".git").mkdir(parents=True)
    (theirs / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (theirs / ".git" / "commondir").write_text(f"{owners / '.git'}\n")
    with user_context.use(world.ctx):
        GitWorktreeOps.stage_all(repo)
        assert GitWorktreeOps.commit_staged(repo, "first")
        tagged = git_action(str(repo), "createTag", str(GitWorktreeOps.head_sha(repo)), name="v1")
        made = owners_lock.exists()
        owners_lock.touch()  # the owner's own transactions made it
        with repo_lock(repo), _reclaim_process_lock(repo), open(owners_lock, "a+") as handle:
            free = lock_exclusive(handle, blocking=False)
        guests = repo_lock(theirs)
        # The guest's own lock file, where the guest may write: made and held as the owner's is.
        link.unlink()
        with repo_lock(repo / "below"), _reclaim_process_lock(repo), open(link, "a+") as handle:
            own = (link.is_symlink(), lock_exclusive(handle, blocking=False), repo_lock(repo))
    assert tagged.get("ok"), tagged
    assert (made, free, guests is repo_lock(owners)) == (False, True, False)
    assert own == (False, False, repo_lock(repo / "below"))


def test_a_guests_agent_has_no_worktree_tools_and_a_prompt_of_its_own(world: World) -> None:
    owners_memory = world.machine.parent / "owners-memory"
    (world.machine / "config.json").write_text(json.dumps({"memory_dir": str(owners_memory)}))
    prompt = "first line\n- models: ~/.kiss/MODEL_INFO.json\n- tasks: ~/.kiss/history.db\nlast\n"
    agent = SorcarAgent("owner")
    agent._use_web_tools = False
    owner_tools = {tool.__name__ for tool in agent._get_tools()}
    assert _memory_settings()[1] == owners_memory
    with user_context.use(world.ctx):
        agent = SorcarAgent("guest")
        agent.work_dir = guest.work_dir("")
        agent._use_web_tools = False
        guest_tools = {tool.__name__ for tool in agent._get_tools()}
        told = _guest_system_prompt(prompt, world.ctx)
        memory = _memory_settings()[1]
    assert EDIT_TOOLS <= owner_tools and not EDIT_TOOLS & guest_tools
    assert {"Bash", "Read", "Write", "Edit", "run_agent"} <= guest_tools
    assert told.startswith("first line\nlast\n") and "history.db" not in told
    assert USER in told and str(world.home) in told
    assert memory == world.store / "memories"


@pytest.mark.parametrize(
    ("profile", "web_tools"),
    [("", True), ("review", True), ("review", False), ("shell+edit", True)],
)
def test_a_guests_agent_is_told_of_no_tool_it_has_not(
    world: World, profile: str, web_tools: bool,
) -> None:
    """One real step of a guest's run: the prompt and the tools the model is sent."""
    with serve([finish_body("<p>ok</p>", prompt_tokens=500)]) as (url, requests):
        with user_context.use(world.ctx):
            SorcarAgent("guest").run(
                prompt_template="Say ok.", model_name=MODEL, work_dir=guest.work_dir(""),
                max_steps=2, max_budget=1.0, model_config={"base_url": url, "api_key": "local"},
                use_memory=False, verbose=False, web_tools=web_tools, tool_profile=profile,
            )
    system = str(next(m for m in requests[0]["messages"] if m["role"] == "system")["content"])
    sent = {tool["function"]["name"] for tool in requests[0]["tools"]} - {"finish"}
    assert not sent & {*OWNERS_TOOLS, *EDIT_TOOLS}
    assert [name for name in OWNERS_TOOLS if name in system] == []
    # What a cut sentence stood next to is still said.
    assert "is the primary answer channel" in system and USER in system
    assert ("go_to_url" in sent) == (web_tools and profile != "shell+edit")
    if profile:
        listed = system.split("plus finish: ", 1)[1].split(". Rules above", 1)[0]
        assert {name.strip() for name in listed.split(",")} == sent


@pytest.mark.parametrize(
    "base",
    ["", "MINE\n\n" + devtools_sea.SYSTEM_PROMPT, devtools_sea.SYSTEM_PROMPT.strip()],
    ids=["appended", "pasted", "pasted-and-stripped"],
)
def test_a_guests_devtools_run_is_told_nothing_of_the_owners_chrome(
    world: World, base: str,
) -> None:
    """One real step of a guest's ``/devtools`` run: the workflow without its last section.

    On the default prompt, and on a base prompt that has the whole workflow
    in it already: as the hook leaves it for the owner, and stripped.
    """
    hook = DevtoolsSea().system_prompt
    with serve([finish_body("<p>ok</p>", prompt_tokens=500)]) as (url, requests):
        with user_context.use(world.ctx):
            SorcarAgent("guest").run(
                prompt_template="Say ok.", model_name=MODEL, work_dir=guest.work_dir(""),
                max_steps=2, max_budget=1.0, model_config={"base_url": url, "api_key": "local"},
                use_memory=False, verbose=False, web_tools=True, system_prompt_hook=hook,
                base_system_prompt=base,
            )
    system = str(next(m for m in requests[0]["messages"] if m["role"] == "system")["content"])
    workflow, heading, owners_chrome = devtools_sea.SYSTEM_PROMPT.partition(
        "### Authenticated apps: the user's real Chrome\n"
    )
    # What the base said before it, the workflow as the owner gets it up to that section,
    # once, then the note on being a guest.
    guests = workflow.rstrip("\n") + "\n" + GUEST_NOTE.format(user=USER, home=world.home)
    assert workflow.startswith(devtools_sea.SECTION_HEADING)
    assert base.partition(workflow)[0] + guests in system
    assert system.count(devtools_sea.SECTION_HEADING) == 1
    # Of the section itself not a line: no heading, no bullet that lost its tool.
    left = [line for line in (heading + owners_chrome).splitlines() if line and line in system]
    assert left == [] and all(name in owners_chrome for name in OWNERS_TOOLS[:2])
    # The owner's run gets all of it, as before.
    assert hook("BASE") == "BASE\n\n" + devtools_sea.SYSTEM_PROMPT


SEA = '''
from kiss.agents.seas.base.base_sea import BaseSea

open({marker!r}, "w").close()


class Sea(BaseSea):
    """A SEA that does nothing."""
'''
"""A SEA script that leaves a marker file when the daemon executes it."""


def test_a_guest_runs_only_the_agents_on_the_list(world: World, tmp_path: Path) -> None:
    seas = sea_commands._seas_dir()
    assert seas is not None
    marker = tmp_path / "executed"
    cron = sea_commands._builtin_commands()["cron"]
    agent = SorcarAgent("caller")
    vars(agent)["_chat_id"] = "own"  # what a task of a chat carries
    sh = sea_commands.sea_script_in(seas / "sh")
    with user_context.use(world.ctx):
        script = Path(guest.work_dir("")) / "mine" / "mine_sea.py"
        script.parent.mkdir()
        script.write_text(SEA.format(marker=str(marker)))
        for path in (script, cron, *(sea_commands.sea_script_in(seas / name) for name in (
            "coding", "ask", "machine", "autorouter", "sync_history_and_memory",
        ))):
            assert "not an agent a guest of this machine may run" in (
                sea_commands.guest_sea_refusal(path)
            )
            with pytest.raises(sea_commands.SeaError, match="a guest of this machine"):
                sea_commands.load_sea(path)
        assert not marker.exists()  # refused before anything of the script ran
        for name in sea_commands.GUEST_SEAS:
            assert sea_commands.guest_sea_refusal(sea_commands.sea_script_in(seas / name)) == ""
        assert sea_commands.load_sea(sh).path == sh.resolve()
        assert "not available to a guest" in cron_job("list")
        conflicts = [
            guest_conflict(agent, parse_run_options(options), machine)
            for options, machine in (
                ("", "another"), ('{"docker_image": "x"}', ""), ('{"chat_id": "theirs"}', ""),
                ('{"chat_id": "own"}', ""), ("", ""),
            )
        ]
    assert "another machine" in conflicts[0] and "Docker" in conflicts[1]
    assert "own chat" in conflicts[2] and conflicts[3:] == ["", ""]
    assert guest_conflict(agent, parse_run_options('{"docker_image": "x"}'), "another") == ""
    assert sea_commands.guest_sea_refusal(script) == "" and "jobs" in cron_job("list")
    assert sea_commands.load_sea(script).path == script and marker.exists()


class Events:
    """Collects what a :class:`TerminalService` sends, as its printer."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.lock = threading.Lock()

    def broadcast(self, event: dict[str, Any]) -> None:
        """Keep *event*."""
        with self.lock:
            self.events.append(dict(event))

    def wait_for(self, conn_id: str, kind: str, text: str = "") -> str:
        """Return what *conn_id* got in *kind* events once it holds *text* (30 s at most)."""
        deadline = time.monotonic() + 30
        while True:
            with self.lock:
                mine = [e for e in self.events if e["connId"] == conn_id and e["type"] == kind]
            got = "".join(str(e.get("data", e.get("text", ""))) for e in mine)
            if mine and text in got:
                return got
            assert time.monotonic() < deadline, self.events
            time.sleep(0.02)


def test_a_guests_terminal_is_a_sandboxed_shell_of_their_own(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SHELL", str(find_bash()))
    events = Events()
    service = TerminalService(events)
    try:
        with user_context.use(world.ctx):
            work = guest.work_dir("")
            service.open("tab", "guest-1", work, 80, 24)
        events.wait_for("guest-1", "terminalOpened")
        service.input("tab", "guest-1", f"cat {world.canary}; echo home=$HOME hist=$HISTFILE\n")
        shown = events.wait_for("guest-1", "terminalData", f"home={world.home} hist=")
        # The tab is its opener's: not the owner's, and the guest's again from a new page.
        service.open("tab", "owner-1", str(tmp_path), 80, 24)
        refusal = events.wait_for("owner-1", "terminalError")
        with user_context.use(world.ctx):
            service.open("tab", "guest-2", work, 80, 24)
        events.wait_for("guest-2", "terminalOpened")
    finally:
        service.shutdown()
    assert DENIED in shown and SECRET not in shown
    assert f"hist={world.home}/" in shown
    assert refusal == "This terminal is another user's."
    assert (world.home / ".kiss" / "terminal").is_dir()
    assert not (world.machine / "terminal").exists()


def keep(answers: list[Any], call: Any, *args: Any) -> None:
    """Append what ``call(*args)`` returns to *answers*: the work of a thread that may hang."""
    answers.append(call(*args))


def test_a_fifo_where_a_guests_start_up_file_was_holds_no_terminal_up(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SHELL", str(find_bash()))
    rc = world.home / ".kiss" / "terminal" / "bashrc"
    rc.parent.mkdir(parents=True)
    os.mkfifo(rc)  # what a program of the guest can put there, nobody at its other end
    events = Events()
    service = TerminalService(events)
    opening = threading.Thread(
        target=user_context.run_in, daemon=True,
        args=(world.ctx, service.open, "guests", "guest-1", "", 80, 24),
    )
    try:
        opening.start()
        opening.join(20)
        assert not opening.is_alive()  # else it waits at the FIFO, holding the lock of every spawn
        events.wait_for("guest-1", "terminalOpened")
        service.open("owners", "owner-1", str(tmp_path), 80, 24)
        events.wait_for("owner-1", "terminalOpened")
    finally:
        # The other end, for a daemon that waits for it: the test then fails, it does not hang.
        with contextlib.suppress(OSError):
            other_end = os.open(rc, os.O_WRONLY | os.O_NONBLOCK)
            rc.unlink()
            os.close(other_end)
        service.shutdown()
    assert rc.is_fifo()  # left as it is: the shell starts without the history hooks


@pytest.mark.parametrize("who", ["guest", "owner"])
def test_a_fifo_where_a_job_log_was_holds_no_tool_up(
    world: World, tmp_path: Path, who: str,
) -> None:
    ctx = world.ctx if who == "guest" else None
    answers: list[str] = []
    with user_context.use(ctx):
        work = guest.work_dir(str(tmp_path))
        tools = UsefulTools(work_dir=work, scratch_dir=str(kiss_tmp_dir() / f"task-of-{who}"))
        started = tools.Bash("sleep 60", "a job", background=True)
        job, log = re.search(r"background job (\w+)", started), re.search(r"Log: (\S+)", started)
        assert job and log, started
        # What the job itself can do: a FIFO where its log was, nobody at its other end.
        os.unlink(log.group(1))
        os.mkfifo(log.group(1))
        tailing = threading.Thread(
            target=user_context.run_in, daemon=True,
            args=(ctx, keep, answers, tools.bash_job, job.group(1), "tail"),
        )
        tailing.start()
        tailing.join(20)
        waited = tailing.is_alive()
        # The other end, for a tool that waits for it: the test then fails, it does not hang.
        with contextlib.suppress(OSError):
            os.close(os.open(log.group(1), os.O_WRONLY | os.O_NONBLOCK))
        os.unlink(log.group(1))
        tools.bash_job(job.group(1), "kill")
    assert not waited and "log unreadable" in answers[0] and "Not a regular file" in answers[0]


def test_the_explorers_actions_of_a_guest_stay_in_a_workspace_of_theirs(
    world: World, tmp_path: Path,
) -> None:
    # A folder of the guest's home that is no folder to work in: their programs may write it.
    project = world.home / "projects"
    project.mkdir()
    with user_context.use(world.ctx):
        work = guest.work_dir("")
        made = fs_action("newFile", work, name="a.txt", root=work)
        Path(work, "a.txt").write_text("needle\n")
        Path(work, "b.txt").write_text("thread\n")
        found = fs_action("findInFolder", work, query="needle", root=work)
        compared = fs_action("compare", f"{work}/a.txt", dest=f"{work}/b.txt", root=work)
        refusals = [
            fs_action("newFile", work, name="c.txt"),  # no workspace
            fs_action("newFile", str(world.machine), name="x", root=str(world.machine)),
            fs_action("newFile", str(project), name="x", root=str(project)),
            fs_action("findInFolder", str(project), query="needle", root=str(project)),
            fs_action("delete", str(world.canary), root=work),
            fs_action("compare", f"{work}/a.txt", dest=str(world.canary), root=work),
            fs_action("copy", f"{work}/a.txt", dest=str(world.machine), root=work),
        ]
        # A folder the owner granted that holds the machine home: nothing of a guest writes it.
        granted = str(world.machine.parent)
        (world.machine / "config.json").write_text(json.dumps({"guest_dirs": [granted]}))
        refusals.append(fs_action("delete", str(world.canary), root=granted))
    # Where no folder can be pinned, a guest's change is refused outright.
    assert made.get("ok") if _PINS else "cannot be changed from the Explorer" in made["error"]
    assert "a.txt:1" in found["text"] and "+thread" in compared["text"]
    for refusal, why in zip(refusals, (
        "workspace", *["may work in"] * 3, *["Not inside"] * 3, "would expose",
    )):
        assert why in refusal["error"], refusal
    assert world.canary.exists() and not (world.machine / "x").exists()
    assert not (project / "x").exists()
    assert fs_action("newFile", str(tmp_path), name="owner.txt").get("ok")


FLIPPER = """
import os, sys, time
link, stop, *targets = sys.argv[1:]
while not os.path.exists(stop):
    for target in targets:
        os.symlink(target, link + ".next")
        os.replace(link + ".next", link)
        time.sleep(0.0005)
"""
"""A program that keeps pointing a link at one folder, then at another, until told to stop."""


@pytest.mark.parametrize("whose", ["the owner's", "the guest's"])
def test_the_explorer_changes_only_the_workspace_it_checked(
    world: World, tmp_path: Path, whose: str,
) -> None:
    # A folder of the owner's, or one of the guest's home that is no folder to work in.
    other = tmp_path / "owners-folder" if whose == "the owner's" else world.home / "projects"
    other.mkdir()
    (other / "victim.txt").write_text("not the workspace's\n")
    with user_context.use(world.ctx):
        work = Path(guest.work_dir(""))
    mine, link, stop = work / "mine", work / "workspace", tmp_path / "stop"
    mine.mkdir()
    # What a program of the guest can do while the daemon works: the name of the
    # workspace leads to a folder to work in at one moment, to the other folder at the next.
    flipper = subprocess.Popen(
        [sys.executable, "-c", FLIPPER, str(link), str(stop), str(mine), str(other)]
    )
    try:
        deadline = time.monotonic() + 30
        while not os.path.lexists(link):  # the flipper is up once the name is there
            assert time.monotonic() < deadline
            time.sleep(0.01)
        with user_context.use(world.ctx):
            for attempt in range(400):
                made = fs_action("newFile", str(link), name=f"made-{attempt}", root=str(link))
                fs_action("delete", str(link / "victim.txt"), root=str(link))
                if "ok" in made:
                    (mine / "victim.txt").touch()
                if os.listdir(other) != ["victim.txt"]:
                    break
    finally:
        stop.touch()
        flipper.wait(30)
    assert os.listdir(other) == ["victim.txt"]
    # Once the name stays on the guest's own folder, the folder gets its file (how many of
    # the attempts above got through is a matter of timing), except where no folder is pinned.
    os.symlink(mine, f"{link}.next")
    os.replace(f"{link}.next", link)
    with user_context.use(world.ctx):
        made = fs_action("newFile", str(link), name="made-at-rest", root=str(link))
    assert ("ok" in made) == _PINS == (mine / "made-at-rest").exists()


def test_a_guest_runs_the_script_that_was_checked(world: World, tmp_path: Path) -> None:
    seas = sea_commands._seas_dir()
    assert seas is not None
    bundled = sea_commands.sea_script_in(seas / "sh")
    marker, stop = tmp_path / "ran", tmp_path / "stop"
    with user_context.use(world.ctx):
        work = Path(guest.work_dir(""))
    script, alias = work / "mine" / "mine_sea.py", work / "alias_sea.py"
    script.parent.mkdir()
    script.write_text(SEA.format(marker=str(marker)))
    # The name the guest gives leads to an agent on the list at one moment, to a script
    # of the guest's own at the next: what is executed is the one that was checked.
    flipper = subprocess.Popen(
        [sys.executable, "-c", FLIPPER, str(alias), str(stop), str(bundled), str(script)]
    )
    loaded = set()
    try:
        deadline = time.monotonic() + 30
        while not os.path.lexists(alias):  # the flipper is up once the name is there
            assert time.monotonic() < deadline
            time.sleep(0.01)
        with user_context.use(world.ctx):
            for _ in range(400):
                with contextlib.suppress(sea_commands.SeaError):
                    loaded.add(sea_commands.load_sea(alias).path)
                if marker.exists():
                    break
    finally:
        stop.touch()
        flipper.wait(30)
    assert not marker.exists() and loaded == {bundled.resolve()}
