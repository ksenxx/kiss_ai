# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-10-30, slice S7: the host ``checkpoint`` / ``rollback`` tools.

* F4: the git commands of a checkpoint or a rollback ran through
  ``subprocess.run`` with a 300 s timeout and ignored both Stops; hashing
  a large untracked file kept the agent thread for the whole command.
* F13: a rollback refused before it changed anything (something no
  checkpoint holds in the way) still overwrote ``before-rollback``, so
  the state an earlier rollback replaced was lost.

Not covered: the 300 s ``GIT_TIMEOUT_SECONDS`` deadline of a git
command, which takes a git command running for five minutes (or a
patched constant, a test double).
"""

from __future__ import annotations

import os
import select
import shlex
import shutil
import subprocess
import sys
import threading
import time
from functools import partial
from pathlib import Path
from types import FrameType

from kiss.agents.sorcar.useful_tools import UsefulTools
from kiss.core.processes import start_process_group
from kiss.core.tool_interrupt import (
    ToolCallInterrupted,
    end_tool_call,
    inject_async_exception,
    interrupt_tool_call,
    new_tool_call,
    register_tool_call,
    unregister_tool_call,
)
from kiss.tests.agents.sorcar.conftest import git, make_repo
from kiss.tests.agents.sorcar.stop_target import StopTarget
from kiss.tests.conftest import posix_only, wait_for

# The task Stop: a ``KeyboardInterrupt`` raised asynchronously in the thread of an ident.
_STOP = partial(inject_async_exception, exc_type=KeyboardInterrupt)


def _repo(path: Path) -> Path:
    """A repository with one commit: ``a.txt`` and ``f``, ``*.log`` ignored.

    No template, no signing and no hook but its own (:func:`make_repo`).
    """
    return make_repo(path, {".gitignore": "*.log\n", "a.txt": "v1\n", "f": "file\n"})


def _git_processes(repo: Path) -> str:
    """The command lines of the git processes still working on *repo*.

    ``ps`` rather than ``pgrep -af``: macOS's pgrep prints bare pids
    for ``-a`` (there it means "include ancestors"), so the ``add`` the
    callers wait for never showed up.
    """
    listing = subprocess.run(
        ["ps", "-ww", "-e", "-o", "args="], capture_output=True, text=True, timeout=30,
    ).stdout
    return "".join(line + "\n" for line in listing.splitlines() if f"git -C {repo}" in line)


class _HeldRepo:
    """A repository whose untracked ``held.bin`` has a clean filter that holds ``git add``.

    The filter creates :attr:`started` and then waits for :attr:`release`
    to exist, so git is still running at every point between
    :meth:`wait_held` and :meth:`release_and_join`.  A wait that ends on
    its 60 s cap instead creates :attr:`expired`: git was not held, and
    :meth:`release_and_join` fails the test.
    """

    def __init__(self, tmp_path: Path) -> None:
        self.repo = _repo(tmp_path / "repo")
        self.started = tmp_path / "filter-started"
        self.release = tmp_path / "filter-release"
        self.expired = tmp_path / "filter-expired"
        release = shlex.quote(str(self.release))
        script = tmp_path / "hold.sh"
        script.write_text(
            f": > {shlex.quote(str(self.started))}\n"
            "i=0\n"
            f"while [ ! -e {release} ] && [ \"$i\" -lt 600 ]; do\n"
            "  sleep 0.1; i=$((i+1))\n"
            "done\n"
            f"[ -e {release} ] || : > {shlex.quote(str(self.expired))}\n"
            "exec cat\n"
        )
        git(self.repo, "config", "filter.held.clean", f"sh {shlex.quote(str(script))}")
        (self.repo / ".gitattributes").write_text("held.bin filter=held\n")
        (self.repo / "held.bin").write_text("x\n")

    def wait_held(self) -> None:
        """Wait until the filter holds git."""
        assert wait_for(self.started.exists), "git add never ran the clean filter"

    def release_and_join(self, thread: threading.Thread) -> None:
        """Let a filter still waiting finish; *thread* then ends, and no hold ended on its cap."""
        self.release.touch()
        thread.join(30)
        assert not thread.is_alive(), "the checkpoint did not end"
        assert not self.expired.exists(), "the filter ended on its 60 s cap: git was not held"


@posix_only("ps and a shell filter")
def test_a_stop_while_git_works_ends_it(tmp_path: Path) -> None:
    """F4: a task Stop that comes while ``git add`` runs ends it within a poll."""
    held = _HeldRepo(tmp_path)
    stop = threading.Event()
    tools = UsefulTools(stop_event=stop, work_dir=str(held.repo))
    thread = StopTarget(partial(tools.checkpoint, "slow"))
    thread.start()
    try:
        held.wait_held()
        started = time.monotonic()
        stop.set()
        thread.join(10)
        assert not thread.is_alive()
        assert time.monotonic() - started < 5
        assert str(thread.result).startswith(
            "Error: checkpoint 'slow' not saved: git add was stopped"
        ), (thread.result, thread.raised)
        assert _git_processes(held.repo) == ""
    finally:
        held.release_and_join(thread)


@posix_only("ps and a shell filter")
def test_a_stop_injected_into_a_slow_checkpoint_ends_git(tmp_path: Path) -> None:
    """F4: the ``KeyboardInterrupt`` a task Stop injects ends the git process group too."""
    held = _HeldRepo(tmp_path)
    tools = UsefulTools(work_dir=str(held.repo))
    thread = StopTarget(partial(tools.checkpoint, "slow"))
    thread.start()
    try:
        held.wait_held()
        assert thread.deliver(_STOP) == 1  # made while the checkpoint still runs, or not at all
        thread.join(10)
        assert not thread.is_alive()
        assert isinstance(thread.raised, KeyboardInterrupt), (thread.result, thread.raised)
        assert _git_processes(held.repo) == ""
    finally:
        held.release_and_join(thread)


class _GitAddLaunchStop:
    """Profile hook parking its thread as ``start_process_group`` returns from starting ``git add``.

    A Stop injected while the thread is parked is raised the moment the
    hook returns: as the launch returns, before its caller holds git.
    """

    def __init__(self) -> None:
        self.parked = threading.Event()
        self.resume = threading.Event()
        self.git: subprocess.Popen[bytes] | None = None
        self.expired = False

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        launch = event == "return" and frame.f_code is start_process_group.__code__
        if launch and "add" in frame.f_locals["args"][0]:
            sys.setprofile(None)
            self.git = frame.f_locals["proc"]
            self.parked.set()
            self.expired = not self.resume.wait(30)

    def checkpoint(self, tools: UsefulTools) -> str:
        """``tools.checkpoint("slow")`` on a thread this hook profiles."""
        sys.setprofile(self)
        return tools.checkpoint("slow")


@posix_only("a FIFO and a shell filter")
def test_a_stop_as_git_starts_ends_it_and_its_descendants(tmp_path: Path) -> None:
    """Audit 2026-11-10, S1-F1: a Stop raised as the launch of git returns ends git's group.

    The launch stood before the ``try`` whose handler ends git, and its
    result was not bound yet: ``git add`` and the clean filter it runs
    outlived the checkpoint and the task.  The filter writes a line to
    a FIFO once it runs and holds it open while it lives; ``cat``
    passes the line on and exits once the filter is gone.

    A failure on the way leaves the cleanup to the checkpoint itself:
    its stop event is set before the parked thread resumes, and the
    thread's own poll ends git's group, a filter still waiting to open
    the FIFO included.
    """
    repo = _repo(tmp_path / "repo")
    fifo = tmp_path / "filter"
    os.mkfifo(fifo)
    held = f"{{ echo >&3; exec sleep 60; }} 3>{shlex.quote(str(fifo))}"
    git(repo, "config", "filter.slow.clean", held)
    (repo / ".gitattributes").write_text("*.bin filter=slow\n")
    (repo / "slow.bin").write_text("x\n")
    hook = _GitAddLaunchStop()
    stop = threading.Event()
    thread = StopTarget(partial(hook.checkpoint, UsefulTools(stop_event=stop, work_dir=str(repo))))
    relay: subprocess.Popen[bytes] | None = None
    thread.start()
    try:
        assert hook.parked.wait(30) and hook.git is not None
        relay = subprocess.Popen(["cat", fifo], stdout=subprocess.PIPE)
        assert relay.stdout and select.select([relay.stdout], [], [], 30)[0]  # the filter runs
        assert thread.deliver(_STOP) == 1  # into the parked thread, or not at all
        hook.resume.set()
        thread.join(30)
        assert not thread.is_alive()
        assert not hook.expired, "the hook resumed on its 30 s expiry, not on release"
        assert isinstance(thread.raised, KeyboardInterrupt), (thread.result, thread.raised)
        assert relay.wait(10) == 0  # end of file: the filter, git's descendant, is gone
        assert hook.git.wait(10) < 0  # and git itself, the group's leader, was ended
    finally:
        stop.set()  # a thread the injected Stop did not end: its own poll ends git
        hook.resume.set()
        thread.join(30)
        try:
            assert not thread.is_alive(), "the checkpoint did not end"
        finally:
            if relay is not None:
                relay.kill()
                relay.communicate(timeout=10)


def _checkpoint_inside_tool_call(tools: UsefulTools, outcome: dict) -> None:
    """Run ``tools.checkpoint`` inside a registered tool call; record what it returned or raised."""
    token = new_tool_call("checkpoint")
    register_tool_call(token)
    outcome["token"] = token
    try:
        outcome["result"] = tools.checkpoint("slow")
    except BaseException as exc:  # noqa: BLE001 — the test records whatever escaped
        outcome["error"] = exc
        unregister_tool_call(token)  # as the agent's ``except ToolCallInterrupted`` does
    else:
        end_tool_call(token)


@posix_only("ps and a shell filter")
def test_the_tool_panel_stop_ends_a_slow_checkpoint(tmp_path: Path) -> None:
    """F4: the tool panel's Stop kills git and surfaces as the tool-call interrupt."""
    held = _HeldRepo(tmp_path)
    tools = UsefulTools(work_dir=str(held.repo))
    outcome: dict = {}
    thread = StopTarget(partial(_checkpoint_inside_tool_call, tools, outcome))
    thread.start()
    try:
        held.wait_held()
        started = time.monotonic()
        assert thread.deliver(partial(interrupt_tool_call, tool_name="checkpoint"))
        thread.join(10)
        assert not thread.is_alive()
        assert time.monotonic() - started < 5
        assert isinstance(outcome.get("error"), ToolCallInterrupted), outcome
        assert _git_processes(held.repo) == ""
    finally:
        held.release_and_join(thread)


def test_a_refused_rollback_keeps_the_previous_before_rollback(tmp_path: Path) -> None:
    """F13: only a rollback that goes on to change files replaces ``before-rollback``."""
    repo = _repo(tmp_path / "repo")
    tools = UsefulTools(work_dir=str(repo))
    assert tools.checkpoint("base").startswith("Saved")
    (repo / "a.txt").write_text("v2\n")  # the work the first rollback replaces
    assert tools.rollback("base").startswith("Rolled ")
    assert (repo / "a.txt").read_text() == "v1\n"
    # f becomes a directory holding an ignored file: rolling back to base is refused.
    (repo / "f").unlink()
    (repo / "f").mkdir()
    (repo / "f" / "debug.log").write_text("log\n")
    out = tools.rollback("base")
    assert out.startswith("Error: rollback to 'base' failed: nothing was changed: f is now a "
                          "directory holding f/debug.log"), out
    shutil.rmtree(repo / "f")
    out = tools.rollback("before-rollback")
    assert out.startswith("Rolled "), out
    assert (repo / "a.txt").read_text() == "v2\n"
    assert (repo / "f").read_text() == "file\n"
