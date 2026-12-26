# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the channel-workspace no-leak property (F-RC3).

``KISS_CHANNEL_WORKSPACE`` is process-global and read by a channel
module's ``tools()`` while a launch is in flight.  Before the fix,
``enter_workspace`` overwrote it last-writer-wins, so two overlapping
dispatches with DIFFERENT workspaces (each holding it for up to ~15
minutes) made the first task's channel import read the second task's
workspace — the wrong account's credentials.  Now a conflicting
``enter_workspace`` blocks until the other workspace exits (or its
timeout expires, entering nothing), while same-workspace launches
still overlap freely through the reference count.

Real threads against the real registry — no mocks.  The dispatch-level
behavior on top of this registry is covered end-to-end in
``kiss.tests.agents.third_party_agents.test_agent_dispatch`` (a
conflicting dispatch fails loudly) and ``test_kiss_web_launch`` (a
conflicting launcher launch waits).
"""

from __future__ import annotations

import functools
import os
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import channel_workspace
from kiss.agents.sorcar.channel_workspace import (
    WORKSPACE_ENV_VAR,
    active_workspace,
    enter_workspace,
    exit_workspace,
    held_workspace,
)
from kiss.core import user_context
from kiss.core.user_context import UserContext
from kiss.tests.conftest import wait_for


@pytest.fixture(autouse=True)
def _clean_registry() -> Iterator[None]:
    """Fail on registry leakage, after retiring the leaked holds so the next test starts clean."""
    assert channel_workspace._ACTIVE_WORKSPACES == {}
    os.environ.pop(WORKSPACE_ENV_VAR, None)
    yield
    # A guest hold a failed test left on this thread goes first: it would
    # take the owner's exit_workspace of the same name below.
    channel_workspace._HELD.private = ""
    leaked = dict(channel_workspace._ACTIVE_WORKSPACES)
    for workspace, count in leaked.items():
        for _ in range(count):
            exit_workspace(workspace)
    os.environ.pop(WORKSPACE_ENV_VAR, None)
    assert leaked == {}, "a test leaked an active workspace"


def _waits_in(thread: threading.Thread, function_name: str) -> bool:
    """Return whether *thread* is blocked in a ``Condition.wait`` called under *function_name*."""
    frame = sys._current_frames().get(thread.ident or 0)
    if frame is None or frame.f_code is not threading.Condition.wait.__code__:
        return False
    while frame is not None:
        if frame.f_code.co_name == function_name:
            return True
        frame = frame.f_back
    return False


def test_same_workspace_launches_overlap_freely() -> None:
    entered = threading.Barrier(3, timeout=30)
    release = threading.Event()

    def launch() -> None:
        assert enter_workspace("shared") is True
        try:
            entered.wait()
            assert release.wait(timeout=30)
        finally:
            exit_workspace("shared")

    threads = [threading.Thread(target=launch, daemon=True) for _ in range(2)]
    try:
        for t in threads:
            t.start()
        # Both entered concurrently (the barrier passed) — same-workspace
        # concurrency is preserved.
        entered.wait()
        assert os.environ[WORKSPACE_ENV_VAR] == "shared"
    except BaseException:
        entered.abort()  # a launch still at the barrier stops waiting
        raise
    finally:
        release.set()
        for t in threads:
            if t.ident is not None:
                t.join(timeout=30)
    assert not any(t.is_alive() for t in threads)
    assert WORKSPACE_ENV_VAR not in os.environ


def test_conflicting_enter_times_out_without_entering() -> None:
    assert enter_workspace("account-a") is True
    try:
        start = time.monotonic()
        assert enter_workspace("account-b", timeout=0.2) is False
        assert time.monotonic() - start >= 0.2
        # Nothing was entered and, crucially, nothing was overwritten:
        # the running launch's tools() still reads ITS workspace.
        assert os.environ[WORKSPACE_ENV_VAR] == "account-a"
        assert channel_workspace._ACTIVE_WORKSPACES == {"account-a": 1}
    finally:
        exit_workspace("account-a")
    assert WORKSPACE_ENV_VAR not in os.environ


def test_conflicting_enter_waits_for_active_workspace_to_exit() -> None:
    # Two overlapping dispatch contexts with different workspaces: the
    # second observes the FIRST's workspace the whole time the first
    # is active, and publishes its own only after the first exits.
    assert enter_workspace("account-a") is True
    seen_by_b: list[Any] = []
    thread = threading.Thread(target=_launch_b, args=(seen_by_b,), daemon=True)
    thread.start()
    try:
        # B is inside the conflict wait (it cannot get past it while A
        # is active), and has neither entered nor overwritten A's value.
        assert wait_for(functools.partial(_waits_in, thread, "_enter_workspace_locked"))
        assert seen_by_b == [], (
            "a conflicting workspace must not be entered while another is active"
        )
        assert os.environ[WORKSPACE_ENV_VAR] == "account-a", (
            "the waiting launch overwrote the active launch's workspace"
        )
    finally:
        exit_workspace("account-a")
        thread.join(timeout=30)
    assert not thread.is_alive()
    assert seen_by_b == [True, "account-b"]
    assert WORKSPACE_ENV_VAR not in os.environ


def _launch_b(seen: list[Any]) -> None:
    """Enter ``account-b`` (waiting for a conflicting one), record what it saw, and exit."""
    entered = enter_workspace("account-b", timeout=30)
    seen.append(entered)
    if entered:
        seen.append(os.environ.get(WORKSPACE_ENV_VAR))
        exit_workspace("account-b")


def test_refcounted_exit_keeps_env_until_last_exit() -> None:
    assert enter_workspace("ws") is True
    assert enter_workspace("ws") is True
    exit_workspace("ws")
    assert os.environ[WORKSPACE_ENV_VAR] == "ws"
    exit_workspace("ws")
    assert WORKSPACE_ENV_VAR not in os.environ


def _guest_run(
    guest: UserContext, workspace: str, inside: threading.Barrier, done: threading.Event,
    seen: list[Any],
) -> None:
    """A guest's channel run on a thread of its own; what it reads on the way goes to *seen*.

    It enters *workspace* without waiting, meets the other runs at
    *inside*, holds the workspace until *done*, and releases what its
    thread holds after the guest's context ended, as the task runner's
    final cleanup does.
    """
    with user_context.use(guest):
        seen.append(active_workspace())
        seen.append(enter_workspace(workspace, timeout=0.0))
        inside.wait(timeout=30)
        seen.append((active_workspace(), held_workspace(), os.environ.get(WORKSPACE_ENV_VAR)))
        done.wait(timeout=30)
    held = held_workspace()
    exit_workspace(held)
    seen.append((held, held_workspace()))


def test_a_guests_workspace_stays_on_its_thread(tmp_path: Path) -> None:
    a, b = (
        UserContext(f"{name}@example.com", tmp_path / name / "store", tmp_path / name / "home")
        for name in "ab"
    )
    assert enter_workspace("o") is True
    inside, done = threading.Barrier(3), threading.Event()
    seen: dict[str, list[Any]] = {"a": [], "b": []}
    runs = [
        threading.Thread(
            target=_guest_run, args=(guest, name, inside, done, seen[name]), daemon=True,
        )
        for name, guest in (("a", a), ("b", b))
    ]
    try:
        for run in runs:
            run.start()
        # The owner and both guests hold "o", "a" and "b" at once: the
        # exported workspace and the one count are the owner's.
        inside.wait(timeout=30)
        assert (active_workspace(), held_workspace()) == ("o", "o")
        assert os.environ[WORKSPACE_ENV_VAR] == "o"
        assert channel_workspace._ACTIVE_WORKSPACES == {"o": 1}
    except BaseException:
        inside.abort()  # a guest still at the barrier stops waiting
        raise
    finally:
        done.set()
        for run in runs:
            if run.ident is not None:
                run.join(timeout=30)
    # Each guest read "default" before entering (not the owner's "o"),
    # entered at once, read its own workspace, and released it.
    assert seen == {
        "a": ["default", True, ("a", "a", "o"), ("a", "")],
        "b": ["default", True, ("b", "b", "o"), ("b", "")],
    }
    assert channel_workspace._ACTIVE_WORKSPACES == {"o": 1}

    # A guest's hold of the workspace the owner holds is the guest's own
    # as well: releasing it takes nothing from the owner.
    with user_context.use(a):
        assert active_workspace() == "default"
        assert enter_workspace("o", timeout=0.0) is True
        assert active_workspace() == "o"
        exit_workspace("o")
        assert active_workspace() == "default"
    assert channel_workspace._ACTIVE_WORKSPACES == {"o": 1}
    assert (held_workspace(), os.environ[WORKSPACE_ENV_VAR]) == ("o", "o")
    exit_workspace("o")
    assert WORKSPACE_ENV_VAR not in os.environ
