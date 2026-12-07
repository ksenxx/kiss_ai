# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Reference-counted publication of the active channel workspace.

Channel agent modules read their multi-account workspace identifier
from the process-global ``KISS_CHANNEL_WORKSPACE`` environment
variable when their ``tools()`` runs on the daemon.  The
daemon's task runner publishes the workspace through the helpers here
for every ``channel``-kind run (``/slack ...``, ``run_agent("slack")``,
``run_agent(".../slack_sea.py")``, a channel CLI's launch; see
``kiss.server.task_runner``), from before the tools are built until
the run ends.

The hold is recorded on the entering THREAD (:func:`held_workspace`)
in the same locked step that takes it, so the task runner's final
cleanup releases exactly what its thread holds — a stop injected
anywhere between the acquisition and the cleanup cannot leak the hold
or release one it does not own.

The env var is process-global, so it is managed by reference counting
rather than save/restore snapshots: snapshots taken by overlapping
launches restore each other's values out of order, leaving a stale
workspace exported after every task has finished.  Overlapping
launches sharing ONE workspace run concurrently; a launch with a
DIFFERENT workspace waits in :func:`enter_workspace` until the others
finish (or its timeout expires), because overwriting the exported
value would hand the running launches the wrong account's
credentials.

That variable is the owner's.  A guest's run
(:mod:`kiss.core.user_context`) keeps its workspace on its own thread
and nowhere else: it is neither exported nor counted, so one user's
choice never reaches another user's run and no user waits for another.
A channel's ``tools()`` asks :func:`active_workspace`, which answers
from the thread for a guest and from the variable for the owner.

The helpers live in the sorcar layer so the daemon and the dispatch
tool can use them without importing
``kiss.agents.third_party_agents`` (see the layering invariant in
``kiss.tests.agents.sorcar.test_layering_invariants``).
"""

from __future__ import annotations

import logging
import os
import threading
import time

from kiss.core import user_context
from kiss.core.locked import locked_call

logger = logging.getLogger(__name__)

WORKSPACE_ENV_VAR = "KISS_CHANNEL_WORKSPACE"

WORKSPACE_WAIT_TIMEOUT_SECONDS = 900.0
"""Bound on a run's wait for a conflicting channel workspace to free up.

A channel run (``channel: True``) whose workspace differs from a running channel
task's waits at most this long in :func:`enter_workspace` before it
fails with a diagnostic, so a conflicting task cannot hang it forever.
"""
_WAIT_SLICE_SECONDS = 1.0
"""Longest single sleep of a waiting :func:`enter_workspace`.

The wait runs on the task thread, and the daemon stops a task by
injecting ``KeyboardInterrupt`` there; CPython raises it only when the
thread next runs bytecode, so one unsliced ``Condition.wait(900)``
deferred a Stop until the conflicting workspace exited or the whole
timeout expired.
"""
_WORKSPACE_COND = threading.Condition()
_ACTIVE_WORKSPACES: dict[str, int] = {}
_HELD = threading.local()


def held_workspace() -> str:
    """Return the workspace the calling thread entered and has not exited yet, else ``""``."""
    return str(getattr(_HELD, "private", "") or getattr(_HELD, "workspace", "") or "")


def active_workspace() -> str:
    """Return the workspace a channel's ``tools()`` built on this thread loads.

    Returns:
        For a guest's run the workspace its thread entered, for the
        owner's the exported one; ``"default"`` when there is none.  A
        guest's run never reads the exported value, which is the choice
        of a run of the owner.
    """
    if user_context.current() is not None:
        return str(getattr(_HELD, "private", "") or "default")
    return os.environ.get(WORKSPACE_ENV_VAR, "default") or "default"


def enter_workspace(workspace: str, timeout: float = WORKSPACE_WAIT_TIMEOUT_SECONDS) -> bool:
    """Mark a launch's workspace active and publish it to the env var.

    The env var is process-global, so a launch that exported a
    DIFFERENT workspace and is still running must finish first:
    overwriting its value would make that launch's daemon-side channel
    ``tools()`` read THIS launch's workspace and load the wrong
    account's credentials.  This call therefore blocks until no other
    workspace is active (same-workspace launches overlap freely via
    the reference count) or *timeout* expires.  A guest's launch is
    entered at once and only recorded on its thread (module docstring).

    Args:
        workspace: The launching agent's workspace identifier.
        timeout: Maximum seconds to wait for conflicting launches to
            finish.

    Returns:
        ``True`` when the workspace was entered, recorded as the calling
        thread's hold (:func:`held_workspace`) and published (the
        caller MUST pair it with :func:`exit_workspace`); ``False``
        when *timeout* expired while a different workspace was still
        active (nothing was entered — the caller must not launch, and
        must not call :func:`exit_workspace`).
    """
    if user_context.current() is not None:
        _HELD.private = workspace
        return True
    deadline = time.monotonic() + timeout
    return locked_call(_WORKSPACE_COND, _enter_workspace_locked, workspace, deadline)


def _conflicting(workspace: str) -> bool:
    """Return True while a different workspace is active; caller holds ``_WORKSPACE_COND``."""
    return any(active != workspace for active in _ACTIVE_WORKSPACES)


def _enter_workspace_locked(workspace: str, deadline: float) -> bool:
    """Body of :func:`enter_workspace`; the caller holds ``_WORKSPACE_COND``.

    Args:
        workspace: The launching agent's workspace identifier.
        deadline: ``time.monotonic()`` instant to give up at.

    Returns:
        Whether the workspace was entered (see :func:`enter_workspace`).
    """
    if _conflicting(workspace):
        logger.info(
            "waiting for concurrent kiss-web launches using "
            "workspaces %s to finish before publishing workspace %r",
            sorted(_ACTIVE_WORKSPACES), workspace,
        )
    while _conflicting(workspace):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            logger.error(
                "timed out waiting for concurrent kiss-web launches "
                "using workspaces %s to finish before publishing "
                "workspace %r to the process-global %s environment "
                "variable",
                sorted(_ACTIVE_WORKSPACES), workspace, WORKSPACE_ENV_VAR,
            )
            return False
        # Sliced so an injected Stop lands within one slice.
        _WORKSPACE_COND.wait(min(remaining, _WAIT_SLICE_SECONDS))
    # The count and the thread's record are two adjacent stores
    # with no call between them: an asynchronously injected stop
    # cannot land between the hold and its record.
    _ACTIVE_WORKSPACES[workspace] = _ACTIVE_WORKSPACES.get(workspace, 0) + 1
    _HELD.workspace = workspace
    os.environ[WORKSPACE_ENV_VAR] = workspace
    return True


def exit_workspace(workspace: str) -> None:
    """Mark a launch's workspace inactive and clean up the env var.

    When the last active launch finishes the env var is removed and
    launches blocked in :func:`enter_workspace` are woken up.  A
    guest's hold, which was never exported, is only taken off its
    thread (whether or not the guest context is still current).

    Args:
        workspace: The workspace passed to :func:`enter_workspace`.
    """
    if workspace and getattr(_HELD, "private", "") == workspace:
        _HELD.private = ""
        return
    locked_call(_WORKSPACE_COND, _exit_workspace_locked, workspace)


def _exit_workspace_locked(workspace: str) -> None:
    """Body of :func:`exit_workspace`; the caller holds ``_WORKSPACE_COND``."""
    count = _ACTIVE_WORKSPACES.get(workspace, 0) - 1
    held = getattr(_HELD, "workspace", "") == workspace
    if count <= 0 and not _conflicting(workspace):  # the last active launch
        os.environ.pop(WORKSPACE_ENV_VAR, None)
    # The count and the thread's record change in adjacent stores with no
    # call between them (as :func:`_enter_workspace_locked` takes them):
    # a Stop landing before them leaves both for the task runner's final
    # cleanup to release, one landing after them leaves it nothing to
    # release.  Clearing the record first and decrementing after leaked
    # the count to a Stop in between, and every later launch of another
    # workspace waited out its whole timeout.
    if count > 0:
        _ACTIVE_WORKSPACES[workspace] = count
    elif workspace in _ACTIVE_WORKSPACES:
        del _ACTIVE_WORKSPACES[workspace]
    if held:
        _HELD.workspace = ""
    _WORKSPACE_COND.notify_all()
