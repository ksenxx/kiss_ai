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
with the binding described below where there is one (the run's staged
tools hook, on whatever thread the run calls it), else from the thread
for a guest and from the variable for the owner.

The bundled connectors do not read the variable when they look for an
account's files and vault entry: code of the daemon that is no channel
tool (a tool of an ordinary run, the daemon's own use of a connector's
credential) would read the account of whatever channel run holds it.
They ask :func:`current_workspace`, the account of a **binding**: a
block (:func:`use_workspace`), or the whole process of a channel CLI
(:func:`use_workspace_in_process`).  The block's binding is a
:class:`contextvars.ContextVar`: it follows the calling thread and
every copy of its context, but a plain :class:`threading.Thread` starts
without it, so a thread that must work on the account of the code that
starts it is started through :func:`run_in_workspace`::

    threading.Thread(target=run_in_workspace, args=(current_workspace(), poll)).start()

The task runner binds the run's workspace where the run's SEA builds
its tools, a channel agent keeps the account it was built for and binds
it around each of its tools, and the status probe binds each account it
looks at.  Outside every binding the account is ``"default"``.

The variable is this process's alone: no process it starts is given it
(:func:`kiss.core.processes.child_environ`).  A command of another
task, a shell of the user or a helper that outlives the run would find
a workspace that nothing of its own entered.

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
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from kiss.core import user_context
from kiss.core.locked import locked_call
from kiss.core.processes import WORKSPACE_ENV_VAR

logger = logging.getLogger(__name__)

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

_bound: ContextVar[str] = ContextVar("kiss_channel_workspace", default="")
"""The account of the innermost :func:`use_workspace` block; ``""`` outside every block."""

_process_workspace = ""
"""The account of this process (:func:`use_workspace_in_process`); ``""`` when none was set."""


@contextmanager
def use_workspace(workspace: str) -> Iterator[None]:
    """Run the block for the account *workspace* and give the previous binding back afterwards.

    Blocks nest: inside a block for one account, a block for another
    (``"default"`` included) works on that other account until it ends.

    Args:
        workspace: The account to work on; ``""`` binds nothing, so the
            block keeps the account of the code around it.
    """
    if not workspace:
        yield
        return
    token = _bound.set(workspace)
    try:
        yield
    finally:
        _bound.reset(token)


def run_in_workspace[T](workspace: str, fn: Callable[..., T], *args: Any) -> T:
    """Call ``fn(*args)`` for the account *workspace*; how a thread or a staged callable keeps it.

    Args:
        workspace: The account to work on: what :func:`current_workspace`
            returned where the thread or the callable was created (``""``
            binds nothing).
        fn: What to call.
        *args: Its arguments.

    Returns:
        What *fn* returned.
    """
    with use_workspace(workspace):
        return fn(*args)


def use_workspace_in_process(workspace: str) -> None:
    """Make *workspace* the account of every thread of this process that is in no block.

    A channel CLI works on one account for its whole life: its poll
    loop, its worker threads and the threads its backend starts all read
    that account's credentials.

    Args:
        workspace: The account of the process; ``""`` takes the setting back.
    """
    global _process_workspace
    _process_workspace = workspace


def current_workspace() -> str:
    """Return the account the calling code works on.

    Returns:
        The account of the innermost :func:`use_workspace` block, else
        the process's (:func:`use_workspace_in_process`), else
        ``"default"``.  Never the ``KISS_CHANNEL_WORKSPACE`` variable,
        which is the choice of whatever channel run holds it.
    """
    return _bound.get() or _process_workspace or "default"


def held_workspace() -> str:
    """Return the workspace the calling thread entered and has not exited yet, else ``""``."""
    return str(getattr(_HELD, "private", "") or getattr(_HELD, "workspace", "") or "")


def active_workspace() -> str:
    """Return the workspace a channel's ``tools()`` built on this thread loads.

    Returns:
        The account the calling code is bound to (:func:`use_workspace`,
        :func:`use_workspace_in_process`): a run's staged tools hook is
        bound to the run's workspace on whatever thread the run calls
        it.  Where nothing is bound, for a guest's run the workspace its
        thread entered, for the owner's the exported one; ``"default"``
        when there is none.  A guest's run never reads the exported
        value, which is the choice of a run of the owner.
    """
    bound = _bound.get() or _process_workspace
    if bound:
        return bound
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
