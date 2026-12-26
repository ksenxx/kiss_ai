# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Task-runner mixin for the agent server.

Implements the background-thread task lifecycle: ``_run_task`` (status
broadcasts) and ``_run_task_inner`` (agent invocation, presenting a
worktree the agent left pending, persistence).  Also hosts the
cooperative-stop machinery and the ``ask_user_question`` callback.

Split out of ``server.py`` for organisation.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import math
import os
import queue
import re
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import AbstractContextManager, ExitStack, nullcontext, suppress
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeGuard, cast

from kiss.agents.seas.base.base_sea import BaseSea
from kiss.agents.sorcar import chrome_bridge, projects
from kiss.agents.sorcar.channel_workspace import (
    WORKSPACE_WAIT_TIMEOUT_SECONDS,
    enter_workspace,
    exit_workspace,
    held_workspace,
    run_in_workspace,
    use_workspace,
)
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.cron_agent import is_unattended_text
from kiss.agents.sorcar.fanout_guard import is_review_task as _is_review_task
from kiss.agents.sorcar.git_worktree import strip_worktree_suffix
from kiss.agents.sorcar.persistence import (
    TASK_USAGE_LOCK,
    _add_task,
    _append_chat_event,
    _chat_project,
    _close_thread_db,
    _next_task_parent_among,
    _save_task_extra,
    _save_task_result,
    _set_chat_project,
    _task_user,
)
from kiss.agents.sorcar.run_config import (
    clear_user_budget,
    inherited_keys,
    set_user_budget,
    user_budget,
    valid_budget,
    with_default_budget,
    without_budget_marks,
)
from kiss.agents.sorcar.sea_apply import (
    NO_TOOLS_PROFILE,
    RUN_CONFIG_FIELD,
    apply_sea,
    channel_workspace,
    load_layers,
)
from kiss.agents.sorcar.sea_commands import (
    SeaError,
    _split_slash_command,
    base_prompt,
    base_settings,
    get_command,
    help_text_if_command,
    model_seas,
    run_picked_hook,
    sea_layers,
    slash_command,
)
from kiss.agents.sorcar.sea_files import sea_stem
from kiss.agents.sorcar.sorcar_agent import (
    _notify_subagent_done,
    canonical_tool_profile,
    classification_chooses_prompt,
    endpoint_is_own,
    resolve_tool_profile,
)
from kiss.agents.sorcar.task_classifier import classification_enabled
from kiss.agents.third_party_agents.app_tools import make_app_tools
from kiss.core import config as config_module
from kiss.core import guest, tool_interrupt, user_context
from kiss.core.llm_reply import LLMReply
from kiss.core.locked import _race_delay, locked_call
from kiss.core.models.model import Attachment, framework_flags_over
from kiss.core.models.model_info import (
    _strip_thinking_alias,
    claude_alias_level,
    custom_model_config,
    get_available_models,
    get_default_model,
    is_known_model,
)
from kiss.core.printer import parse_result_yaml
from kiss.core.tool_verdict import Verdict
from kiss.core.user_config import build_model_config, load_config
from kiss.core.utils import is_root_dir
from kiss.server import access, agent_state, drive_home, user_store
from kiss.server.agent_state import AgentState
from kiss.server.browser_tab import BrowserTabService
from kiss.server.json_printer import (
    IdentifiedPrompt,
    JsonPrinter,
    budget_of,
    continued_task_of,
    epoch_of,
    name_prompts,
    origin_of,
    owner_wrote,
    prompt_ids_of,
    reaches_agent,
    run_user,
    sent_as,
    sent_by,
    stamp_event_ts,
    user_of,
)
from kiss.server.tab_registry import TabRegistry

if TYPE_CHECKING:
    from kiss.server.commands import _Sender

logger = logging.getLogger(__name__)

#: The longest ``promptId`` taken from a command: the page mints a
#: UUID (36 characters), and the daemon remembers the ids it took.
_MAX_PROMPT_ID_CHARS = 64


def inject_keyboard_interrupt(tid: int) -> int:
    """Raise ``KeyboardInterrupt`` asynchronously in thread *tid*.

    Single shared wrapper (C-R5) behind :func:`inject_if_owned`, the
    guarded step both the Stop watchdog and the shutdown sweep go
    through (tests patch this name as the injection seam); the
    ``PyThreadState_SetAsyncExc`` call itself lives in
    :func:`kiss.core.tool_interrupt.inject_async_exception`, shared
    with the per-tool-call interrupt.

    Args:
        tid: The target thread's ``ident``.

    Returns:
        The number of thread states modified: ``0`` when *tid* no
        longer names a live thread, ``1`` on success (values above 1
        have already been rolled back).
    """
    return tool_interrupt.inject_async_exception(tid, KeyboardInterrupt)


def inject_if_owned(
    thread: threading.Thread,
    still_owns: Callable[[], bool],
) -> int | None:
    """Inject ``KeyboardInterrupt`` into *thread* unless ownership was lost.

    The one guarded-injection step shared by the Stop watchdog
    (:meth:`_TaskRunnerMixin._force_stop_thread`) and the shutdown
    sweep (``RemoteAccessServer._stop_active_agent_tasks``): the
    ownership guard is evaluated and the interrupt injected under
    :data:`agent_state.STATE_LOCK`, the same lock under which a
    finishing run clears ``state.task_thread`` — so a recycled thread
    ident can never route the interrupt into an unrelated thread, and
    a run already inside its acknowledged-stop cleanup is left alone.

    Args:
        thread: The live worker thread to interrupt.
        still_owns: Ownership guard; ``False`` refuses the injection.

    Returns:
        ``None`` when *still_owns* refused (nothing injected), else the
        :func:`inject_keyboard_interrupt` count (``0`` when the thread
        has already died).
    """
    tid = thread.ident
    if tid is None:  # pragma: no cover — callers only pass started threads
        return 0
    with agent_state.STATE_LOCK:
        if not still_owns():
            return None
        return inject_keyboard_interrupt(tid)


def wait_for_thread_start(
    thread: threading.Thread,
    still_owns: Callable[[], bool],
    deadline: float,
) -> bool:
    """Wait until *thread* has actually started, or ownership is lost.

    ``Thread.join`` raises ``RuntimeError`` on a thread that has not
    started, and ``_cmd_run`` keeps a registered worker unstarted
    while it writes the tab registry and broadcasts ``clear``.  Both
    stop enforcers — the Stop watchdog (:meth:`_force_stop_thread`)
    and the graceful-shutdown sweep
    (``RemoteAccessServer._stop_active_agent_tasks``) — wait through
    this shared primitive before joining or injecting (audit0903 F1).

    With ``_cmd_run``'s start/cancel handshake, a run whose stop or
    shutdown was flagged before its atomic pre-start check never
    starts at all: it is routed through terminal cancellation, whose
    cleanup clears ``state.task_thread`` — dropping ownership and
    ending this wait.

    ``ident`` is read under ``STATE_LOCK``, which ``_cmd_run`` holds
    across ``thread.start()``: CPython publishes a starting thread's
    ``ident`` before its started flag, and ``join`` still raises on a
    thread read in between.

    Args:
        thread: The worker thread captured at stop/shutdown time.
        still_owns: Ownership guard evaluated under
            :data:`agent_state.STATE_LOCK` while waiting; ``False``
            ends the wait (the run was pre-cancelled, finished or
            replaced).
        deadline: ``time.monotonic()`` deadline after which the wait
            gives up.  With the handshake in place the
            give-up is harmless: an accepted stop is still honored by
            ``_cmd_run`` itself, which never starts the thread.

    Returns:
        ``True`` when the thread started; ``False`` when ownership
        dropped or *deadline* passed first.
    """
    while True:
        with agent_state.STATE_LOCK:
            if thread.ident is not None:
                return True
            if not still_owns():
                return False
        if time.monotonic() > deadline:  # pragma: no cover — only by stalling start()
            return False
        time.sleep(0.01)


def _state_owns_thread(
    state: AgentState,
    thread: threading.Thread,
) -> bool:
    """True while *state* still runs *thread* AND has not acknowledged a stop.

    Ownership guard for :meth:`_TaskRunnerMixin._force_stop_thread`'s
    asynchronous ``KeyboardInterrupt`` injection.  Callers evaluate it
    under :data:`agent_state.STATE_LOCK`; the printer bridge clears
    ``state.task_thread`` (and unregisters sub-agent states) under the
    same lock when a run finishes, so a ``False`` here reliably means
    the stop target already finished and *thread* must not be touched.

    A thread that is alive is not necessarily still ignoring the
    stop: once the runner has caught the first interrupt and turned it
    into the stopped result (:meth:`_TaskRunnerMixin._cancel_outcome`
    raises :attr:`AgentState.stop_acknowledged`), the thread is
    persisting the row — SQLite's busy timeout alone allows a 30 s
    wait —, presenting the worktree and broadcasting.  Injecting again
    there aborted that cleanup ("Cleanup interrupted"), so an
    acknowledged stop also answers ``False``.  The post-run cleanup of
    a run whose agent loop ended normally raises the same flag, so a
    Stop clicked while the spinner outlives the agent's last output
    is honoured cooperatively rather than injected.

    A merge is awaited, never stopped: the post-task auto-finalize
    runs ``wt.merge()`` on the task thread itself, claiming
    ``state.is_merging`` / ``state.merge_thread`` under
    :data:`agent_state.STATE_LOCK` (``_handle_worktree_action``), and
    an injection landing inside the stash → checkout → merge → pop
    sequence abandons it midway, leaving the user's repository in a
    state they did not ask for — exactly what the shutdown path's
    ``_await_active_merges`` refuses to do.  While the target thread
    itself holds the merge claim this predicate therefore answers
    ``False``; the run is about to finish on its own.  The guard is
    deliberately limited to ``merge_thread is thread``: a claim held
    by a DIFFERENT thread (a foreign ``is_merging`` holder) must not
    shield a wedged task thread from a legitimate stop.

    Args:
        state: The state object resolved at ``_signal_stop`` time.
        thread: The task thread captured at ``_signal_stop`` time.

    Returns:
        ``True`` when the registry entry is unchanged, still owns
        *thread*, has not yet acknowledged the stop and *thread* is
        not performing the state's merge; ``False`` otherwise.
    """
    return (
        agent_state.agent_states.get(state.task_id) is state
        and state.task_thread is thread
        and not state.stop_acknowledged
        and not (state.is_merging and state.merge_thread is thread)
    )


def _stop_requested(state: AgentState) -> bool:
    """Under ``STATE_LOCK``: whether a stop or shutdown was flagged on *state*."""
    return state.interrupted_by_shutdown or (
        state.stop_event is not None and state.stop_event.is_set()
    )


def _ensure_agent(state: AgentState) -> ChatSorcarAgent:
    """Under ``STATE_LOCK``: *state*'s agent, created on its first run."""
    if state.agent is None:
        state.agent = ChatSorcarAgent("Sorcar")
    return state.agent


def _claim_merge(state: AgentState) -> tuple[bool, threading.Thread | None]:
    """Under ``STATE_LOCK``: claim *state*'s merge for this thread; returns the prior claim."""
    prior = (state.is_merging, state.merge_thread)
    state.is_merging = True
    state.merge_thread = threading.current_thread()
    return prior


def _set_merge_claim(
    state: AgentState,
    merging: bool,
    thread: threading.Thread | None,
) -> None:
    """Under ``STATE_LOCK``: restore the merge claim :func:`_claim_merge` returned."""
    state.is_merging = merging
    state.merge_thread = thread


def _subtask_row(agent: object, row_before_run: str | None) -> str | None:
    """Return the ``task_history`` row the subtask just run allocated, or ``None``.

    ``agent.last_task_id`` keeps naming the previous run's (or
    subtask's) row until a run allocates its own, and ids never
    repeat, so the row is the subtask's only when it changed.  A run
    that failed before allocating (a Stop injected inside
    ``_add_task``, a setup error) leaves it on the previous row.

    Args:
        agent: The agent the subtask ran on.
        row_before_run: ``agent.last_task_id`` read before the subtask ran.

    Returns:
        The subtask's own row id, or ``None`` when it allocated none.
    """
    row_after_run = getattr(agent, "last_task_id", "") or None
    return row_after_run if row_after_run != row_before_run else None


def _drain_queued_followups(state: AgentState) -> tuple[list[str], list[list[Attachment]]]:
    """Under ``STATE_LOCK``: take the queued ``<task>`` follow-ups of *state* and their files.

    The two lists are index-aligned by their one writer,
    ``_route_prompt_to_owner``.
    """
    queued = list(state.queued_followup_tasks)
    state.queued_followup_tasks.clear()
    files = list(state.queued_followup_files)
    state.queued_followup_files.clear()
    return queued, files


def _is_command(text: str) -> bool:
    """True when *text* starts with a registered ``/xxx`` command.

    Called outside ``STATE_LOCK``: an unknown ``/name`` rescans the SEA
    registry (:func:`get_command`).
    """
    parsed = _split_slash_command(text)
    return parsed is not None and get_command(parsed[0]) is not None


def _first_command_index(tasks: list[str]) -> int:
    """Return the index of the first :func:`_is_command` in *tasks*, else ``len(tasks)``."""
    return next((i for i, t in enumerate(tasks) if _is_command(t)), len(tasks))


def _retagged(task: str) -> str:
    """Return queued follow-up *task* as the ``<task>`` message that re-runs it.

    The message is sent to continue the task the follow-up was
    (:func:`continued_task_of`: the one its sender had loaded), by the
    sender of the follow-up (:func:`~kiss.server.json_printer.sent_as`).
    """
    message = f"<task>{task}</task>"
    continued = continued_task_of(task)
    return sent_as(
        IdentifiedPrompt(message, continued_task_id=continued) if continued else message, task,
    )


def _owner_sent(user: str) -> bool:
    """Whether a queued message that *user* sent is the owner's of this machine.

    Judged as ``ServerApi.dispatch`` stamps a command (``isOwner``):
    nobody's and the owner's own address are the owner's, a guest's of
    this machine is not, and any other address (a user of another
    daemon, whose link forwards their commands) only on a machine that
    is signed in nowhere, which serves that daemon's owner.
    """
    return owner_wrote(user, access.viewer_of({"isOwner": True}))


_ROUTING_FIELDS = ("type", "tabId", "chatId", "workDir", "model")
"""The fields of a finished ``run`` command that say where a run goes, not what is asked of it.

All that the re-run of a message another user queued on that run takes
from its command (``TaskRunner._redispatch_leftover_prompts``): the
tab, the chat, and the folder and the model that are then settled for
the message's own sender.
"""


def _own_message(viewer: access.Viewer, epoch: object, message: object) -> bool:
    """Whether the queued *message* is *viewer*'s own, whom a run acts for.

    A guest's own carry the guest's address and the *epoch* that the
    command of the run was stamped with (``userEpoch``): what the
    address sent under another epoch is not this sender's.  The
    owner's are what the owner sent from any connection
    (:func:`_owner_sent`).  The rule by which a running agent is given
    a message (:func:`~kiss.server.json_printer.reaches_agent`), which
    no message of another epoch than the run's is queued for
    (``TaskRunner._removed_user_refusal``, asked where one is admitted).
    """
    user = user_of(message)
    if viewer.owner:
        return _owner_sent(user)
    return viewer.owns(user) and epoch_of(message) == str(epoch or "")


def _drain_followup_subtasks(
    state: AgentState,
    last: bool,
    cut: int | None,
    viewer: access.Viewer,
) -> tuple[list[str], list[list[Attachment]]]:
    """Under ``STATE_LOCK``: take the queued follow-ups the subtask loop can run itself.

    A follow-up that is a ``/xxx`` command must run as a run of its SEA
    (``TaskRunner._apply_sea``), which a subtask of this run cannot be.
    So the drain takes only the first *cut* follow-ups (all of them
    when ``None``), *cut* being :func:`_first_command_index` of an
    earlier snapshot of the queue, which only grows meanwhile; once
    nothing else is left to run (*last* and nothing taken), the rest
    move, re-tagged (:func:`_retagged`), to the tab's
    leftover messages and the queue is closed: ``_release_run_state``
    re-submits them in order as the tab's next runs, and a ``<task>``
    message typed meanwhile follows them there
    (:func:`_pending_message_reruns`).

    Nor can a follow-up that somebody other than *viewer*, whom the
    run acts for, sent (:func:`_own_message`): a task runs as its
    sender, with that user's files, keys and sandbox.  The drain stops
    before the first such follow-up too, which is left with the rest.
    """
    tasks = state.queued_followup_tasks
    epoch = state.sender.get("userEpoch")
    foreign = next(
        (i for i, t in enumerate(tasks) if not _own_message(viewer, epoch, t)), len(tasks),
    )
    cut = foreign if cut is None else min(cut, foreign)
    taken, files = tasks[:cut], state.queued_followup_files[:cut]
    del tasks[:cut]
    del state.queued_followup_files[:cut]
    if last and not taken:
        state.pending_user_messages.extend(_retagged(task) for task in tasks)
        state.pending_user_attachments.extend(state.queued_followup_files)
        tasks.clear()
        state.queued_followup_files.clear()
        state.followup_queue_closed = True
    return taken, files


def _queue_message(state: AgentState | None, message: str) -> None:
    """Under ``STATE_LOCK``: queue *message* on the run of *state* as a message typed into it is.

    Called with what was sent as the answer to a question of the run by
    somebody the run does not act for.  An answer comes through the
    queue of a state, so there is one.
    """
    assert state is not None
    state.pending_user_messages.append(message)
    state.pending_user_attachments.append([])


def _pending_message_reruns(state: AgentState) -> list[tuple[str, list[Attachment]]]:
    """Under ``STATE_LOCK``: *state*'s undrained steering messages as ``(prompt, files)`` re-runs.

    Consecutive plain messages of one sender (a user, under one epoch
    of their stamp) and origin make one prompt of that sender's, joined
    by blank lines in the order they were typed, with
    their files combined, under the ids of them all and the budget of
    the last one sent with a budget
    (:class:`IdentifiedPrompt`); a message of another sender starts a
    re-run of its own, so each is recorded with its sender; a
    ``<task>`` message is a re-run of its own with its own files —
    never joined with a plain one, which ``parse_task_tags`` would then
    drop, and never given another message's files.  The two lists are
    index-aligned by their writers, ``_route_prompt_to_owner`` and
    :func:`_queue_message`.
    """
    reruns: list[tuple[str, list[Attachment]]] = []
    last: tuple[str, str, tuple[bool, bool]] | None = None
    for text, files in zip(
        state.pending_user_messages, state.pending_user_attachments, strict=True
    ):
        tagged = contains_task_tags(text)
        key = (user_of(text), epoch_of(text), origin_of(text))
        if not tagged and key == last:
            prompt, pooled = reruns[-1]
            user, epoch, origin = key
            joined = IdentifiedPrompt(
                f"{prompt}\n\n{text}", (*prompt_ids_of(prompt), *prompt_ids_of(text)),
                "", user, epoch, budget_of(text) or budget_of(prompt), origin,
            )
            reruns[-1] = (joined, pooled + list(files))
        else:
            reruns.append((text, list(files)))
        last = None if tagged else key
    return reruns


def _end_run_before_loop(state: AgentState) -> None:
    """Under ``STATE_LOCK``: end a run that returns before its subtask loop.

    No agent step will run any more, so the follow-up queue is closed:
    from here on a ``<task>`` message must take the plain steering
    path rather than be queued, echoed and silently dropped.  And a
    Stop from here on has nothing left to interrupt: acknowledging it
    up front (as ``_cancel_outcome`` does for a stop caught in the
    loop) keeps the watchdog from injecting ``KeyboardInterrupt`` into
    the persistence, auto-commit and presentation that follow; the
    thread's stop binding still aborts their LLM calls cooperatively.

    A ``/xxx help`` answer, a run refused for want of a model or during
    a merge, and a setup failure all return without the loop, so the
    loop's ``finally`` (:func:`_end_agent_loop`) never runs for them.
    ``<task>`` follow-ups typed since ``_cmd_run`` registered the run
    (the SEA's ``description()`` may block for as long as it likes)
    were accepted "for after the current task"; with no loop to drain
    them they stay queued, each with its own files, for the re-dispatch
    of ``_release_run_state``, which runs them after the tab's leftover
    plain prompt — exactly as if the user had typed them one second
    later — instead of clearing them silently.
    """
    state.followup_queue_closed = True
    state.stop_acknowledged = True


def _end_agent_loop(state: AgentState) -> None:
    """Under ``STATE_LOCK``: end the subtask loop on every path.

    Closes the follow-up queue and acknowledges any stop
    (:func:`_end_run_before_loop`).  A loop that ended normally drained
    its queue; one that a failure or a Stop cut short aborts the
    follow-ups still queued (``_run_task_inner``), so they are dropped
    here rather than handed to the re-dispatch of
    ``_release_run_state``.
    """
    _end_run_before_loop(state)
    state.queued_followup_tasks.clear()
    state.queued_followup_files.clear()


def _end_run(state: AgentState, end: Callable[[AgentState], None]) -> None:
    """Run *end* under ``STATE_LOCK``, again while a Stop's interrupt lands in the call.

    *end* (:func:`_end_agent_loop` or :func:`_end_run_before_loop`)
    acknowledges the stop, and the watchdog injects under this lock
    while the stop is unacknowledged (:func:`inject_if_owned`): an
    interrupt injected just before is raised on this thread as it
    takes the lock, before *end* has run.  Raised out of the caller it
    skipped what the acknowledgement precedes: the end-of-loop cleanup
    of ``_run_task_inner`` (the row's result, the terminal event, a
    sub-agent's ``subagentDone``) or the failure ``result`` of
    ``_run_task``.  The run has ended either way, so the interrupt has
    nothing left to stop; each repeat consumes one injection and none
    follows once *end* has run.
    """
    while True:
        try:
            locked_call(agent_state.STATE_LOCK, end, state)
            return
        except KeyboardInterrupt:
            continue


def _stop_interrupt_wrapped(exc: BaseException, state: AgentState) -> bool:
    """True when *exc* wraps the run-cancelling ``KeyboardInterrupt``.

    The untrusted-code loader (:func:`apply_sea`) executes
    caller-supplied Python on the task thread and converts EVERY raise
    — ``BaseException`` included — into its diagnostic error type.  The
    asynchronous ``KeyboardInterrupt`` the Stop watchdog (or the
    shutdown path) injects while such a getter runs therefore surfaced
    as an ``SeaError``: the run was reported
    ``"Task failed: ... KeyboardInterrupt"`` instead of stopped, and
    with :meth:`_TaskRunnerMixin._cancel_outcome` never called the
    stop stayed unacknowledged, so the watchdog's retry could land a
    second interrupt in the result broadcasting.

    A cancellation is recognised by BOTH halves, so neither kind of
    event is mislabelled:

    * a stop was actually requested on *state* — its stop event is
      set, or the shutdown flag is raised — AND
    * a ``KeyboardInterrupt`` sits in *exc*'s cause/context chain.

    A user script that raises ``KeyboardInterrupt`` on its own, with
    no stop pending, stays a task error (the loader's documented
    contract); a script failure that merely coincides with a pending
    stop is reported as the stop the user asked for.

    Args:
        exc: The exception a run step raised.
        state: The run's registered agent state.

    Returns:
        ``True`` when the run should be treated as cancelled.
    """
    if not locked_call(agent_state.STATE_LOCK, _stop_requested, state):
        return False
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        if isinstance(cur, KeyboardInterrupt):
            return True
        seen.add(id(cur))
        cur = cur.__cause__ or cur.__context__
    return False


def _is_cancellation(exc: BaseException, state: AgentState) -> bool:
    """True when *exc* is the run's cancellation: a bare or wrapped ``KeyboardInterrupt``.

    The bare interrupt is the stop (or shutdown) injected into the
    task thread; the wrapped form is the same interrupt converted by the
    SEA loader into its diagnostic error (:func:`_stop_interrupt_wrapped`).

    Args:
        exc: The exception a run step raised.
        state: The run's registered agent state.
    """
    return isinstance(exc, KeyboardInterrupt) or _stop_interrupt_wrapped(exc, state)


def build_task_extra_payload(
    *,
    model: str,
    work_dir: str,
    version: str,
    tokens: int,
    cost: float,
    steps: int,
    is_parallel: bool,
    start_ms: int,
    end_ms: int,
) -> dict[str, object]:
    """Build the persisted ``task_history.extra`` payload for a completed task.

    Strips the ``.kiss-worktrees/kiss_wt-<slug>`` suffix from *work_dir*
    so the persisted path is the user-visible workspace folder rather
    than an ephemeral worktree directory that would vanish on merge or
    discard.

    Args:
        model: Model name used for the task.
        work_dir: Working directory the task ran from.  Worktree paths
            are stripped to their parent repo.
        version: KISS version string.
        tokens: Total tokens consumed by the agent.
        cost: Total budget consumed by the agent (USD).
        steps: Total agent steps taken.
        is_parallel: Whether parallel sub-agents were enabled.
        start_ms: Agent start timestamp in milliseconds since epoch.
        end_ms: Agent end timestamp in milliseconds since epoch.

    Returns:
        Dict ready to pass to ``_save_task_extra``.
    """
    return {
        "model": model,
        "work_dir": strip_worktree_suffix(work_dir),
        "version": version,
        "tokens": tokens,
        "cost": cost,
        "steps": steps,
        "is_parallel": is_parallel,
        "startTs": start_ms,
        "endTs": end_ms,
    }


def _picker_model(seas: list[BaseSea], picker: Path) -> str:
    """Return the real model a run submitted under a model-picker SEA names.

    The picker's own ``model`` setting, else the default model: the run
    must name a real model even when no SEA sets one, and when a SEA
    blanks ``model`` back to ``""`` ("the tab's pick", which is the
    picker entry itself).
    """
    settings = base_settings([next(sea for sea in seas if sea.path == picker)])
    return str(settings.get("model") or get_default_model())


def _client_task_id_of(cmd: dict[str, Any]) -> str:
    """Return the client-stamped ``taskId`` of a ``run`` command, or ``""``.

    A client may stamp a ``run`` with a per-submission ``taskId``
    (a UUID it minted just before sending) so its dispatcher can filter
    stale ``status`` events from a prior task.  r3-vscode-H1: non-string
    payloads (list, dict, bool, int) are rejected so they never flow
    into the ``status`` envelope echo where they would be compared by
    ``str ==`` against UUID strings on the client.

    Args:
        cmd: The ``run`` command dict.

    Returns:
        The non-empty string ``taskId``, or ``""`` when absent, empty,
        or not a string.
    """
    raw = cmd.get("taskId", "")
    return raw if isinstance(raw, str) else ""


def _run_key(run_token: str) -> str:
    """Return the key of the run *run_token* names: the last 16 digits of its row ids."""
    return hashlib.sha256(run_token.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def _run_row_id(run_token: str, block: int) -> str:
    """Return a new ``task_history`` row id for ``<task>`` block *block* of a run.

    The blocks of a prompt run one after the other, each under a row of
    its own, and no column of a row names the run.  Its id does: 12
    random digits, the block's index (4 digits), the run's key
    (:func:`_run_key`).  A client that lost its connection is answered
    from the rows found that way (:func:`_rows_of_run`), whatever the
    daemon still remembers of the run.  The random digits come first:
    ids are abbreviated to their head, and a token used twice still
    gets distinct ids.

    Args:
        run_token: The client's token of the run (the ``taskId`` of its
            ``run``); ``""`` for a run no client can name, whose rows
            get plain random ids.
        block: The block's index in the run, from 0.
    """
    row_id = uuid.uuid4().hex
    if not run_token:
        return row_id
    return f"{row_id[:12]}{min(block, 0xFFFF):04x}{_run_key(run_token)}"


def _block_digits(row_id: str) -> str:
    """Return the block-index digits of a row id made by :func:`_run_row_id`."""
    return row_id[12:16]


_END_EVENT_TYPES = frozenset({"task_done", "task_error", "task_stopped", "task_interrupted"})
"""The types of the event that ends a block's transcript (``_persist_subtask_row``)."""


def _run_goes_on(events: list[dict[str, Any]]) -> bool:
    """Return whether a row's transcript *events* does not say its run ended with that block.

    A run that is over returned what its last block did.  A daemon that
    died before then leaves a block that returned as the newest row of
    a run that never finished, and what that block returned must not
    pass for the run's result.  The block's end event tells them apart.
    It is written once the run knows what comes after the block (a
    ``<task>`` follow-up queued while the block ran is taken first),
    and says so when the run goes on (``run_continues``; a block that
    fails or is stopped ends the run).  A block without one did not get
    that far: the daemon died in it, or it is still running.

    Args:
        events: The row's transcript.
    """
    ends = [event for event in events if event.get("type") in _END_EVENT_TYPES]
    return not ends or any(event.get("run_continues") for event in ends)


def _run_keys(named: str) -> tuple[str, str]:
    """Return the keys of the runs *named* can name: as a row of the run, and as its token.

    A client back from a lost connection names its run by the last row
    it saw of it, or by its token while it saw none.  The two look
    alike (a client mints its token as a row id is minted), so *named*
    is read as both.
    """
    return named[16:], _run_key(named)


def _rows_of_run(rows: list[str], named: str) -> list[str]:
    """Return the ids among *rows* of the run *named* names, in block order.

    Args:
        rows: ``task_history`` row ids (those of the run's chat).
        named: A row of the run, or the run's token (:func:`_run_keys`).
    """
    keys = _run_keys(named)
    return sorted((row for row in rows if row[16:] in keys), key=_block_digits)


def _prompt_of(cmd: dict[str, Any]) -> Any:
    """Return the ``prompt`` of a ``run`` / ``appendUserMessage`` command with its ids.

    The chat page stamps each prompt with a ``promptId``; the re-run of
    the messages a finished run left undrained stands for all of theirs
    (``promptIds``, set by ``_redispatch_leftover_prompts``).  A text
    sent under ids comes back as an :class:`IdentifiedPrompt`, so every
    answer about it can name them (``name_prompts``); anything else
    comes back as it was sent.  An id is a UUID the page minted: a
    value that is no short string is not one, and is not echoed.  A
    text also remembers its sender (``user`` and ``userEpoch``, the
    stamps of ``ServerApi.dispatch``;
    :func:`~kiss.server.json_printer.sent_by`), whether the launch was
    automatic or scheduled (:func:`~kiss.server.json_printer.origin_of`),
    and the budget its sender set by hand: the ``maxBudget`` of an
    ``appendUserMessage``, which the page's Task Info writes, and of a
    ``run`` that marks it as the user's
    (:func:`~kiss.agents.sorcar.run_config.user_budget`).

    Args:
        cmd: The command dict.

    Returns:
        The command's ``prompt`` (``""`` when absent).
    """
    prompt = cmd.get("prompt", "")
    raw = cmd.get("promptIds") or [cmd.get("promptId")]
    ids = tuple(
        i
        for i in (raw if isinstance(raw, list) else [])
        if isinstance(i, str) and 0 < len(i) <= _MAX_PROMPT_ID_CHARS
    )
    budget = (
        valid_budget(cmd.get("maxBudget"))
        if cmd.get("type") == "appendUserMessage"
        else user_budget(cmd)
    )
    user, epoch = cmd.get("user"), cmd.get("userEpoch")
    origin = (bool(cmd.get("automatic")), bool(cmd.get("cronJob")))
    return sent_by(
        IdentifiedPrompt(prompt, ids, max_budget=budget, origin=origin)
        if (ids or budget is not None or any(origin)) and isinstance(prompt, str)
        else prompt,
        user if isinstance(user, str) else "", epoch if isinstance(epoch, str) else "",
    )


def _sender_stamps(cmd: dict[str, Any]) -> dict[str, Any]:
    """Return the stamps of *cmd* that say who sent it, as ``AgentState.sender`` keeps them.

    ``user``, ``isOwner`` and ``userEpoch`` (``ServerApi._stamp_sender``),
    each only where the command has it: a command with none of them,
    which the daemon built itself, gives ``{}``.
    """
    return {key: cmd[key] for key in ("user", "isOwner", "userEpoch") if key in cmd}


def _continued_task_named(cmd: dict[str, Any]) -> str:
    """Return the task the page says the sender of *cmd* had loaded, else ``""``.

    The wire field ``continueTaskId`` of a ``run`` or an
    ``appendUserMessage`` command: the ``task_history.id`` a CHATS
    click showed in the tab without asking the daemon (the page only
    scrolled to it), which the task the command starts continues.

    Args:
        cmd: The command dict.

    Returns:
        The task id, or ``""`` when the command names none.
    """
    named = cmd.get("continueTaskId")
    return named if isinstance(named, str) else ""


def _staged_hook(cmd: dict[str, Any], key: str) -> Any:
    """Return the SEA hook ``apply_sea`` staged on a ``run`` command, or ``None``.

    The hook fields (``systemPromptHook``, ``toolsHook``, ``llmCallHook``,
    ``toolCallHook``, ``llmResponseHook``) hold the SEA's bound methods and never travel the
    wire as callables, so a (buggy or malicious) client that sends one as
    a JSON value must not crash the executor: anything non-callable means
    "no hook".  The caller declares the hook's precise signature.

    Args:
        cmd: The ``run`` command dict.
        key: The wire field name of the hook.

    Returns:
        The staged callable, or ``None``.
    """
    value = cmd.get(key)
    return value if callable(value) else None


def _parent_extra_tools(parent_task_id: str) -> list[Callable[..., Any]]:
    """Return the extra tools of the running task *parent_task_id*.

    A ``run_agent`` sub-task dispatched in path mode inherits the
    calling task's system prompt; these are the tools that prompt
    refers to — the ``tools()`` of the parent's agent
    script and those the parent inherited itself, which the parent
    agent keeps as ``_extra_tools`` for the duration of its run.  The
    parent is found in this daemon's state registry by its persisted
    task id.  ``SorcarAgent.perform_task`` adds them after the
    sub-task's own toolset, skipping names it already has.

    Args:
        parent_task_id: The calling task's id (wire field
            ``parentTaskId``); empty or unknown yields nothing.

    Returns:
        A new list of the parent's extra tool callables (possibly empty).
    """
    parent_state = agent_state.get(parent_task_id)
    parent_tools = getattr(getattr(parent_state, "agent", None), "_extra_tools", None)
    if not isinstance(parent_tools, list):
        return []
    return [tool for tool in parent_tools if callable(tool)]


def _parent_isolated_repos(parent_task_id: str) -> dict[Path, Path]:
    """Repository root -> worktree directory of the calling task's worktrees.

    A ``run_agent`` sub-task must not create a worktree for a
    repository its calling task (or any ancestor: the parent's map
    includes what it inherited) has already isolated; the child edits
    the ancestor's worktree instead and the ancestor merges it
    (:meth:`SorcarAgent.inherit_worktrees`).

    Args:
        parent_task_id: The calling task's id (wire field
            ``parentTaskId``); empty or unknown yields nothing.

    Returns:
        The calling agent's :meth:`SorcarAgent.isolated_repos`,
        or ``{}``.
    """
    parent_state = agent_state.get(parent_task_id)
    isolated = getattr(getattr(parent_state, "agent", None), "isolated_repos", None)
    if not callable(isolated):
        return {}
    repos = isolated()
    return dict(repos) if isinstance(repos, dict) else {}


def _inherited_isolated_repos(cmd: dict[str, Any], parent_task_id: str) -> dict[Path, Path]:
    """The repositories a sub-task must not isolate again, from both sources.

    The wire field ``isolatedRepos`` (``daemon_client.run``'s
    ``isolated_repos``: the calling agent's map at dispatch time, the
    only source for a caller running outside the daemon) merged with
    the live map of the registered calling task, which may have
    grown since the dispatch.

    Args:
        cmd: The ``run`` command.
        parent_task_id: The calling task's id, or empty.

    Returns:
        Repository root -> worktree directory.
    """
    wire = cmd.get("isolatedRepos")
    inherited: dict[Path, Path] = {}
    if isinstance(wire, dict):
        for repo, wt_dir in wire.items():
            if isinstance(repo, str) and isinstance(wt_dir, str) and repo and wt_dir:
                inherited[Path(repo)] = Path(wt_dir)
    inherited.update(_parent_isolated_repos(parent_task_id))
    return inherited


def coerce_budget_override(raw: object) -> float | None:
    """Coerce a wire ``maxBudget`` override to a valid spend cap.

    The per-task budget override arrives straight off the JSON wire.
    Python's ``json`` module parses and emits ``NaN``/``Infinity``, and
    both budget enforcement sites compare spend with ``>= max_budget``
    which is always ``False`` for ``NaN`` — silently disabling the cap.
    Configuration-level code already rejects non-finite budgets, so this
    override path must apply the same guard: only a finite, non-boolean
    number is accepted; anything else returns ``None`` so the caller
    falls back to the configured budget.

    Args:
        raw: The raw ``maxBudget`` value from the ``run`` command.

    Returns:
        The finite budget as a ``float``, or ``None`` when *raw* is
        missing, a bool, non-numeric, or non-finite.
    """
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    try:
        value = float(raw)
    except OverflowError:
        # A JSON-valid integer too large for a C double (json accepts
        # thousands of digits) must degrade to the configured budget,
        # not crash the task.
        return None
    if not math.isfinite(value):
        return None
    return value


def decode_attachments(raw: object) -> list[Attachment] | None:
    """Decode the ``attachments`` field of a submit command.

    Each entry carries base64 ``data`` and the ``mimeType`` the browser
    reported.  :meth:`Attachment.from_bytes` transcodes an iPhone camera HEIC
    into JPEG on the way through: the webapp already does that in the browser,
    but a client whose engine cannot decode HEIC still uploads the raw photo,
    and the OpenAI and Anthropic vision APIs reject ``image/heic``.

    Args:
        raw: The command's ``attachments`` value, normally a list of dicts.

    Returns:
        The decoded attachments, or ``None`` when there are none to send.
    """
    entries = _attachment_entries(raw)
    if entries is None:
        return None
    out = [a for a in map(decode_attachment, entries) if a is not None]
    return out or None


def _attachment_entries(raw: object) -> list[Any] | None:
    """Return *raw* when it is a list, else ``None``.

    Any other value is logged as malformed, except ``None``: that is
    the field of a ``submit`` that carried none.
    """
    if isinstance(raw, list):
        return raw
    if raw is not None:
        logger.warning(
            "Ignoring malformed attachments field of type %s",
            type(raw).__name__,
        )
    return None


def decode_attachment(att: object) -> Attachment | None:
    """Decode one wire entry of an ``attachments`` list.

    Args:
        att: The entry, normally a dict with base64 ``data`` and
            ``mimeType``.

    Returns:
        The attachment, or ``None`` for a malformed entry (logged): a
        shape :func:`_well_formed_attachment` rejects, or ``data``
        that is not base64.  Its ``path`` is the entry's
        (:func:`_wire_path`).
    """
    if not _well_formed_attachment(att):
        logger.warning("Skipping malformed attachment of type %s", type(att).__name__)
        return None
    try:
        data = base64.b64decode(att.get("data", ""))
    except ValueError:
        logger.warning("Skipping malformed attachment", exc_info=True)
        return None
    decoded = Attachment.from_bytes(data, att.get("mimeType", "application/octet-stream"))
    decoded.path = _wire_path(att)
    return decoded


_MAX_WIRE_PATH_CHARS = 4096
# A character that could end or split the line the path is written in.
_LINE_BREAKING = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")


def _wire_path(att: dict[str, Any]) -> str:
    """Return the ``path`` of wire entry *att*: the file it is a copy of.

    The page names the file a dragged-in attachment was read from, on
    the machine the task runs on.  The path is only repeated to the
    agent (nothing reads it), so a usable one is an absolute path of
    at most 4096 characters with no control character; any other value
    (an older client's entry has none) is no path, never a malformed
    attachment.

    Args:
        att: A well-formed wire entry (:func:`_well_formed_attachment`).

    Returns:
        The path, or ``""`` when the entry names no usable one.
    """
    path = att.get("path")
    if (
        isinstance(path, str)
        and len(path) <= _MAX_WIRE_PATH_CHARS
        and os.path.isabs(path)
        and not _LINE_BREAKING.search(path)
    ):
        return path
    return ""


class PendingAttachment(Attachment):
    """A file queued on a running task, decoded by the thread that uses it.

    ``_cmd_run`` and ``_cmd_append_user_message`` queue a message on the
    task that owns its tab under ``STATE_LOCK``: choosing the owner and
    queueing must be one step, or a Stop or a finishing task slips
    between them.  Decoding cannot happen there (a HEIC transcode takes
    hundreds of milliseconds and the lock serializes every task
    thread), so the wire entry is kept as it came and decoded on the
    first read of ``data`` or ``mime_type``: by the agent thread's
    pre-step drain, the follow-up subtask, or the leftover re-dispatch,
    all off the lock.  ``pending_attachments`` drops entries of the
    wrong shape up front; one whose base64 still fails decodes to an
    empty attachment rather than failing that later reader.
    """

    def __init__(self, raw: dict[str, Any]) -> None:
        self._raw = raw
        # A class attribute (the field's default) would hide it from ``__getattr__``.
        self.path = _wire_path(raw)

    def __getattr__(self, name: str) -> Any:
        if name not in ("data", "mime_type"):
            raise AttributeError(name)
        att = decode_attachment(self._raw) or Attachment(b"", "application/octet-stream")
        self.data, self.mime_type = att.data, att.mime_type
        return getattr(self, name)


def pending_attachments(raw: object) -> list[Attachment] | None:
    """Wrap a submit command's ``attachments`` for a running task's queue.

    Nothing is decoded (see :class:`PendingAttachment`), so the caller
    may hold ``STATE_LOCK``.

    Args:
        raw: The command's ``attachments`` value, normally a list of dicts.

    Returns:
        The pending attachments, or ``None`` when there are none to send.
    """
    entries = _attachment_entries(raw)
    if entries is None:
        return None
    out: list[Attachment] = [
        PendingAttachment(att) for att in entries if _well_formed_attachment(att)
    ]
    if len(out) < len(entries):
        logger.warning("Skipping %d malformed attachment(s)", len(entries) - len(out))
    return out or None


def wire_entries(files: object) -> list[dict[str, Any]]:
    """Return the wire entries of *files*: a command's ``attachments`` or a queued message's.

    What a transcript shows of the files a message was sent with is
    built from their wire entries (``JsonPrinter.sent_file_previews``):
    an entry names its file, which the decoded :class:`Attachment`
    does not.  Only the entries the agent is given are returned, the
    ones :func:`pending_attachments` keeps.  Nothing is decoded, so the
    caller may hold ``STATE_LOCK``.

    Args:
        files: The ``attachments`` value of a command, or the files
            queued with a message (:class:`PendingAttachment`).

    Returns:
        The entries, in order; ``[]`` when *files* is no list.
    """
    entries: list[dict[str, Any]] = []
    for att in files if isinstance(files, list) else ():
        if isinstance(att, PendingAttachment):
            entries.append(att._raw)
        elif _well_formed_attachment(att):
            entries.append(att)
    return entries


def _sent_name(att: Attachment) -> str:
    """Return the file name *att* was sent under, ``""`` when its wire entry names none."""
    name = att._raw.get("name") if isinstance(att, PendingAttachment) else ""
    return name if isinstance(name, str) else ""


def _well_formed_attachment(att: object) -> TypeGuard[dict[str, Any]]:
    """True when *att* has the shape ``decode_attachment`` can decode (an O(1) check)."""
    return (
        isinstance(att, dict)
        and isinstance(att.get("data", ""), (str, bytes))
        and isinstance(att.get("mimeType", ""), str)
    )


def parse_task_tags(text: str) -> list[str]:
    """Parse ``<task>...</task>`` tags from *text* and return individual tasks.

    When the input contains one or more ``<task>`` blocks with non-empty
    content, each block's content is returned as a separate list element.
    If no valid ``<task>`` blocks are found (or all are empty/whitespace),
    the original *text* is returned as a single-element list so that
    callers can always iterate without special-casing.

    Args:
        text: Input text potentially containing ``<task>...</task>`` tags.

    Returns:
        List of task strings.  Always contains at least one element.
    """
    tasks = [t for t in _task_tag_blocks(text) if t]
    return tasks if tasks else [text]


def _task_tag_blocks(text: str) -> list[str]:
    """Return the stripped contents of every ``<task>...</task>`` block.

    Equivalent to ``re.findall(r"<task>(.*?)</task>", text, re.DOTALL)``
    but linear: the lazy regex rescanned to the end of the text for
    every unclosed opener, which is quadratic on pasted input that
    repeats ``<task>`` (and ``re`` holds the GIL while scanning).
    """
    blocks: list[str] = []
    cursor = 0
    while True:
        start = text.find("<task>", cursor)
        if start == -1:
            return blocks
        end = text.find("</task>", start + len("<task>"))
        if end == -1:
            return blocks
        blocks.append(text[start + len("<task>") : end].strip())
        cursor = end + len("</task>")


def contains_task_tags(text: str) -> bool:
    """True when *text* carries at least one non-empty ``<task>`` block.

    Used by the command handlers to decide how to treat a message the
    user sends while a task is running: a plain message is injected
    into the live agent's conversation as a steering instruction,
    whereas a ``<task>...</task>`` list is queued on the state's
    ``queued_followup_tasks`` and executed one-by-one as additional
    sequential subtasks once the current task finishes.

    Args:
        text: The user message to inspect.

    Returns:
        ``True`` when :func:`parse_task_tags` would return the tagged
        blocks rather than falling back to the whole text.
    """
    return any(_task_tag_blocks(text))


def _seed_tool_profile(raw_profile: object) -> str | None:
    """Return a run's tool profile for the classification pre-seeded before it.

    Args:
        raw_profile: The run command's ``toolProfile`` field.

    Returns:
        The profile as :func:`canonical_tool_profile` names it, or
        ``None`` for a name the run is about to reject: that run fails
        with the diagnostic once it is set up to report it, and has no
        prompt to classify for.
    """
    try:
        return canonical_tool_profile(raw_profile if isinstance(raw_profile, str) else "")
    except ValueError:
        return None


def _zero_usage_counters(agent: Any) -> None:
    """Zero *agent*'s usage counters before one of its runs.

    ``RelentlessAgent.run`` zeroes ``budget_used`` /
    ``total_tokens_used`` / ``total_steps`` in its ``_reset`` before it
    does anything else, so the counters read once ``run()`` returns or
    raises are that run's OWN usage.  The runner used to subtract a
    baseline captured before the call instead — a baseline the reset
    had already discarded — which recorded every subtask after the
    first (and every run on an agent reused from the tab's previous
    task) as ``max(0, own - previous)``.  Zeroing here as well covers
    the runs that never reach ``_reset`` (a worktree setup or
    SEA failure on a reused agent), whose failure banner would
    otherwise carry the previous run's numbers.

    The agent is reset through its ``reset_usage()`` — ONE atomic
    store (``RelentlessAgent``'s ledger swap, ``KISSAgent``'s usage
    snapshot), so a server-thread attribution racing this reset (a
    background ``run_agent`` job's fold, a side channel's spend)
    lands wholly before or wholly after it, never as a mixed state.
    Zeroing the three counter properties one by one instead tears:
    the racing attribution could land between two of the stores and
    leave an impossible mix (e.g. zero budget with pre-reset tokens).

    Args:
        agent: The agent about to run; attributes are set outright,
            so an agent that has not run yet is handled too.
    """
    agent.reset_usage()
    agent.step_count = 0


def _subtask_metrics(agent: object) -> tuple[int, float, int]:
    """Return a finished run's ``(tokens, cost, steps)`` usage.

    Reads the counters ``RelentlessAgent.run`` zeroes at its start (see
    :func:`_zero_usage_counters`), so the values are the run's own.
    Every read is defensive (``getattr`` with a zero default) so a
    nulled agent yields zeros.

    RelentlessAgent-derived agents accumulate completed steps into
    ``total_steps`` and leave ``step_count`` at 0; plain agents do the
    opposite.  The step count therefore falls back to ``step_count``
    when ``total_steps`` is 0.

    A ``RelentlessAgent``-derived agent is read through ONE
    ``usage_snapshot()`` call so the triple is coherent: three
    separate property reads can tear across a concurrent attribution
    (a background ``run_agent`` job's fold, a side channel's spend),
    and this helper's output is persisted (task-history extras) and
    broadcast (failure result), so a torn read is never repaired.  The
    per-attribute fallback serves plain agent-shaped objects without
    the method.

    Args:
        agent: The (possibly ``None``) agent to read counters from.

    Returns:
        ``(tokens, cost, steps)``; used for the persisted ``extra``
        payload and the failure ``result`` banner alike, so the two
        can never disagree.
    """
    snapshot = getattr(agent, "usage_snapshot", None)
    if callable(snapshot):
        cost, tokens, steps = cast("tuple[float, int, int]", snapshot())
        steps = int(steps or 0) or int(getattr(agent, "step_count", 0) or 0)
        return int(tokens or 0), float(cost or 0.0), steps
    tokens = int(getattr(agent, "total_tokens_used", 0) or 0)
    cost = float(getattr(agent, "budget_used", 0.0) or 0.0)
    steps = int(getattr(agent, "total_steps", 0) or 0) or int(
        getattr(agent, "step_count", 0) or 0,
    )
    return tokens, cost, steps


def _result_event(text: str, *, success: bool, agent: object = None) -> dict[str, Any]:
    """Return an unaddressed terminal ``result`` event.

    Args:
        text: The result text shown to the user.
        success: The run's verdict.
        agent: The agent whose usage the event carries; ``None`` for a
            run that never ran one (zero usage).

    Returns:
        The event without ``tabId``/``taskId``; the caller addresses it.
    """
    tokens, cost, steps = _subtask_metrics(agent)
    return {
        "type": "result",
        "text": text,
        "success": success,
        "total_tokens": tokens,
        "cost": f"${cost:.4f}",
        "cost_usd": cost,
        "step_count": steps,
    }


def _save_subtask_extra(
    state: AgentState,
    task_id: str | None,
    model: str,
    work_dir: str,
    start_ms: int,
    end_ms: int,
) -> None:
    """Under ``TASK_USAGE_LOCK``: save a finished row's ``extra`` payload from the agent's
    metrics."""
    from kiss.core._version import __version__

    tokens, cost, steps = _subtask_metrics(state.agent)
    _race_delay()  # test hook: widens the snapshot-to-save window
    _save_task_extra(
        build_task_extra_payload(
            model=model,
            work_dir=work_dir,
            version=__version__,
            tokens=tokens,
            cost=cost,
            steps=steps,
            is_parallel=state.use_parallel,
            start_ms=start_ms,
            end_ms=end_ms,
        ),
        task_id=task_id,
    )


def _in_context_of(viewer: access.Viewer) -> bool:
    """Whether the calling thread runs for *viewer*: in that guest's context, in none for the owner.

    Args:
        viewer: Who a command acts for.
    """
    current = user_context.current()
    if viewer.owner:
        return current is None
    return current is not None and current.user == viewer.user


def _run_folder(viewer: access.Viewer, requested: str) -> str:
    """Return the folder a task of *viewer* works in when it asks for *requested*.

    The owner's is *requested*, or ``''`` where that is a folder of
    another user of this machine that was not shared with the owner
    (:func:`kiss.core.guest.another_users`; never in an installation
    with one user): the caller then takes the daemon's work folder.  A
    guest's is *requested* when it is in
    the guest's home or shared with the guest in full mode, else the
    work folder of the guest's home (:func:`kiss.core.guest.work_dir`,
    which reads the guest context of the calling thread).  Blocking for
    a guest (reads the history).

    A caller asks about the folder that was named for the task, not
    about the daemon's: for no folder the owner's answer is ``''`` (the
    caller takes the daemon's, which the owner chose) and a guest's is
    the work folder of the guest's home, also where the guest may work
    in the daemon's.

    Args:
        viewer: Who the task acts for.
        requested: The folder asked for; may be empty.
    """
    if viewer.owner:
        return "" if requested and guest.another_users(requested) else requested
    return guest.work_dir(requested, access.shared_folders(viewer))


class _TaskRunnerMixin:
    """Task-lifecycle methods (run, stop, user-question callback)."""

    if TYPE_CHECKING:
        printer: JsonPrinter
        browser_tabs: BrowserTabService
        work_dir: str
        _state_lock: threading.RLock
        _admission: object
        _default_model: str
        _tab_chat_views: dict[str, str]
        _tab_opened_task_ids: dict[str, str]
        tab_registry: TabRegistry

        def _tab_model(self, tab_id: str) -> str: ...
        def _guest_default_model(self, tab_id: str) -> str: ...
        def _tab_viewer(self, tab_id: str) -> access.Viewer: ...
        def revoke(self, grantee: str | None = None) -> None: ...
        def _end_void_writes(self) -> None: ...
        def _publish_chat_project(
            self,
            chat_id: str,
            project_id: str,
            *,
            left: str = "",
            global_events: bool = False,
            move_id: str = "",
        ) -> None: ...
        def _registry_update_tab(
            self,
            tab_id: str,
            *,
            chat_id: str | None = None,
            title: str | None = None,
            work_dir: str | None = None,
            scope_work_dir: str | None = None,
            task_id: str | None = None,
            create: bool = False,
            by_run: bool = False,
            if_generation: int | None = None,
            published: list[int] | None = None,
        ) -> int: ...
        def _shown_view_locked(self, tab_id: str) -> tuple[str, str]: ...
        def _launching_tab_headless(self, tab_id: str, state: AgentState) -> bool: ...
        def _headless_client_task(self, tab_id: str, state: AgentState) -> str: ...
        def _dispose_if_closed(self, tab_id: str) -> None: ...
        def _cmd_run(self, cmd: dict[str, Any]) -> None: ...
        def _refuse_run(
            self, tab_id: str, text: str, lost: str = "", cmd: dict[str, Any] | None = None,
        ) -> None: ...
        def _sender(self, cmd: dict[str, Any]) -> _Sender: ...
        def _broadcast_run_notice(self, cmd: dict[str, Any], tab_id: str) -> None: ...
        def _broadcast_early_files(self, cmd: dict[str, Any], tab_id: str) -> None: ...
        def _refuse_unanswered_prompts(self, tab_id: str, prompts: list[str]) -> None: ...
        def _shown_own_state_locked(self, tab_id: str) -> AgentState | None: ...
        def _printer_cleanup_tab(
            self, tab_id: str, keep_task_id: str = "", headless: bool = False,
        ) -> None: ...
        def _replay_session(
            self,
            chat_id: str,
            tab_id: str = "",
            task_id: str | None = None,
            conn_id: str = "",
            replay_id: str = "",
            recovery: bool = False,
            lazy: bool = False,
            marker: dict[str, Any] | None = None,
            compact: bool = False,
            refresh: bool = False,
        ) -> None: ...
        def _broadcast_replay_status(
            self,
            tab_id: str,
            replay_scope: dict[str, Any],
            chat_id: str = "",
            task_id: str = "",
            recovery: bool = False,
            admissions: int | None = None,
        ) -> None: ...
        def _present_pending_worktree(
            self,
            tab_id: str,
            *,
            announce_discard: bool = False,
        ) -> bool: ...
        def _refresh_files_after_task(self, work_dir: str = "") -> None: ...

    def _picker_sea(self, cmd: dict[str, Any]) -> tuple[str, Path] | None:
        """Return the model-picker SEA a run's model names, if any.

        A SEA whose ``register_as_model()`` returns ``True`` (``autorouter``,
        ``bestrouter``; :func:`kiss.agents.sorcar.sea_commands.model_seas`)
        is offered in the model picker under its command name.  When the
        run's model — the wire field ``model``, else the tab's pick (the
        same lookup ``_run_task_inner`` makes) — is such an entry, the
        SEA becomes the OUTERMOST layer of the run (``load_layers(cmd,
        base=...)``): a run naming no ``seaPath`` runs the picker SEA
        itself; a run naming one (a ``run_agent`` child, the ``/ask``
        side channel, a ``/xxx`` slash command) runs its own SEA on top
        of the picker's, keeping the picker's model and routing
        protocol.  ``_apply_sea`` then rewrites ``model`` to the model
        the picker's ``model`` setting names (else the default model),
        so the run, its history row and its sub-agents all name a real
        model.

        Args:
            cmd: The ``run`` command.

        Returns:
            ``(picked_name, sea_path)`` — the model the run was
            submitted with and the SEA file — or ``None`` when the
            run's model is a real model.
        """
        model = cmd.get("model") or self._tab_model(cmd.get("tabId", ""))
        sea_path = model_seas(model).get(model) if isinstance(model, str) and model else None
        return None if sea_path is None else (model, sea_path)

    def _apply_sea(self, cmd: dict[str, Any]) -> set[str]:
        """Execute the run's SEAs ONCE and apply them to *cmd*, in place.

        The SEA pipeline of a run, in order: a ``/xxx text`` slash
        command becomes a run of the SEA ``xxx`` on ``text`` (the raw
        prompt kept on ``displayPrompt``); a ``seaCommand`` (the name
        of a registered command, sent by a daemon forwarding another
        machine's ``run_agent`` dispatch, whose SEA paths are not this
        machine's) becomes this daemon's copy of that SEA as the run's
        ``seaPath``; the tab's model-picker SEA, if
        any, becomes the outermost layer (:meth:`_picker_sea`); the
        layers are executed once (:func:`load_layers`; the bare
        :class:`~kiss.agents.seas.base.base_sea.BaseSea` when the run
        names no SEA, so ``base_sea.py`` shapes every run); a channel
        agent's workspace is entered on this thread (released by
        ``_run_task``'s outer ``finally``); the layers are applied
        (:func:`apply_sea`); a picker entry a layer's
        ``model`` setting names is resolved to a real model; and the
        picker's name is left on the run's record (``router``) and its
        ``on_picked_as_model`` hook runs with the effective work
        directory.

        Args:
            cmd: The ``run`` command, mutated in place.

        Returns:
            The fields the scripts (or the slash rewrite) changed, so the
            tab's registry entry is re-pinned only for those.

        Raises:
            SeaError: When a script is broken, or ``seaCommand`` names
                no command registered here.
        """
        # The slash SEA is executed once, as a layer below; whether a
        # bare ``/xxx`` has a default task is read off the loaded layers.
        prior_sea_path = cmd.get("seaPath")
        # A prompt that is one ``<task>/xxx text</task>`` block and
        # nothing else (a queued follow-up re-submitted by
        # ``_release_run_state``) is that command.
        _wrapped = str(cmd.get("prompt", "")).strip()
        _task = parse_task_tags(_wrapped)[0]
        if (
            _wrapped.startswith("<task>")
            and _wrapped.endswith("</task>")
            and _wrapped.count("<task>") == _wrapped.count("</task>") == 1
            and _is_command(_task)
        ):
            cmd["prompt"] = _task
        _slash = slash_command(cmd.get("prompt", ""))
        if _slash is not None:
            cmd["displayPrompt"] = cmd["prompt"]
            cmd["prompt"], cmd["seaPath"] = _slash[0], str(_slash[1])
        else:
            cmd.pop("displayPrompt", None)
        sea_command = cmd.get("seaCommand")
        if isinstance(sea_command, str) and sea_command:
            command_path = get_command(sea_command)
            if command_path is None:
                raise SeaError(f"'{sea_command}' is not a registered command on this machine")
            # A registered command wins over the tab's prior SEA, on the
            # bare-command fallback below too.
            prior_sea_path = cmd["seaPath"] = str(command_path)
        # The model picked in the tab is a persisted value of the tab
        # (its registry entry), like the settings the tab sends as wire
        # fields: it fills a missing ``model`` here, before the layers
        # are applied, so a SEA's ``model`` still wins over it and the
        # run's record counts it as the tab's, not as a daemon default.
        # ``_cmd_run`` has filled it in already
        # (``_apply_project_defaults``); this is for a caller of
        # ``_run_task`` itself.  A tab that never picked (a dispatcher's
        # fresh tab) keeps no model and ``_run_task`` falls back to the
        # daemon default.
        if not cmd.get("model"):
            remembered = self.tab_registry.picks(cmd.get("tabId", ""))[1]
            if remembered:
                cmd["model"] = remembered
        picked = self._picker_sea(cmd)
        layers = load_layers(cmd, base=None if picked is None else picked[1])
        if (
            _slash is not None
            and not _slash[0]
            and not base_prompt([sea for sea in layers if sea.path == _slash[1]], "")
        ):
            # A bare ``/xxx`` whose SEA passes the empty task through
            # (no default task, unlike ``/sync``) has nothing to run as
            # the SEA: it stays an ordinary prompt, without the SEA.
            cmd["prompt"] = cmd.pop("displayPrompt")
            cmd.pop("seaPath", None)
            if prior_sea_path is not None:
                cmd["seaPath"] = prior_sea_path
            # The picker's SEA under the dropped slash SEA was loaded
            # already: reuse it rather than run its import again.
            layers = load_layers(
                cmd,
                base=None if picked is None else picked[1],
                loaded=layers,
            )
        if picked is not None:
            cmd["model"] = _picker_model(layers, picked[1])
        # A ``channel: True`` run holds its workspace (the account its
        # channel tools load credentials for) from BEFORE its tools are
        # built — the SEA's ``tools()`` binds the workspace active at that
        # moment — until ``_run_task``'s outer ``finally`` releases what
        # this thread holds (``held_workspace()``); ``/slack ...``,
        # ``run_agent("slack")`` and ``run_agent(".../slack_sea.py")``
        # alike.  The exported workspace is process-global, so a run
        # whose workspace differs from a running channel task's waits
        # here (bounded) instead of handing that task the wrong
        # credentials.
        workspace = channel_workspace(cmd, layers)
        if workspace and not enter_workspace(workspace, timeout=WORKSPACE_WAIT_TIMEOUT_SECONDS):
            raise SeaError(
                f"workspace {workspace!r} could not be activated within "
                f"{WORKSPACE_WAIT_TIMEOUT_SECONDS:g}s because a concurrent "
                f"channel task is still using a different workspace; retry "
                f"when it finishes."
            )
        # Writes every daemon-side field (tool callables, hooks), so
        # whatever a client sent in them is overwritten rather than read
        # as input.  The run's SEA works on the account the run entered
        # (the binding the bundled connectors read their files and vault
        # entry through): its ``settings`` and ``prompt`` here, and its
        # ``tools()``, where a channel builds its agent, when the run
        # calls the staged hook.  Nothing else of the run is bound, so
        # its built-in tools stay on the default account.
        with use_workspace(workspace):
            overridden = apply_sea(cmd, layers)
        tools_hook = _staged_hook(cmd, "toolsHook")
        if workspace and tools_hook is not None:
            cmd["toolsHook"] = partial(run_in_workspace, workspace, tools_hook)
        # A layer's ``model`` setting may name a picker entry — the
        # tab's own ("" or its name: keep the picker's model) or another
        # one, which is executed once here and resolved the same way.
        model = cmd.get("model")
        chosen = model_seas(model).get(model) if isinstance(model, str) and model else None
        if picked is not None and (not model or chosen == picked[1]):
            cmd["model"] = _picker_model(layers, picked[1])
        elif chosen is not None:
            picked = (str(model), chosen)
            layers = sea_layers(chosen)
            cmd["model"] = _picker_model(layers, chosen)
        if picked is not None:
            # ``model`` names the real model by now: the record the run's
            # ``task_settings`` event is built from keeps the picker's
            # name, which the Task Info line shows as the task's model.
            cmd[RUN_CONFIG_FIELD]["router"] = picked[0]
            # Once per run whose model is a picker SEA, with the
            # effective work dir (a ``work_dir`` setting included): the
            # hook's side effects (autorouter's weekly cron job) get up
            # to PICKED_HOOK_TIMEOUT_SECONDS to land before the task
            # starts.  The already-executed namespace is reused.
            run_picked_hook(
                picked[0],
                str(cmd.get("workDir") or self.work_dir),
                sea=next(sea for sea in layers if sea.path == picked[1]),
            )
        return overridden

    def _run_task(self, cmd: dict[str, Any]) -> None:
        """Run the agent with the task of *cmd*, as the user who sent it.

        A task acts for its sender from its first step to its last
        (:meth:`_sender_context`): the owner's in no guest context, a
        guest's in the guest context with the guest's store held open.
        :meth:`_run_task_as_sender` enters that context inside its
        cleanup guarantee; it is left here, once that cleanup is over,
        so what the cleanup disposes of and re-dispatches is still
        done as the sender.

        Args:
            cmd: The ``run`` command, stamped with its sender
                (``ServerApi.dispatch``).
        """
        with ExitStack() as sender_scope:
            self._run_task_as_sender(cmd, sender_scope)

    def _run_task_as_sender(self, cmd: dict[str, Any], sender_scope: ExitStack) -> None:
        """Run the agent with the given task, in the context of its sender.

        An outer try/finally guarantees that ``status: running: False``
        is **always** broadcast when this method exits, regardless of
        which code-path is taken.  The ENTIRE body runs inside it
        (C-RC2), all but the names its handlers read: the first wait
        for the state lock can last, and the SEA override executes
        untrusted user code of unbounded duration, so a Stop's watchdog
        can inject a ``KeyboardInterrupt`` before the run reaches the
        status broadcast; unwinding outside the try/finally would skip
        clearing ``state.task_thread`` and the ``running=False``
        broadcast, bricking the tab (``_cmd_run`` queues instead of
        running while ``task_thread`` is set) until a daemon restart.

        Args:
            cmd: The ``run`` command.
            sender_scope: Where the sender's context is entered
                (:meth:`_sender_context`): the caller leaves it after
                this method's cleanup.
        """
        # What the handlers below read is set first.  A Stop meanwhile is
        # held (``_cmd_run``'s ``hold_injection``) and raised inside the
        # try, where the hold ends.
        tab_id = cmd.get("tabId", "")
        # The command as submitted: ``_apply_sea`` rewrites ``cmd`` in
        # place (a ``/xxx text`` slash command becomes a run of the SEA
        # ``xxx`` with ``seaPath`` set, a picker model becomes a real
        # one, the scripts pin their settings), and the leftover-prompt
        # re-dispatch at the end must restart from what the USER sent,
        # not from the SEA run this turned into.
        submitted_cmd = dict(cmd)
        state: AgentState | None = None
        # The client's run token is a client field the scripts never
        # rewrite.
        client_task_id = _client_task_id_of(cmd)
        # A script's chat for the run, and the generation the registry
        # took it for the tab with: added as the rows change and taken
        # out once the run and the tab's view are on that chat
        # (:meth:`_put_run_on_chat`), so that a run stopped between the
        # two is put there by the handler below.
        override_chat_id: str | None = None
        published: list[int] = []
        try:
            # The run's start is its admission (``_cmd_run``), which stamped
            # the run's state with it; now, for a caller that made none.
            # The lookup waits for the state lock ``_cmd_run`` started this
            # thread and put its hold on under: past it the hold is there
            # to end, and a Stop that came meanwhile is raised here.
            admitted = agent_state.get(str(cmd.get("_state_key", "") or ""))
            tool_interrupt.release_injection()
            start_ms = admitted.run_start_ms if admitted is not None else 0
            start_ms = start_ms or int(time.time() * 1000)
            cmd["_start_ms"] = start_ms
            if cmd.pop("_pre_cancelled", False):
                # ``_cmd_run`` observed an accepted stop / shutdown
                # sweep before ``thread.start()`` (audit0903 F1/F2):
                # the worker thread was never started, and this call
                # runs on the dispatch thread purely to route the run
                # through the normal cancellation handlers below — no
                # user setup (SEA getters) may execute.
                raise KeyboardInterrupt("run cancelled before start")
            # The run's start status goes out BEFORE the agent-script
            # overrides below: they are untrusted user code of unbounded
            # duration, and the worker thread is already installed (the
            # chat is busy), so every surface must show the tab running
            # from here on — the tab header's spinner reads nothing but
            # this event.
            status_start: dict[str, Any] = {
                "type": "status",
                "running": True,
                "tabId": tab_id,
                "startTs": start_ms,
            }
            if client_task_id:
                status_start["taskId"] = client_task_id
            self.printer.broadcast(status_start)
            # From here on the run is its sender's, the SEA below
            # included: a guest runs the SEAs a guest may, reads the
            # guest's own settings and keys, and starts programs in
            # the guest's sandbox.  Opening a sealed store takes a
            # while, so the tab shows the run first.  Nothing is opened
            # for a sender who is a user no more.
            refusal = self._removed_user_refusal(cmd)
            if refusal:
                raise guest.Refused(refusal)
            sender_scope.enter_context(self._sender_context(self._sender(cmd).viewer))
            # Agent-script overrides (wire field ``seaPath``) rewrite the
            # run command's parameter fields, so they run FIRST — before
            # any field is read, including the ``chatId`` that
            # ``_resolve_run_state`` below consumes.  The script is
            # untrusted user code, so it executes here on the task's worker
            # thread, never on the dispatch loop.  A broken script fails
            # the task through the handler below, with the start status
            # already out: result, then the end status.
            # Decided on the task text as SUBMITTED: a cron prompt job
            # carries its unattended preamble there, and the SEA a
            # ``/xxx`` prompt turns into may replace the text (the
            # scheduled ``/recommendations now`` does).  An in-chat
            # cron job and a cron run's sub-tasks say so on the wire.
            # ``_unattended`` is stamped on the agent for
            # ``cron_agent.is_unattended`` (``ask_user_question`` refuses).
            cmd["_unattended"] = is_unattended_text(
                str(cmd.get("prompt", "")) + str(cmd.get("appendToPrompt") or "")
            )
            cmd["cronJob"] = bool(cmd.get("cronJob")) or cmd["_unattended"]
            _sent_model, _sent_config = cmd.get("model"), cmd.get("modelConfig")
            if not self._sender(cmd).viewer.owner:
                # Asked before the SEA puts its own configuration in the
                # command: a guest runs the shipped SEAs alone, whose
                # settings are the machine's word, not the sender's.
                not_for_guests = self._guest_config_refusal(_sent_config)
                if not_for_guests:
                    raise guest.Refused(not_for_guests)
            overridden_fields = self._apply_sea(cmd)
            if cmd.get("model") != _sent_model or cmd.get("modelConfig") is not _sent_config:
                # A caller's word on whose endpoint its configuration names
                # (``modelOwnsEndpoint``) is about the model and the
                # configuration it sent, not what a SEA put in their place.
                cmd.pop("modelOwnsEndpoint", None)
            # Capture the state OBJECT up front: the printer bridge re-keys
            # it to the persisted task id mid-run, so a key lookup in the
            # finally below would miss and skip the end-of-run cleanup.
            state = self._resolve_run_state(cmd)
            state.run_start_ms = start_ms
            # The dispatch handler fixed ``state.chat_id`` from the
            # client-sent ``chatId`` before this thread started, so a
            # ``chat_id()`` override must be re-applied to the state —
            # ``_run_task_inner`` binds the agent's chat from it.  Gated on
            # the OVERRIDDEN set: without a ``chat_id()`` getter the
            # state's chat id (possibly carried over from the tab's
            # previous run) must stay untouched.
            if overridden_fields & {"chatId", "prompt", "workDir"}:
                if "chatId" in overridden_fields:
                    # A script's ``chat_id`` is never empty
                    # (``resolve_settings`` drops ``""``): it names the
                    # chat to resume.
                    override_chat_id = str(cmd["chatId"])
                    # The chat the command named passed ``_cmd_run``'s
                    # gate; the script's has not been asked about yet.
                    refusal = access.refusal(
                        self._sender(cmd).mode("chat", override_chat_id), access.FULL,
                    )
                    if refusal:
                        raise guest.Refused(refusal)
                # The dispatch handler already PINNED the tab's registry
                # entry (chat, title, work dir) from the client-sent
                # command, so re-pin whatever the script changed, while
                # the tab is still at that publication.  One published
                # again while the script ran (another chat opened in it,
                # the same one replayed, the tab closed and opened again)
                # is its new viewer's: the run goes on unseen there, on
                # the script's chat, and neither the tab's registry entry
                # nor its view nor its transcript is this run's to change.
                self._registry_update_tab(
                    tab_id,
                    chat_id=override_chat_id,
                    title=(cmd["prompt"] if "prompt" in overridden_fields else None),
                    work_dir=(
                        # A script's ``work_dir`` is never empty either:
                        # the override is the directory the run uses.
                        cmd["workDir"] if "workDir" in overridden_fields else None
                    ),
                    if_generation=state.publication,
                    published=published,
                )
                if override_chat_id is not None:
                    self._put_run_on_chat(state, cmd, tab_id, override_chat_id, published)
            # The run starts on what its user's Drive home holds, where
            # the user has one, and what it wrote goes there when it ends.
            drive_home.sync(wait=drive_home.TASK_WAIT_SECONDS)
            # The run reads the API keys and switches of its chat's
            # project instead of the daemon's (``_enter_project``).
            with config_module.run_overlay():
                self._run_task_inner(cmd)
        except BaseException as exc:
            if state is None:
                # The raise landed before the state resolution in the
                # try (an interrupt in the override step); resolving is
                # idempotent for a registered run.
                with suppress(BaseException):
                    state = self._resolve_run_state(cmd)
            if state is not None:
                # Idempotent after a loop that ended on its own; for a
                # setup failure it is the only end-of-loop call.
                _end_run(state, _end_run_before_loop)
                if override_chat_id is not None and published:
                    # The tab's row names the script's chat and the run
                    # ended before its view did (a Stop raised as the
                    # registry answered, or while it told the tabs).
                    self._put_run_on_chat(state, cmd, tab_id, override_chat_id, published)
            if state is not None and _is_cancellation(exc, state):
                # A cancellation that landed before ``_run_task_inner``'s
                # own handlers (setup, or the inner prologue) — as the
                # bare ``KeyboardInterrupt``, or wrapped into the
                # SEA loader's ``SeaError`` when the injection hit
                # inside a getter.  ``_end_run_before_loop`` above has
                # already acknowledged the stop (so the watchdog no
                # longer re-injects into the logging and broadcasting
                # below); ``_cancel_outcome`` is the same helper the
                # inner sites use and labels a shutdown as a shutdown.
                setup_fail_text, _ = self._cancel_outcome(state)
                logger.info(
                    "%s during setup: tab_id=%s",
                    setup_fail_text,
                    tab_id,
                )
            elif isinstance(exc, guest.Refused):
                # What a guest may not have (this machine cannot seal
                # or confine, a schedule, Docker, a command-line
                # model, an endpoint of the guest's choosing): the
                # reason is the task's error as it stands.
                logger.info("Task refused: tab_id=%s reason=%s", tab_id, exc)
                setup_fail_text = str(exc)
            else:
                logger.warning(
                    "Task setup failed: tab_id=%s error=%s",
                    tab_id,
                    exc,
                    exc_info=True,
                )
                setup_fail_text = f"Task failed: {type(exc).__name__}: {exc}"
            self._broadcast_early_failure(setup_fail_text, state, tab_id)
        finally:
            # Whatever becomes of the mirror, the cleanup below runs.
            with suppress(Exception):
                drive_home.sync()
            # The channel workspace ``_apply_sea`` entered on this
            # thread is released on every exit path — a script that
            # broke after the hold and a stop during setup included.
            workspace = held_workspace()
            if workspace:
                exit_workspace(workspace)
            if state is None:
                # The interrupt (or an override crash) landed before
                # the state was resolved above.  ``_cmd_run`` already
                # registered the state (keyed by ``cmd["_state_key"]``)
                # with ``task_thread`` installed, so it MUST still be
                # cleaned up here; re-resolving is safe because the
                # printer bridge only re-keys states mid-run, which
                # this run never reached.
                with suppress(BaseException):
                    state = self._resolve_run_state(cmd)
            # The default model of the run's project, for the pickers'
            # hand-back (``_enter_project`` noted it; a run that ended
            # before that has none).
            project_model = str(cmd.get("_project_model") or "")
            # Prompts typed into the tab after the agent's last step
            # (during result broadcast, persistence and worktree
            # merge, while ``task_thread`` was still installed): no
            # agent drains them any more, so they are re-submitted
            # below as the tab's next run instead of being dropped.
            reruns, redispatch, task_id_for_end = locked_call(
                self._state_lock,
                self._release_run_state,
                state,
                cmd,
                tab_id,
                client_task_id,
                self._own_model(tab_id, project_model),
            )
            # A list said the task runs for as long as its thread was
            # installed (``_get_history``), the one read at the notice
            # of its result too (``_persist_subtask_row``): whoever
            # lists the task reads again now that it is over.  The
            # pages of its tab's user do so at the ``status`` above;
            # no ``status`` goes to a user the chat is shared with who
            # has it in no tab, nor to a machine that lists this one.
            # A sub-agent's row is in no list.
            end_event = cmd.pop("_end_event", None)
            if end_event is not None and not end_event["subagent"]:
                self.printer.broadcast({"type": "tasks_updated", "tabId": ""})
            # A run_agent child's completion signal goes out only now,
            # with the thread slot released: a parent replay that read
            # the state as live before this point re-checks it after
            # subscribing the tab and sends the signal itself
            # (``_open_persisted_subagent_tabs``); one that reads it
            # from here on sends the signal in place of the
            # announcement (C3-F1).
            subagent_done = cmd.pop("_subagent_done", None)
            if subagent_done is not None:
                last_row_id, model, parent_tab_id = subagent_done
                self._broadcast_dispatch_subagent_done(last_row_id, tab_id, model, parent_tab_id)
            self._broadcast_status_end_to_viewers(
                task_id_for_end,
                tab_id,
                project_model,
                client_task_id=client_task_id,
                end_event=end_event,
            )
            # End this thread's stop binding HERE too, not only in
            # ``_run_task_inner``'s cleanup: that cleanup belongs to
            # the inner try, which begins only after the binding is
            # made, the task classified and a pending worktree
            # retired — a Stop landing in that prologue (the
            # classifier's model call, or ``KeyboardInterrupt("Stopped
            # during worktree retire")``) unwinds past it with the
            # cancelled run's set stop signal still bound.  The
            # deferred disposal below (which may make an LLM call for
            # the auto-commit message) must not inherit it.
            self.printer._thread_local.stop_event = None
            self._dispose_if_closed(tab_id)
            if redispatch:
                self._redispatch_leftover_prompts(submitted_cmd, reruns)
            else:
                # No run takes what this one left (it was stopped, or its
                # tab is gone): a message that waited for that run is
                # handed back.
                self._refuse_unanswered_prompts(tab_id, [prompt for prompt, _files in reruns])

    def _redispatch_leftover_prompts(
        self,
        cmd: dict[str, Any],
        reruns: list[tuple[str, list[Attachment]]],
    ) -> None:
        """Re-submit the prompts a finished run left undrained, in order.

        Called at the very end of :meth:`_run_task`'s cleanup, once the
        tab's thread slot is free, so :meth:`_cmd_run` routes each
        prompt, with its own files, exactly as it would have had the
        user typed it one second later: the first takes the fresh-run
        branch, a ``<task>`` message after it queues on that run as a
        follow-up, and a plain message after it steers that run — a
        plain message is for the task its tab is running, also when it
        was typed after a ``<task>`` message, which runs once that task
        is over.  The follow-ups inherit the finished run's
        settings as the user submitted them (work dir, model, worktree
        and auto-commit choices) — not what its SEA pipeline made of
        them (a ``/xxx`` command's ``seaPath``, a script's pinned
        fields) — and not its client stamps: the run token (``taskId``),
        the prompt's id (``promptId``) and the task the user had loaded
        (``continueTaskId``; a re-run continues the run it waited for)
        belong to the submission that has just ended, and the routing
        key (``_state_key``) to the state that has just been torn down.
        Each re-run goes out under the ids of the messages it stands
        for (``promptIds``) and as a command of the user who sent them
        (``user``, ``isOwner`` and the ``userEpoch`` their message was
        stamped with: another user may have typed into the
        run), admitted in that user's context (:meth:`_sender_context`)
        as a command of theirs is, and a
        ``<task>`` message sent to continue
        a task its sender had loaded as the continuation of that one
        (its own ``continueTaskId``, :func:`continued_task_of`).
        A message runs under the budget it was sent with
        (:func:`~kiss.server.json_printer.budget_of`), marked as its
        user's own; a ``<task>`` message sent without one runs under
        the defaults, not under the budget the user set by hand for
        the finished run's task (``run_config.clear_user_budget``).

        What the finished run's sender asked of that run is theirs
        alone.  The re-run of a message somebody else sent
        (:func:`_own_message`) takes from the finished command where a
        run goes (:data:`_ROUTING_FIELDS`) and nothing else: no
        instruction to the model, file, key or setting of the other
        user.  Its folder and its model are then settled for its own
        sender, as those of any command of theirs are
        (:meth:`_apply_project_defaults`, :meth:`_guest_run_refusal`).

        A re-run this machine does not take from its sender (a guest's,
        where no store can be sealed or no program confined:
        :meth:`_sender_context`; a guest's whom the owner took off
        the machine since they sent the message:
        :meth:`_removed_user_refusal`) is turned down as a re-run that
        ``_cmd_run`` refuses is (``_refuse_run``): the message goes back
        with the reason, in the tab of the run that has ended.

        The tab is free from the run's release on, so it can be closed
        before a re-run is admitted.  Each re-run says what it is
        (``_leftover``): ``_cmd_run`` starts no task with one in a tab
        closed since, and hands the message back instead.

        Args:
            cmd: The finished run's ``run`` command as submitted
                (``_run_task``'s pre-SEA snapshot).
            reruns: ``(prompt, attachments)`` pairs from
                :meth:`_release_run_state`, oldest first.
        """
        stamps = ("taskId", "_state_key", "promptId", "continueTaskId")
        base = {k: v for k, v in cmd.items() if k not in stamps}
        routing = {k: cmd[k] for k in _ROUTING_FIELDS if k in cmd}
        ran_for = self._sender(cmd).viewer
        for prompt, files in reruns:
            own = _own_message(ran_for, cmd.get("userEpoch"), prompt)
            # A typed message and a programmatic run can wait in the
            # same queue. Neither inherits the original run's origin.
            followup = dict(base if own else routing)
            followup["automatic"], followup["cronJob"] = origin_of(prompt)
            followup["prompt"] = str(prompt)
            followup["promptIds"] = prompt_ids_of(prompt)
            followup["user"] = user_of(prompt)
            if epoch_of(prompt):
                followup["userEpoch"] = epoch_of(prompt)
            if not own or followup["user"] != str(cmd.get("user") or ""):
                # Not the sender of the run, whose stamps *base* carries.
                followup["isOwner"] = _owner_sent(followup["user"])
            followup["_leftover"] = True
            continued = continued_task_of(prompt)
            if continued:
                followup["continueTaskId"] = continued
            budget = budget_of(prompt)
            if budget is not None:
                set_user_budget(followup, budget)
            elif contains_task_tags(prompt):
                clear_user_budget(followup)
            followup["attachments"] = [
                {
                    "name": _sent_name(att),
                    "mimeType": att.mime_type,
                    "data": base64.b64encode(att.data).decode("ascii"),
                    "path": att.path,
                }
                for att in files
            ]
            try:
                try:
                    refusal = self._removed_user_refusal(followup)
                    if refusal:
                        raise guest.Refused(refusal)
                    with self._sender_context(self._sender(followup).viewer):
                        self._cmd_run(followup)
                except guest.Refused as refused:
                    # This machine runs no task of a guest's (no sandbox, no stores), or
                    # none of this sender's any more (taken off its users): the
                    # message is handed back with the reason, where ``_cmd_run`` hands back
                    # a re-run it refuses (the tab of the run that has ended).
                    tab_id = str(followup.get("tabId") or "")
                    self._refuse_run(tab_id, str(refused), cmd=followup)
            except BaseException:
                logger.debug("Leftover prompt re-dispatch error", exc_info=True)

    def _release_run_state(
        self,
        state: AgentState | None,
        cmd: dict[str, Any],
        tab_id: str,
        client_task_id: str,
        own_model: str,
    ) -> tuple[list[tuple[str, list[Attachment]]], bool, str | None]:
        """Under ``_state_lock``: free *state*'s run slot and end the tab's status.

        Clears the thread, stop and answer handles and every per-run
        flag, drops the agent unless it still holds a worktree (the
        only in-memory handle to it, R09-1), broadcasts the launcher
        tab's ``running=False`` and restores its model picker.

        Args:
            state: The run's state; ``None`` when the run never
                resolved one.
            cmd: The run command (``parentTaskId`` is read from it
                because a run that failed before ``_run_task_inner``
                stamped the state never set ``is_subagent``).
            tab_id: The launcher tab.
            client_task_id: The client's run token, stamped on the
                status event when known.
            own_model: See :meth:`_restore_user_model_pick`.

        Returns:
            ``(reruns, redispatch, task_id)``: the ``(prompt,
            attachments)`` pairs to re-submit, whether they should be
            re-submitted as the tab's next run (mirrors
            ``commands._reruns_after_teardown`` plus the stop verdict
            only known here), and the state's task id for the viewers'
            status fan-out.  The messages typed into the tab after the
            agent's last step (no agent drains them any more) come
            first (:func:`_pending_message_reruns`); after them the
            ``<task>`` follow-ups a run that ended before its subtask
            loop (:func:`_end_run_before_loop`) left queued, re-tagged
            one by one (:func:`_retagged`), each with its own files —
            never joined with a plain prompt, which ``parse_task_tags``
            would then drop.
        """
        reruns: list[tuple[str, list[Attachment]]] = []
        redispatch = False
        task_id_for_end: str | None = None
        if state is not None:
            reruns.extend(_pending_message_reruns(state))
            queued, files = _drain_queued_followups(state)
            reruns.extend(
                (_retagged(task), attachments)
                for task, attachments in zip(queued, files, strict=True)
            )
            redispatch = bool(reruns) and not (
                _stop_requested(state)
                or state.frontend_closed
                or state.is_subagent
                or str(cmd.get("parentTaskId", "") or "")
            )
            state.task_thread = None
            state.stop_event = None
            state.run_start_ms = 0
            state.user_answer_queue = None
            state.pending_user_messages.clear()
            state.pending_user_attachments.clear()
            state.unattributed_prompt_echoes.clear()
            # Not redundant with ``_run_task_inner``'s mandatory
            # finally: ``_activate_run`` raises the flag before that
            # try block starts, and a failure in between (early prompt
            # broadcast, task classification, worktree inheritance)
            # reaches only this clear.
            state.is_task_active = False
            state.interrupted_by_shutdown = False
            state.stop_acknowledged = False
            task_id_for_end = state.task_id
            if state.agent is not None and not getattr(
                state.agent,
                "_wt_pending",
                False,
            ):
                state.agent = None
        self._broadcast_run_end(tab_id, client_task_id, own_model)
        return reruns, redispatch, task_id_for_end

    def _broadcast_run_end(self, tab_id: str, client_task_id: str, own_model: str) -> None:
        """Under ``_state_lock``: send *tab_id* the ``running=False`` of its run's end.

        For the launcher tab (:meth:`_release_run_state`) and for each
        tab viewing the run (:meth:`_end_viewer_status`): a tab's
        spinner reads nothing but this event.  The tab's model picker
        goes back to the user with it.

        Args:
            tab_id: The tab whose run ended.
            client_task_id: The client's run token, stamped on the
                event when known.
            own_model: See :meth:`_restore_user_model_pick`.
        """
        status_end: dict[str, Any] = {"type": "status", "running": False, "tabId": tab_id}
        if client_task_id:
            status_end["taskId"] = client_task_id
        self.printer.broadcast(status_end)
        self._restore_user_model_pick(tab_id, own_model)

    def _own_model(self, tab_id: str, project_model: str) -> str:
        """Return the model picked in *tab_id*, else *project_model*, else a guest's default.

        What :meth:`_restore_user_model_pick` hands the tab's picker
        back to; ``""`` for a tab of the owner that has neither, which
        is handed back to the machine's default as it is under the hold
        of the run's end (a ``saveConfig`` may land before that hold).
        A guest is not offered every model the machine's default may
        name, so a guest's tab is handed back to that guest's default
        (``_guest_default_model``); a tab that follows another user's
        task is its own user's.  The guest's default takes a read of
        the settings and the tab registry writes ``tabs.json`` under
        its own lock: both are asked here, before ``_state_lock`` is
        taken for the run's end and never under it, where a slow one
        would stall every command that waits for ``_state_lock``.

        Args:
            tab_id: The tab whose picker is handed back.
            project_model: The default model of the project the run's
                chat is in; ``""`` when it has none.
        """
        return (
            self.tab_registry.picks(tab_id)[1] or project_model
            or self._guest_default_model(tab_id)
        )

    def _restore_user_model_pick(self, tab_id: str, own_model: str) -> None:
        """Under ``_state_lock``: put the user's own model back in *tab_id*'s picker.

        A finished agent's ``set_model`` override is display-only, so
        the moment the task stops the picker must show the user's own
        choice again — otherwise the next task they launch would
        silently inherit whatever model the agent happened to end on.

        The model is the one the tab's next task runs on: the one
        picked in *that* tab (the picker is per-tab, so a pick made in
        another window is none of this tab's business), else the
        default model of the run's project, else the default of the
        tab's user.  Nothing is emitted unless an agent actually took
        the picker over.

        Args:
            tab_id: The tab whose picker should be restored.
            own_model: The tab's pick, else the default model of the
                run's project, else the default of the guest whose tab
                it is (:meth:`_own_model`, read before this hold);
                ``""`` for the machine's default, read here.
        """
        self.printer.restore_model_pick(own_model or self._default_model, tab_id)

    def _broadcast_status_end_to_viewers(
        self,
        task_id: str | None,
        launcher_tab_id: str,
        project_model: str,
        *,
        client_task_id: str = "",
        end_event: dict[str, Any] | None = None,
    ) -> None:
        """Broadcast ``status running=False`` to every viewer subscribed
        to *task_id*, excluding the launcher tab.

        ``status`` events carry an explicit ``tabId`` and are routed
        verbatim by the printer's transport (no per-task subscriber
        fan-out).  Without an explicit per-viewer broadcast, a tab
        that joined the running task via ``_replay_session`` /
        ``_attach_viewer_to_running_chat`` (history-resume click) or via
        ``_subscribe_chat_viewers`` (idle viewer of the chat) would
        never receive a ``running=False`` event stamped with its own
        tab id — its frontend would keep ``isRunning=true`` forever,
        the pulsing tab-title indicator would not stop, and follow-up
        user input would keep being routed as ``appendUserMessage``
        against a now-finished task (and dropped).

        Args:
            task_id: The finished task's ``task_history`` row id.
                ``None`` when the worker thread unwound before a task
                id was allocated (very early failure path); in that
                case there is nothing to fan out.
            launcher_tab_id: The tab the task was launched in — its
                ``running=False`` broadcast is emitted directly by
                the caller, so skip it here to avoid duplication.
            project_model: The default model of the run's project, for
                the viewers' pickers (:meth:`_restore_user_model_pick`).
            client_task_id: The client's run token, stamped on the
                status events when known.
            end_event: The run's terminal event as the launcher tab was
                sent it, without its ``tabId``; ``None`` for a run
                that ended before its agent loop, which has none.  See
                :meth:`_end_viewer_status`.
        """
        if task_id is None:
            return
        task_key = JsonPrinter._coerce_task_id(task_id)
        for viewer_tab_id in self.printer._fanout_targets(task_id):
            if viewer_tab_id == launcher_tab_id:
                continue
            locked_call(
                self._state_lock,
                self._end_viewer_status,
                viewer_tab_id,
                task_key,
                client_task_id,
                self._own_model(viewer_tab_id, project_model),
                end_event,
            )

    def _end_viewer_status(
        self,
        viewer_tab_id: str,
        task_key: str,
        client_task_id: str,
        own_model: str,
        end_event: dict[str, Any] | None,
    ) -> None:
        """Under ``_state_lock``: send *viewer_tab_id* its ``running=False`` for *task_key*.

        Guard AND broadcast in one critical section (audit0903 F3):
        with the lock released in between, ``_cmd_run`` could install
        a newer busy run on the viewer tab after the check passed and
        this unqualified ``running=False`` would kill that run's
        spinner.  Serialized against the installation, the stale event
        is either suppressed here or provably precedes the newer run's
        own ``running=True``.  The guard is ``busy()``, not
        ``is_task_active`` (C-RC1): the worker raises the flag only
        after its thread starts (S3-05), so a viewer whose OWN task is
        in that startup window would otherwise receive a spurious
        ``running=False`` and its composer would re-enable mid-run.

        Nothing is sent to a tab that left the run since the caller
        read its viewers, before this hold: a replay that bound the tab
        to another chat dropped its subscription, and the tab shows
        that chat now, which this run's end would label Stopped.

        The run's end (*end_event*) goes first, as the launcher tab got
        it: the terminal event names one tab, and a page ends a tab's
        task on that event alone.  Without a copy of a failure end a
        viewer read ``Done`` and sent the user's next message as an
        answer nobody waits for; without one of a ``task_done`` it
        never opened the reports the task wrote and left its last
        panel's time running.  The copy is marked ``viewer``: a page
        sounds its "received" clip for the launcher's event, which reaches every
        page, and for no copy.
        """
        if task_key not in self.printer.tasks_for_tab(viewer_tab_id):
            return
        viewer_state = agent_state.find_by_tab(viewer_tab_id)
        if viewer_state is not None and viewer_state.busy() and viewer_state.task_id != task_key:
            return
        # Two runs of one chat both stream into an idle viewer: the
        # end of the first must not stop the spinner while the other
        # still runs; that run's own end sends the ``running=False``.
        if any(
            other.task_id != task_key and other.running()
            for other in self._find_viewer_task_states(viewer_tab_id)
        ):
            return
        if end_event is not None:
            self.printer.broadcast({**end_event, "tabId": viewer_tab_id, "viewer": True})
        self._broadcast_run_end(viewer_tab_id, client_task_id, own_model)

    def _broadcast_dispatch_subagent_done(
        self,
        task_id: str | None,
        tab_id: str,
        model: str,
        parent_tab_id: str,
    ) -> None:
        """Broadcast ``subagentDone`` for a finished ``run_agent`` child.

        The completion signal of a daemon-dispatched sub-agent (a run
        submitted with ``parentTaskId``):
        every tab watching the child's task stream — subscribed via
        ``resumeSession`` after the child's ``new_tab`` broadcast, or
        still opening it under the derived ``{parent}__sub_{task}`` id —
        stops its running indicator and gets the user's model pick
        back.  Best-effort UI signalling: never raises.  Sent from
        ``_run_task`` after ``_release_run_state`` for the last row
        (the state no longer reports the child as running), and from
        ``_run_task_inner`` for each intermediate row.

        Args:
            task_id: The child's ``task_history`` row id, whose
                fan-out subscribers are the watching tabs.  ``None``
                (no row was allocated, so no ``new_tab`` was ever
                broadcast) fans out to nothing.
            tab_id: The dispatch's own synthetic ``api-…`` tab id,
                included like the fan-out engine includes the child's
                synthetic tab id.
            model: The model the run was launched with, restored into
                the watching tabs' pickers.
            parent_tab_id: The ``parentTabId`` of the dispatch, as its
                ``new_tab`` named it.
        """
        try:
            _notify_subagent_done(
                self.printer,
                task_id,
                tab_id,
                model or "",
                parent_tab_id,
            )
        except Exception:
            logger.debug("subagentDone broadcast failed", exc_info=True)

    def _send_block_done(
        self, sent: set[str], row_id: str, model: str, parent_tab_id: str,
    ) -> None:
        """Signal the finished intermediate row *row_id* of a dispatch and note it in *sent*.

        One step for :func:`~kiss.core.tool_interrupt.call_without_injection`:
        a Stop injected while the signal goes out is raised once the
        row is in *sent*, which is what the end of the run reads.

        Args:
            sent: The run's rows whose ``subagentDone`` went out.
            row_id: The finished row.
            model: The model the run was launched with.
            parent_tab_id: The ``parentTabId`` of the dispatch.
        """
        self._broadcast_dispatch_subagent_done(row_id, "", model, parent_tab_id)
        sent.add(row_id)

    def _broadcast_early_prompts(
        self,
        prompt: str,
        active_file: str | None,
        tab_id: str,
        system_prompt_override: str = "",
        append_to_system_prompt: str = "",
        append_to_prompt: str = "",
        user: str = "",
    ) -> None:
        """Broadcast optimistic ``system_prompt``/``prompt`` panels at submit.

        Emitted before the slow pre-run steps (worktree creation,
        chat-context loading, model/tool setup) so
        the chat page shows the submitted prompt and the system
        prompt right away.  The events are broadcast-only (``taskId:
        ""`` — never recorded or persisted) and flagged ``early`` so
        the frontend replaces them in place once the authoritative
        events from ``KISSAgent.run`` arrive.  The system-prompt text
        mirrors ``SorcarAgent.run``'s ``system_instructions``
        (``SYSTEM_PROMPT`` — or the run's caller-supplied override —
        plus the active-editor-file line); the later authoritative
        event additionally carries the per-run
        ``IMPORTANT_INSTRUCTIONS`` suffix.

        Args:
            prompt: The raw user prompt as submitted.
            active_file: Path of the file open in the editor, if any.
            tab_id: Frontend tab id that owns the run.
            system_prompt_override: The run's caller-supplied custom
                base system prompt (the wire ``systemPrompt`` field);
                shown instead of ``SYSTEM_PROMPT`` when non-blank.
            append_to_system_prompt: The run's caller-supplied system
                prompt suffix (the wire ``appendToSystemPrompt``
                field); appended right after the base prompt, exactly
                where ``SorcarAgent.run`` appends it.
            append_to_prompt: The run's caller-supplied prompt suffix
                (the wire ``appendToPrompt`` field); appended to the
                shown prompt, mirroring the executed prompt.
            user: The user whose command this is (``""``: not known);
                the ``prompt`` event names them, as the authoritative
                one will.
        """
        from kiss.core.base import SYSTEM_PROMPT

        system_text = (
            system_prompt_override if system_prompt_override.strip() else SYSTEM_PROMPT
        ) + append_to_system_prompt
        if active_file:
            system_text += f"\n\n- The path of the file open in the editor is {active_file}"
        for etype, text in (
            ("system_prompt", system_text),
            ("prompt", prompt + append_to_prompt),
        ):
            self.printer.broadcast(name_prompts(
                {
                    "type": etype,
                    "text": text,
                    "tabId": tab_id,
                    "taskId": "",
                    "early": True,
                },
                sent_by(text, user),
            ))

    def _resolve_run_state(self, cmd: dict[str, Any]) -> AgentState:
        """Return (or create) the agent state owning this ``run`` command.

        ``_cmd_run`` pre-registers the state and stamps its registry
        key into ``cmd["_state_key"]``.  Direct callers (tests,
        embedding code) may invoke :meth:`_run_task` without going
        through ``_cmd_run``; a fresh server-owned state — reusing the
        tab's previous state when it is idle, so a pending worktree
        agent carries over — is registered for them here.

        Args:
            cmd: The ``run`` command dict.

        Returns:
            The registered state; ``cmd["_state_key"]`` names its key.
        """
        key = str(cmd.get("_state_key", "") or "")
        state = agent_state.get(key)
        if state is not None:
            return state
        return locked_call(self._state_lock, self._resolve_run_state_locked, cmd, key)

    def _activate_run(
        self,
        state: AgentState,
        cmd: dict[str, Any],
        tab_id: str,
    ) -> tuple[bool, threading.Event | None]:
        """Under ``_state_lock``: mark *state*'s task active unless a merge is in progress.

        Returns:
            ``(activated, stop_event)``; a refused activation (the
            error is broadcast to *tab_id*) is ``(False, None)``.
        """
        if state.merge_in_progress():
            _end_run_before_loop(state)
            self.printer.broadcast(
                {
                    "type": "error",
                    "text": "Cannot run a task while a merge is"
                    " in progress. Wait for it to finish first.",
                    "tabId": tab_id,
                }
            )
            return False, None
        state.use_parallel = bool(cmd.get("isParallel", True))
        state.is_task_active = True
        return True, state.stop_event

    def _resolve_run_state_locked(self, cmd: dict[str, Any], key: str) -> AgentState:
        """Under ``_state_lock``: reuse the tab's idle state or register a new one."""
        tab_id = cmd.get("tabId", "") or ""
        existing = agent_state.find_by_tab(tab_id) if tab_id else None
        if existing is not None and existing.task_thread in (
            None,
            threading.current_thread(),
        ):
            if existing.stop_event is None:
                existing.stop_event = threading.Event()
            if existing.user_answer_queue is None:
                existing.user_answer_queue = queue.Queue(maxsize=1)
            if existing.task_thread is None:
                # An idle state is keyed by its previous run; give this
                # run a fresh key like ``_cmd_run`` does, so a previous
                # run's early-failure ``Timer(cleanup_task)`` can never
                # name this one (C3-F2).  It is this run's sender's now.
                agent_state.rekey(existing, key or uuid.uuid4().hex)
                # Nor did this run publish the tab: the tokens are the last run's.
                existing.publication = None
                existing.published = []
                existing.sender = _sender_stamps(cmd)
            existing.task_thread = threading.current_thread()
            # A reused idle state carries the PREVIOUS run's
            # closed follow-up queue; left set, every later
            # ``<task>`` steering message on this tab would be
            # steered instead of queued.  Re-open it (and drop any
            # stale leftovers) for the new run.
            existing.queued_followup_tasks.clear()
            existing.queued_followup_files.clear()
            existing.followup_queue_closed = False
            existing.admitted_by = self._admission
            cmd["_state_key"] = existing.task_id
            return existing
        state = AgentState(
            key or uuid.uuid4().hex,
            chat_id=str(cmd.get("chatId", "") or ""),
            tab_id=tab_id,
            server_owned=True,
            stop_event=threading.Event(),
            task_thread=threading.current_thread(),
        )
        state.user_answer_queue = queue.Queue(maxsize=1)
        state.admitted_by = self._admission
        state.sender = _sender_stamps(cmd)
        agent_state.register(state)
        cmd["_state_key"] = state.task_id
        return state

    def _on_run_task_id_allocated(
        self,
        task_id: str,
        chat_id: str,
        *,
        source_tab_id: str,
        start_ms: int,
        client_task_id: str = "",
        is_subagent: bool = False,
        previous_task_id: str | None = None,
        work_dir: str = "",
        task_text: str = "",
        sent_files: list[dict[str, Any]] | None = None,
    ) -> None:
        """Wire a freshly allocated task id to its launching UI tab.

        Invoked from ``ChatSorcarAgent.run`` via the
        ``_on_task_id_allocated`` hook as soon as the run's
        ``task_history`` row id exists; the printer bridge has already
        re-keyed the agent state to *task_id*.  Subscribes the
        launching tab to the task's event stream on the printer and
        then subscribes every idle viewer of the chat — unless the run is another task's
        sub-agent (*is_subagent*): a path-mode ``run_agent`` child
        runs on its PARENT's chat by default, and its stream belongs
        in the nested sub-agent tab the ``new_tab`` broadcast opens,
        not in the tabs viewing the parent's chat, which already
        stream the parent and get the child's result through the
        parent's tool result.  Subscribing them would ``clear`` their
        content and interleave the two tasks' events.

        The task's first event then records what its prompt was sent
        with (*sent_files*): an ``attachments`` event, which the pages
        that follow the task show in its panel and a replay brings
        back.  A later row of a run has no panel of its own in those
        pages (their transcript runs on from row to row), so its event
        is recorded and not sent: the row has its panel, and the files
        in it, once it is replayed.

        Args:
            task_id: The freshly allocated ``task_history`` row id.
            chat_id: The chat id the task runs on.
            source_tab_id: The UI tab the task was launched from.
            start_ms: The task's start timestamp (ms since epoch).
            client_task_id: The client-stamped ``taskId`` of the run
                command (echoed on viewer ``status`` events).
            is_subagent: Whether the run was submitted with a
                ``parentTaskId`` (a ``run_agent`` child).
            previous_task_id: See :meth:`_subscribe_chat_viewers`.
            work_dir: See :meth:`_subscribe_chat_viewers`.
            task_text: See :meth:`_subscribe_chat_viewers`.
            sent_files: The wire entries of the files the task's prompt
                was sent with (:func:`wire_entries`), if any.
        """
        locked_call(
            self._state_lock,
            self._subscribe_launching_tab_locked,
            task_id,
            chat_id,
            source_tab_id,
        )
        if not is_subagent:
            self._subscribe_chat_viewers(
                task_id,
                chat_id,
                source_tab_id=source_tab_id,
                start_ms=start_ms,
                client_task_id=client_task_id,
                previous_task_id=previous_task_id,
                work_dir=work_dir,
                task_text=task_text,
            )
        previews = self.printer.sent_file_previews(sent_files or [], task_id)
        if previews:
            self.printer.broadcast({
                "type": "attachments",
                "taskId": task_id,
                "recordOnly": previous_task_id is not None,
                **previews,
            })

    def _take_opened_task_pin_locked(self, tab_id: str, chat_id: str) -> str:
        """Under ``_state_lock``: take the task *tab_id* was opened at, for the run starting in it.

        The run continues from that task (``resume_from_task_id``), so
        the pin is consumed.  Not when a replay bound the tab to another
        chat since the run was admitted: the pin is then a task of that
        chat, which the tab shows now and keeps, and seeding the run
        from it would feed the run the other conversation.  The rule of
        :meth:`_subscribe_launching_tab_locked`; a run with no chat id
        yet (a direct ``_run_task`` caller's) has none to compare.

        Args:
            tab_id: The UI tab the run was launched from.
            chat_id: The chat the run is on; ``""`` when not known yet.

        Returns:
            The pinned task id, or ``""`` when the run takes none.
        """
        if chat_id and self._tab_chat_views.get(tab_id, chat_id) != chat_id:
            return ""
        return self._tab_opened_task_ids.pop(tab_id, "")

    def _put_run_on_chat(
        self,
        state: AgentState,
        cmd: dict[str, Any],
        tab_id: str,
        chat_id: str,
        published: list[int],
    ) -> None:
        """Put the run of *state* on its script's chat, and empty *published*.

        Args:
            state: The run's state.
            cmd: The ``run`` command, as the script left it.
            tab_id: The tab the run was started in.
            chat_id: The script's chat.
            published: The generation the registry took *chat_id* for
                the tab with, if it took it.  Emptied last: until then
                the registry's row is ahead of the run.
        """
        locked_call(
            self._state_lock,
            self._put_run_on_chat_locked,
            state,
            cmd,
            tab_id,
            chat_id,
            # A run that published no tab (a sub-agent's is client-local)
            # has no publication to lose.
            None if state.publication is None else published[0] if published else 0,
        )
        published.clear()

    def _replay_chat_left(self, chat_id: str, tab_ids: list[str]) -> None:
        """Thread body: replay *chat_id*, which a run left for its script's chat, to *tab_ids*.

        A replay of the chat that committed while the run was still the
        chat's subscribed its tab to the run and told it the chat was
        running; the run took both back as it left
        (:meth:`_put_run_on_chat_locked`).  Replayed as a tab whose
        client asks again is (``refresh``), the tab shows the chat as
        it is now, follows what it runs and is told so; one that shows
        another view by now is replayed that view.  Not on the run's
        thread: a replay takes ``_state_lock`` in ``with`` blocks,
        which leak the lock where a Stop is injected
        (:mod:`kiss.core.locked`).
        """
        try:
            for tab_id in tab_ids:
                try:
                    self._replay_session(chat_id, tab_id, refresh=True)
                except Exception:
                    # A history that cannot be read: the tab keeps what
                    # it shows, and the others are replayed all the same.
                    logger.warning(
                        "Tab %s could not be replayed chat %s, which its run left",
                        tab_id, chat_id, exc_info=True,
                    )
        finally:
            _close_thread_db()

    def _put_run_on_chat_locked(
        self,
        state: AgentState,
        cmd: dict[str, Any],
        tab_id: str,
        chat_id: str,
        published: int | None,
    ) -> None:
        """Under ``_state_lock``: put the run of *state*, started in *tab_id*, on its script's chat.

        *published* is the generation the registry took the script's
        *chat_id* for the tab with: ``0`` when it did not (the tab is
        no longer at the run's publication), ``None`` for a run without
        a registry publication.  While the tab is still at it, the
        tab's view follows and the tab is told
        (:meth:`_announce_chat_override_locked`); a tab that is another
        viewer's by now, or closed, keeps its view and its transcript.
        In one hold: a tab whose view names another chat than its
        state's is one a replay bound elsewhere
        (``_shown_own_state_locked``), and a Stop landing between the
        two writes would find no task in the tab.  The view of a tab
        bound elsewhere already stays the other chat's.

        The tabs that follow the run and show the chat it leaves stop
        following it here, so nothing it says from now on reaches
        them, and are told so (the status of a replay that attached to
        nothing live, :meth:`_broadcast_replay_status`).  A thread
        started in this hold then replays them that chat
        (:meth:`_replay_chat_left`).  A Stop is injected under this
        lock (:func:`inject_if_owned`), so none lands between the run
        leaving the chat and its tabs being told, where it left them
        told for good that their chat was running; nor does a replay
        that fails, or cannot be started, leave them so.
        """
        tab_is_the_runs = published is None or (
            published > 0 and self.tab_registry.generation(tab_id) == published
        )
        if tab_is_the_runs and (
            not state.chat_id or self._tab_chat_views.get(tab_id, state.chat_id) == state.chat_id
        ):
            self._tab_chat_views[tab_id] = chat_id
        left = state.chat_id
        left_viewers: list[str] = []
        if left != chat_id and not state.is_subagent:
            # A replay of *chat_id* attached before now did not see the
            # run, and one of the chat the run leaves read a run that
            # is not that chat's any more (``_admitted_since_locked``).
            agent_state.admit_to_chat_locked(chat_id)
            if left:
                agent_state.admit_to_chat_locked(left)
                left_viewers = [
                    viewer for viewer in self.printer.viewer_tab_ids(state.task_id)
                    if self._tab_chat_views.get(viewer) == left
                ]
                for viewer in left_viewers:
                    self._printer_cleanup_tab(viewer)
                    self._broadcast_replay_status(viewer, {})
        state.chat_id = chat_id
        if tab_is_the_runs:
            self._announce_chat_override_locked(cmd, tab_id, chat_id)
        if left_viewers:
            try:
                threading.Thread(
                    target=self._replay_chat_left, args=(left, left_viewers),
                    name="kiss-chat-left", daemon=True,
                ).start()
            except RuntimeError:
                # Thread exhaustion ("can't start new thread"), the regime
                # ``_enforce_stop`` survives: the run goes on, and the tabs
                # keep the transcript they have until they ask again.
                logger.warning(
                    "The tabs %s could not be replayed chat %s, which their run left",
                    left_viewers, left, exc_info=True,
                )

    def _announce_chat_override_locked(
        self, cmd: dict[str, Any], tab_id: str, chat_id: str,
    ) -> None:
        """Under ``_state_lock``: tell the run's tab the chat a script put the run on.

        The dispatch handler already ANNOUNCED the tab's chat (a
        ``clear`` event carrying the pre-override chat id), so every
        client tracking the run's chat from that event (e.g.
        ``kiss.server.sorcar.run``) would report a chat this run never
        touches.  A ``clear`` opens the transcript with the prompt
        echoed just before it (the ``setTaskText`` of ``_cmd_run``),
        and a follow-up submitted during this setup window was echoed
        since, so the run's own prompt is echoed again first.

        Nothing is sent to a tab that shows another chat by now (a
        replay bound it while the script ran): the ``clear`` would wipe
        that chat's transcript.  Under the lock a replay commits its
        view in, so its transcript follows whatever is sent here.

        Args:
            cmd: The ``run`` command, as the script left it.
            tab_id: The tab the run was launched from.
            chat_id: The script's chat.
        """
        shown = self._shown_view_locked(tab_id)[0]
        if shown and shown != chat_id:
            return
        prompt = _prompt_of(cmd)
        self.printer.broadcast(
            name_prompts(
                {"type": "setTaskText", "text": str(prompt or ""), "tabId": tab_id}, prompt,
            )
        )
        restart = {
            "type": "clear", "chat_id": chat_id, "tabId": tab_id,
            # The folder the script left the run in.
            "workDir": str(cmd.get("workDir") or self.work_dir),
        }
        self.printer.broadcast(name_prompts(restart, prompt))
        # That ``clear`` wipes the transcript again, so the run's notice
        # (dropped attachments) and the files its prompt was sent with
        # must follow it.
        self._broadcast_run_notice(cmd, tab_id)
        self._broadcast_early_files(cmd, tab_id)

    def _named_project(self, cmd: dict[str, Any], chat_id: str) -> object:
        """Return the project the run *cmd* starts puts its chat in: its ``projectId``, if it may.

        Only the owner of a chat moves it between projects, and a chat
        that has no task yet is its sender's.  A run somebody else
        sends into the chat (it was shared with them in full mode)
        leaves the chat in the project it is in, whatever the page
        that sent it lists the chat under.  Blocking unless every chat
        is the sender's (reads the history).

        Args:
            cmd: The ``run`` command.
            chat_id: The chat the run is on.

        Returns:
            The command's ``projectId`` (a project's id, ``""`` for
            none, anything else when the page named none), or ``None``
            when its sender may not move the chat.
        """
        named = cmd.get("projectId")
        if isinstance(named, str) and self._sender(cmd).mode("chat", chat_id) != access.OWNER:
            return None
        return named

    def _apply_project_defaults(self, cmd: dict[str, Any], chat_id: str) -> None:
        """Settle the folder of the run *cmd* starts, and its model when its tab or project has one.

        The model a task runs on is the command's own (``model``), else
        the one picked in its tab (:meth:`TabRegistry.picks`: the picks
        every page shows for the tab, whichever page sent the command),
        else the default of the run's project
        (:func:`~kiss.agents.sorcar.projects.run_project`), else the
        daemon's.  The folder of a task in no project is settled alike:
        the command's own (``workDir``), else the one picked in its tab,
        else the daemon's.  A task in a project runs in the project's
        default folder, its own or else the daemon's, whatever folder
        its command names or its tab picked: the folder shown in the
        bottom strip has no say in a project.  Only a sub-agent
        dispatch (``parentTaskId``) keeps the folder its command names,
        the one its calling task sends it to.

        ``_cmd_run`` calls this once the run's chat is known
        and before the run is announced: ``cmd["workDir"]`` holds the
        folder from here on, so the tab's registry row, the ``clear``
        event and the run name one folder, and a picked model or a
        project's default model is on the command like one the page
        sent (a SEA's own ``work_dir`` or ``model`` still replaces
        either).  A picked folder is used like one the command names: a
        task whose folder is gone is started there all the same, and
        its agent creates the folder.  A project folder that is not an
        existing directory named by its absolute path, or is a
        file-system root, is passed over with a warning.

        The daemon's folder is the owner's choice and the default of
        the owner's tasks alone.  A guest's task runs in the folder its
        command, its tab or its project names when that is the guest's
        to work in, and else in the work folder of the guest's home
        (:func:`_run_folder`): also when none of them names a folder,
        whether or not the guest may work in the daemon's.

        Args:
            cmd: The ``run`` command, completed in place.
            chat_id: The chat the run was admitted on.
        """
        picked_folder, picked_model = self.tab_registry.picks(cmd.get("tabId", ""))
        project = projects.run_project(chat_id, self._named_project(cmd, chat_id))
        if project is not None and not cmd.get("parentTaskId"):
            cmd["workDir"] = ""
        elif not cmd.get("workDir") and picked_folder:
            cmd["workDir"] = picked_folder
        if not cmd.get("model") and picked_model:
            cmd["model"] = picked_model
        settings = projects.stored_settings(project)
        if not cmd.get("workDir"):
            folder = settings.get("default_work_dir", "")
            if folder and not (
                os.path.isabs(folder) and os.path.isdir(folder) and not is_root_dir(folder)
            ):
                logger.warning(
                    "The project's default folder %s cannot be used; the task runs in %s",
                    folder, _run_folder(self._sender(cmd).viewer, "") or self.work_dir,
                )
                folder = ""
            cmd["workDir"] = folder
        if not cmd.get("model") and settings.get("default_model"):
            cmd["model"] = settings["default_model"]
        cmd["workDir"] = _run_folder(self._sender(cmd).viewer, cmd["workDir"]) or self.work_dir

    @staticmethod
    def _sender_context(viewer: access.Viewer) -> AbstractContextManager[object]:
        """Return the context a task of *viewer* runs in, to be entered around all of it.

        The owner's (and nobody's: the scheduler's) is no guest context,
        whatever the calling thread started with.  This daemon serves
        one user, the owner, and keeps no files for anybody else: a
        task of somebody else's is refused.  A daemon that serves
        several users answers the guest context with the guest's store
        held open, so that the files, keys, settings and programs of
        the task are the guest's own from its first step to its last.

        Args:
            viewer: Who the task acts for.

        Raises:
            kiss.core.guest.Refused: *viewer* is not the owner; the
                text is the reason.
        """
        if viewer.owner:
            return user_context.use(None)
        raise guest.Refused(user_store.NO_STORES)

    @staticmethod
    def _own_api_keys() -> dict[str, str]:
        """Return the API keys whoever is current stored for themselves; none for the owner.

        What a run adds to its overlay
        (:func:`kiss.core.config.run_overlay`) before its project's
        fields.  This daemon serves one user, the owner, whose keys are
        the machine's: nothing is added.  A daemon that serves several
        users answers the keys of a guest's own store.
        """
        return {}

    @staticmethod
    def _guest_run_refusal(cmd: dict[str, Any], model: str) -> str:
        """Return why a guest may not have the run of *cmd* on *model*; ``""`` when they may.

        Asked for a run whose sender is not the owner.  This daemon
        serves one user, the owner, and lets nobody else in: it has
        nothing to refuse.  A daemon that serves several users says
        here what is the owner's alone.

        Args:
            cmd: The ``run`` command, after its SEA settled its fields.
            model: The model the run is about to start on.
        """
        return ""

    @staticmethod
    def _guest_config_refusal(model_config: object) -> str:
        """Return why a guest may not send *model_config* with a run; ``""`` when they may.

        Asked for a run whose sender is not the owner, about the
        ``modelConfig`` its command carries, before the run's SEA is
        applied.  This daemon serves one user, the owner: it has nothing
        to refuse.  A daemon that serves several users says here which
        keys of a model configuration a guest may set.

        Args:
            model_config: The command's ``modelConfig`` as it was sent.
        """
        return ""

    def _removed_user_refusal(self, cmd: dict[str, Any]) -> str:
        """Return why the sender of *cmd* has no task started here any more; ``""`` when they do.

        Asked before anything works for the sender of a command: where
        a message is taken for a running task, or as a question about
        a chat at rest (``_cmd_run``, ``_cmd_append_user_message``),
        before a run opens what is its sender's
        (:meth:`_sender_context`), before it asks the classifier,
        before each of its blocks, and for each message a finished run
        left over.  This daemon serves
        one user, the owner, whom nobody takes off: it has nothing to
        refuse.  A daemon that serves several users says here whom its
        owner let in and lets in no longer; it tells one stay of a user
        from the next by the epoch it stamps their commands with
        (``userEpoch``, see ``ServerApi._stamp_sender``), which goes
        with the sender wherever a prompt is queued or handed on
        (:func:`~kiss.server.json_printer.epoch_of`) and is kept for a
        registered run (``AgentState.sender``).

        Args:
            cmd: The command, stamped with its sender.
        """
        return ""

    def _asking(self, tab_id: str, task_id: str) -> AbstractContextManager[None]:
        """Return what the session that answers a question is dispatched in.

        Called on the thread that delivers the question (``/ask``),
        typed in the tab *tab_id* about the task *task_id*; what is
        returned is entered around the ``run`` that is sent to the
        daemon for the answering session
        (``_dispatch_ask_side_channel``).  That ``run`` comes in on
        the connection of a program on this machine, which says
        nothing of who asked: a daemon that serves several users keeps
        that here, for where it stamps the run.  This daemon serves
        one user, and has nothing to keep.

        Args:
            tab_id: The tab the question was typed in.
            task_id: The task it is about.
        """
        return nullcontext()

    def _enter_project(self, cmd: dict[str, Any], chat_id: str) -> dict[str, Any]:
        """Put the run's chat in the project *cmd* names; return its project's settings.

        A string ``projectId`` on the command is the project the page
        lists the chat in (``""``: none): the chat is moved there and
        every page told (:meth:`_move_chat_to_project`), when the
        run's sender may move it (:meth:`_named_project`).  The settings
        returned are those of the project the chat is in afterwards.  The calling
        context's ``Config`` overlay (:func:`kiss.core.config.run_overlay`,
        opened by :meth:`_run_task`) gets the API keys a guest stored
        for themselves (:meth:`_own_api_keys`), then that project's
        switches and, in a run of the project's creator, its API keys;
        and a project that drives the user's Chrome has the
        bridge started for its task.

        Args:
            cmd: The ``run`` command.
            chat_id: The run's chat; ``""`` when it has none yet (the
                run is then in no project).

        Returns:
            What the chat's project overrides
            (:func:`~kiss.agents.sorcar.projects.run_settings`).
        """
        named = self._named_project(cmd, chat_id)
        if isinstance(named, str):
            self._move_chat_to_project(chat_id, named)
        settings = projects.run_settings(chat_id)
        # For the picker's hand-back at the run's end (``_run_task``).
        cmd["_project_model"] = settings.get("default_model", "")
        overlay = config_module.current_run_overlay()
        if overlay is not None:
            overlay.update(self._own_api_keys())
            overlay.update(projects.overlay_fields(settings))
        if settings.get("chrome_bridge"):
            chrome_bridge.start_if_enabled(True)
        return settings

    def _move_chat_to_project(self, chat_id: str, project_id: str) -> None:
        """Put *chat_id* in *project_id* (``""``: none) and tell every page (``chatProject``).

        A project that is gone leaves the chat where it is.  The move
        and its event are one hold of the projects' publication lock,
        as a ``setChatProject`` command's are: a ``getProjects`` reply
        read before the move is sent before the move's event, so what a
        page is sent last is what the database holds.

        A Stop is injected into this thread.  It lands while a lock is
        waited for, the publication lock (``locked_call`` takes it in
        slices and cannot leak it) or the history database's, and is
        held back for two short steps alone: the start of the thread
        below and the event's hand-over to the event loop.  Raised once
        the row is written and before that hand-over, it left the chat
        in the project and every page showing it in none: a thread no
        Stop reaches, started before the store, sends the event then
        (:meth:`_tell_cut_chat_move`).

        Lock order: the publication lock is taken with no lock held (the
        run's thread holds none here, and no holder of ``_state_lock``
        takes it), and under it come the history database's lock and
        then the printer's delivery lock.  The broadcast hands the event
        to the event loop: no socket is written under the lock.

        The tabs of a connected user who reaches the chat otherwise
        after the move (it entered or left a project that is shared
        with them) are then shown what that user may see
        (``AgentServer.revoke``), as after a ``setChatProject`` command.

        Args:
            chat_id: The run's chat; ``""`` when it has none yet.
            project_id: The project the run's command names.
        """
        # Imported here, not at the top: ``commands`` imports this module.
        from kiss.server.commands import _PROJECTS_PUBLISH_LOCK, mode_of

        if _chat_project(chat_id) == project_id:
            return
        viewers = list(self.printer.connected_viewers().values())
        reached = [mode_of(viewer, "chat", chat_id) for viewer in viewers]
        locked_call(_PROJECTS_PUBLISH_LOCK, self._publish_chat_move, chat_id, project_id)
        for viewer, before in zip(viewers, reached):
            if mode_of(viewer, "chat", chat_id) != before:
                self.revoke(viewer.user)

    def _publish_chat_move(self, chat_id: str, project_id: str) -> None:
        """Under the projects' publication lock: store the move, hand its event to the printer.

        A chat already in *project_id* has nothing to store.  The store
        of any other waits for the history database with no Stop held
        back, so it can be cut once its row is written:
        :meth:`_tell_cut_chat_move`, started first, waits for this
        thread's hold of the publication lock to end and sends the
        event this thread did not.
        """
        left = _chat_project(chat_id)
        if left == project_id:
            return
        told: list[bool] = []  # filled inside the hand-over, which no Stop cuts
        teller = threading.Thread(
            target=self._tell_cut_chat_move, args=(chat_id, project_id, left, told),
            name="kiss-chat-move", daemon=True,
        )
        tool_interrupt.call_without_injection(teller.start)
        try:
            moved = _set_chat_project(chat_id, project_id)
        except LookupError:
            moved = False
        if moved:
            tool_interrupt.call_without_injection(
                self._tell_chat_project, chat_id, project_id, left, told,
            )

    def _tell_chat_project(
        self, chat_id: str, project_id: str, left: str, told: list[bool],
    ) -> None:
        """Hand the ``chatProject`` of a stored move to the printer and note it in *told*.

        The events are a ``setChatProject`` command's
        (``_CommandsMixin._publish_chat_project``, which *left*, the
        project the chat was in before, is for), sent as global
        events: from the run's thread they would otherwise be copies of
        the run's task, recorded with its events.
        """
        self._publish_chat_project(chat_id, project_id, left=left, global_events=True)
        told.append(True)

    def _tell_cut_chat_move(
        self, chat_id: str, project_id: str, left: str, told: list[bool],
    ) -> None:
        """Thread body: send the event of a move whose run was cut before it sent it.

        The publication lock is the run's until its move has ended or
        was cut.  A move not in *told* by then is read under the lock:
        the event is sent when the database holds it, and nothing is
        when the store wrote no row.

        Then, cut or not, what somebody wrote into the chat with ask
        through the project it left waits no longer
        (``_CommandsMixin._end_void_writes``): dropped by this thread,
        which no Stop reaches, and outside the publication lock, which
        the lock of the waiting messages is never taken under.
        """
        # Imported here, not at the top: ``commands`` imports this module.
        from kiss.server.commands import _PROJECTS_PUBLISH_LOCK

        try:
            with _PROJECTS_PUBLISH_LOCK:
                if not told and _chat_project(chat_id) == project_id:
                    self._tell_chat_project(chat_id, project_id, left, told)
            self._end_void_writes()
        finally:
            _close_thread_db()

    def _take_continued_task(self, cmd: dict[str, Any], tab_id: str, chat_id: str) -> str:
        """Take the task the run of *cmd* continues: the one the user loaded in *tab_id*.

        That is the task the page names (wire field ``continueTaskId``,
        :func:`_continued_task_named`: a CHATS click on a task the tab
        already showed, which asks the daemon for nothing) or else the
        task the tab was opened at when the run was admitted
        (``_opened_task``, stamped by ``_cmd_run``: a replay may unpin
        the tab during the run's setup), for a direct caller's run the
        one it is opened at now (:meth:`_take_opened_task_pin_locked`).
        The pin is consumed either way: the page's click is the later
        one.  A task the run's sender may not read is not continued.

        Args:
            cmd: The ``run`` command.
            tab_id: The UI tab the run was launched from.
            chat_id: The chat the run is on; ``""`` when not known yet.

        Returns:
            The task id, or ``""`` when the run continues its chat's
            last task (the last its sender may read).
        """
        opened = locked_call(self._state_lock, self._take_opened_task_pin_locked, tab_id, chat_id)
        task_id = _continued_task_named(cmd) or cmd.pop("_opened_task", opened)
        if task_id and not self._sender(cmd).mode("task", task_id):
            return ""
        return task_id

    def _subscribe_launching_tab_locked(self, task_id: str, chat_id: str, tab_id: str) -> None:
        """Under ``_state_lock``: subscribe the launching *tab_id* to *task_id*'s stream.

        Headless when the tab shows on no surface
        (:meth:`_launching_tab_headless`).  One closed on every surface
        already (its state is ``frontend_closed``: a close in the run's
        setup window, or during an earlier subtask of a sequential run)
        stays no viewer, so the close's decision stands —
        its copies go to local clients and to the streams that
        addressed the tab, no page of this daemon
        (:meth:`JsonPrinter.cleanup_tab`).  Decided under the lock the
        close marks the tab closed under
        (``_drop_tab_state_locked``) and a reopen commits its
        publication under (``_commit_replay_publication``), so
        neither interleaves with this subscription.

        Not at all when a replay bound the tab to another chat since
        the run was admitted: that replay's commit dropped the tab's
        subscription to this run (the tab shows the other chat's
        transcript), and a row allocated afterwards (the run's first,
        when the replay landed in its setup, or a later subtask's)
        must not bring the run's stream back into it.  The rule of
        :meth:`_subscribe_idle_viewer_locked`, except that a tab with
        no chat view is this run's (a direct ``_run_task`` caller's).

        Nor when the tab is closed and no connected client addressed
        it (:meth:`_headless_client_task`): the close keeps the
        subscription for those clients alone and the end of the last
        of them releases it (``drop_connection_state``), so the copies
        of a row allocated afterwards would be sent for nobody.

        Args:
            task_id: The task's allocated ``task_history`` row id.
            chat_id: The chat the task runs on.
            tab_id: The UI tab the task was launched from.
        """
        if self._tab_chat_views.get(tab_id, chat_id) != chat_id:
            return
        state = agent_state.find_by_tab(tab_id)
        if (
            state is not None
            and state.frontend_closed
            and not self._headless_client_task(tab_id, state)
        ):
            return
        self.printer.subscribe_tab(
            task_id,
            tab_id,
            headless=state is not None and self._launching_tab_headless(tab_id, state),
        )

    def _run_task_inner(self, cmd: dict[str, Any]) -> None:
        """Inner implementation of _run_task (without the status guarantee)."""
        prompt = cmd.get("prompt", "")
        # A ``/xxx text`` slash command (rewritten by ``_run_task``)
        # executes ``text`` against the SEA, but the tab's task-panel
        # text, ``state.last_user_prompt`` and every persistence path
        # show the raw ``/xxx text`` the user typed.
        _raw_display = cmd.get("displayPrompt")
        display_prompt = _raw_display if isinstance(_raw_display, str) else prompt
        # Whose run this is.  ``_run_task`` entered that user's context:
        # nothing of a guest's run happens outside it, where the files
        # and programs below would be the owner's.
        viewer = self._sender(cmd).viewer
        if not _in_context_of(viewer):
            raise guest.Refused("This task was not started as the user who sent it.")
        work_dir = _run_folder(viewer, cmd.get("workDir") or "") or self.work_dir
        active_file = cmd.get("activeFile")
        if not viewer.owner and (
            not isinstance(active_file, str) or guest.readable(active_file, work_dir)
        ):
            # The file open in a guest's editor is named to the run
            # only when it is one the guest may read.
            active_file = None
        # Caller-supplied custom base system prompt (wire field
        # ``systemPrompt``).  Non-blank replaces the default SYSTEM.md
        # prompt for the agent and its sub-agents; anything else
        # (absent, None, non-string, blank) runs as usual.
        _raw_system_prompt = cmd.get("systemPrompt")
        system_prompt_override = _raw_system_prompt if isinstance(_raw_system_prompt, str) else ""
        # Caller-supplied append-only suffixes (wire fields
        # ``appendToSystemPrompt`` / ``appendToPrompt``).  Untrusted
        # input: anything but a string (absent, None, wrong type)
        # appends nothing.
        _raw_append_sys = cmd.get("appendToSystemPrompt")
        append_to_system_prompt = _raw_append_sys if isinstance(_raw_append_sys, str) else ""
        _raw_append_prompt = cmd.get("appendToPrompt")
        append_to_prompt = _raw_append_prompt if isinstance(_raw_append_prompt, str) else ""
        # Decoded here, on the worker, after ``_cmd_run`` registered
        # the run: a Stop sent during a slow HEIC transcode must find
        # the run.
        attachments = decode_attachments(cmd.get("attachments", []))
        start_ms = int(cmd.get("_start_ms") or 0)

        tab_id = cmd.get("tabId", "")
        state = self._resolve_run_state(cmd)
        model = cmd.get("model") or self._tab_model(tab_id)
        if not viewer.owner:
            not_for_guests = self._guest_run_refusal(cmd, model)
            if not_for_guests:
                raise guest.Refused(not_for_guests)

        agent = locked_call(self._state_lock, _ensure_agent, state)
        agent._tab_id = tab_id
        # A ``run_agent`` dispatch on behalf of a calling task (wire
        # fields ``parentTaskId`` / ``parentTabId``, see
        # ``daemon_client.run``) runs as that task's SUB-AGENT, so the
        # run gets the sub-agent frontend contract:
        # ``ChatSorcarAgent.run`` self-broadcasts ``new_tab`` (every
        # client viewing the parent opens a nested sub-agent tab), the
        # history row nests under the parent task via the persisted
        # ``subagent`` extra (restore included), and ``task_settings``
        # reports ``is_subagent``.  Set unconditionally: a reused
        # agent must not carry a previous run's parentage.
        _raw_parent_task_id = cmd.get("parentTaskId")
        parent_task_id = _raw_parent_task_id.strip() if isinstance(_raw_parent_task_id, str) else ""
        # An SEA run (``seaPath``, e.g. the SEA an
        # ``/xxx text`` relay dispatches) or another agent's sub-task
        # (``parentTaskId``) is not a user typing into a chat box: a
        # task that is nothing but a path is the script's/parent's
        # business (``/git_extract_knowledge /path/to/repo`` indexes
        # the repository), not a request to open it — see
        # ``ChatSorcarAgent.run`` and ``bare_path_task``.
        _raw_sea_path = cmd.get("seaPath")
        _sea_run = bool(
            _raw_sea_path.strip() if isinstance(_raw_sea_path, str) else "",
        )
        # Recorded in the row's ``sea`` column (see ChatSorcarAgent.sea_name).
        agent.sea_name = sea_stem(Path(str(_raw_sea_path).strip())) if _sea_run else ""
        # Set both parts of the history mark on every run: the scheduler
        # flag from ``_run_task`` and the command origin from dispatch.
        # A reused agent must not keep a previous run's marking.
        agent.is_cron_job = bool(cmd.get("cronJob"))
        agent.automatic = cmd.get("automatic")
        # Recorded in the row's ``user`` column (see ChatSorcarAgent.user):
        # whose command this is, as ``ServerApi.dispatch`` stamped it.  A
        # sub-task runs for its parent's user, as its row will say
        # (``persistence._add_task``), and for nobody when the parent
        # has none: its own command came over the dispatching agent's
        # connection, the machine's.  The stamp stands when the parent's
        # row is on another machine, whose daemon named that user
        # (``RemoteTabs.route``).
        _raw_user = cmd.get("user")
        _stamped_user = _raw_user if isinstance(_raw_user, str) else ""
        agent.user = (
            _task_user(parent_task_id, _stamped_user) if parent_task_id else _stamped_user
        )
        # What that user may read of the chat: the run continues the
        # latest task among it and inherits nothing outside it.  Set
        # unconditionally, like the user.
        agent.readable_tasks = access.visible_tasks_sql(viewer)
        # A task of theirs that follows one shared with them in full
        # mode is shared with them (``persistence._add_task``); not a
        # sub-task, and nothing for whoever owns every row.
        agent.follows = (
            (viewer.user, agent.readable_tasks)
            if viewer.user and not (viewer.owner and not viewer.others) and not parent_task_id
            else None
        )
        # The verdict ``cron_agent.is_unattended`` reads (``_unattended``
        # was decided on the submitted text in ``_run_task``, before a
        # SEA's ``prompt()`` could drop the preamble).
        agent.is_unattended = bool(cmd.get("_unattended"))
        # Not for a guest either: the opener works on the desktop of
        # this machine, which is its owner's, and looking the path up
        # would tell a guest which files exist outside their reach.
        _open_bare_path = viewer.owner and not _sea_run and not parent_task_id
        _raw_parent_tab_id = cmd.get("parentTabId")
        parent_tab_id = _raw_parent_tab_id if isinstance(_raw_parent_tab_id, str) else ""
        agent._subagent_info = (
            {
                "parent_task_id": parent_task_id,
                "parent_tab_id": parent_tab_id,
                # Reviewer sub-tree marker (see fanout_guard): a
                # daemon-dispatched child of a reviewer gets the same
                # read-only ``review`` tool profile.  The EFFECTIVE
                # prompt is re-checked here because a SEA's
                # ``prompt()`` override (applied above by
                # ``apply_sea``) can turn an innocuous
                # dispatch into a review task after the caller-side
                # check in ``agent_dispatch._dispatch`` already passed.
                "reviewer": bool(cmd.get("parentReviewer"))
                or _is_review_task(str(cmd.get("prompt", "") or "")),
                # A side channel (the /ask answerer) reports into the
                # parent's transcript.  Persisted with the child's row
                # (see persistence._add_task).
                "side_channel": bool(cmd.get("sideChannel")),
            }
            if parent_task_id
            else None
        )
        # Mirror the marking onto the server state:
        # ``state.is_subagent`` gates the parent-tab resolution for
        # NESTED spawns (``_resolve_parent_tab_id_for_sub`` skips
        # sub-agent states), and the pre-registered server-owned state
        # is re-keyed — never re-created — by the printer bridge, so
        # nothing else ever stamps it.
        state.parent_task_id = parent_task_id or None
        if state.chat_id:
            agent._chat_id = state.chat_id
        state.chat_id = getattr(agent, "chat_id", "") or state.chat_id
        project_settings = self._enter_project(cmd, state.chat_id)

        # ``/xxx help`` never runs the SEA (and needs no model): the
        # task's result is the SEA's ``description()`` text, or the
        # diagnostic when the script is broken or lacks the getter.
        # Returning here is safe — ``_run_task``'s ``finally`` still
        # broadcasts ``status running:False``.  The SEA's code runs
        # on this thread and the loader folds every raise into its
        # diagnostic (``help``) or report (``check``) — a Stop's
        # injected interrupt included — so a stop requested meanwhile
        # is honoured here, as after the worktree retire below: a
        # cancellation ``_run_task`` acknowledges, never a persisted
        # help row quoting the interrupt.
        if isinstance(display_prompt, str) and display_prompt:
            try:
                help_text = help_text_if_command(display_prompt)
                help_ok = True
            except SeaError as exc:
                help_text, help_ok = str(exc), False
            if help_text is not None:
                if locked_call(self._state_lock, _stop_requested, state):
                    raise KeyboardInterrupt("Stopped during /xxx help")
                # The answer is complete: a Stop from here on has nothing
                # to interrupt, and the follow-ups queued meanwhile run
                # next (see ``_end_run_before_loop``).
                locked_call(self._state_lock, _end_run_before_loop, state)
                self._finish_sea_help_task(
                    state,
                    prompt=display_prompt,
                    text=help_text,
                    success=help_ok,
                    tab_id=tab_id,
                    model=str(model or ""),
                    work_dir=str(work_dir or ""),
                    start_ms=start_ms or int(time.time() * 1000),
                    sent_files=wire_entries(cmd.get("attachments")),
                    continued_task_id=self._take_continued_task(cmd, tab_id, state.chat_id),
                )
                return

        # The run's model configuration, resolved ONCE for the
        # classifier and the run: the client-sent ``modelConfig``,
        # else a settings-panel custom model's (a ~/.kiss/MY_MODELS.json
        # entry carrying an endpoint) OWN endpoint / key / headers,
        # else the global config's.  The classifier must call the same
        # endpoint as the run — a custom-endpoint model routed by name
        # to the default provider fails or stalls there.  A sent
        # configuration of framework flags alone (a SEA's ``plain_io:
        # true``) keeps that endpoint (``framework_flags_over``).
        _vcfg = projects.config_with(load_config(), project_settings)
        _raw_model_config = cmd.get("modelConfig")
        _own_config = custom_model_config(model)
        _model_config = _own_config or build_model_config(_vcfg)
        _agent_model_config = (
            framework_flags_over(_raw_model_config, _model_config)
            if isinstance(_raw_model_config, dict)
            else None
        )
        # A run whose effective configuration names an endpoint never
        # needs a vendor key: ``model_info.model`` builds the
        # OpenAI-compatible adapter for that ``base_url`` whatever the
        # name, so a settings-panel custom model (listed in the picker
        # by ``_get_models``) is admitted under any name the catalog or
        # ``MY_MODELS.json`` can price.
        _effective_config = (
            _agent_model_config if _agent_model_config is not None else _model_config
        )
        # Whose endpoint the run has (its model's own registry one, or a
        # gateway it was sent to) is said from this read: the registry may
        # lose or gain the model's entry before the agent starts (the
        # classifier's round trip is in between), and ``set_model`` hands
        # a model's own endpoint to no other model.  A sub-task that runs
        # on the configuration its caller sent has the caller's word for
        # it (``modelOwnsEndpoint``), from the read that configured the
        # caller: this one is later still.
        _stated = cmd.get("modelOwnsEndpoint")
        _owns_endpoint = (
            _stated
            if isinstance(_stated, bool)
            and isinstance(_raw_model_config, dict)
            and _effective_config is _raw_model_config
            else endpoint_is_own(_own_config, _effective_config)
        )
        _has_endpoint = bool(_effective_config and _effective_config.get("base_url"))
        _endpoint_run = _has_endpoint and is_known_model(model)
        available = get_available_models()
        # An effort alias the catalog does not list runs as its base model.
        # Codex applies its level, and so does every Claude adapter (the
        # suffix of a Claude name is always its effort), so only a
        # ``codex/`` alias (``codex/gpt-6-astra-xhigh``) or a Claude one
        # (``claude-opus-5-6-high``) is admitted on its base, under a name
        # that has a price: an alias only a registry entry without prices
        # names is no model, and its first call was sent and not billed.
        runnable = model in available or (
            (model.startswith("codex/") or bool(claude_alias_level(model)))
            and _strip_thinking_alias(model) in available
            and is_known_model(model)
        )
        if not _endpoint_run and (not available or (model and not runnable)):
            refusal = "No model available.  Set at least one API key in the environment."
            if model and _has_endpoint:
                # The run has its endpoint and lacks only a price: the picker
                # lists the settings' custom endpoint as ``custom/<tail>``
                # whether or not the registry prices that name, and no
                # vendor key would admit it.  The entry may be absent, or
                # present without a field its price needs (the settings
                # refuse to add a second entry of the name), hence both
                # remedies.
                refusal = (
                    f'No model available under the name "{model}": its endpoint is set,'
                    " but MY_MODELS.json has no complete entry for it (prices and a"
                    " context length), so its runs cannot be priced.  Add it as a custom"
                    " model in the settings, or complete its entry in that file."
                )
            elif available:
                # Other models are usable and only the run's own is not (a
                # router's pick, a typo): name it instead of asking for an
                # API key the user may already have.
                refusal = (
                    f'No model available under the name "{model}".  Pick another'
                    " model or configure its provider (API key or CLI)."
                )
            locked_call(self._state_lock, _end_run_before_loop, state)
            self._broadcast_early_failure(refusal, state, tab_id)
            return

        activated, stop_event = locked_call(
            self._state_lock,
            self._activate_run,
            state,
            cmd,
            tab_id,
        )
        if not activated:
            return
        self.printer._thread_local.stop_event = stop_event

        self._broadcast_early_prompts(
            display_prompt,
            active_file,
            tab_id,
            system_prompt_override,
            append_to_system_prompt,
            append_to_prompt,
            agent.user,
        )

        # Pre-run task classification (kiss.agents.sorcar.task_classifier),
        # resolved HERE so the "Classifying task…" phase is shown while
        # the model round trip runs.  The verdict (is the task simple,
        # which picks the lite system prompt) is pre-seeded into the
        # agent (``classify_task_for_run``), which reuses it instead of
        # re-classifying inside the run.
        # Per-run classification toggle: the ``classifyTasks`` wire
        # field (``auto_classify`` on ``kiss.server.sorcar.run``).
        # Absent or malformed means "no override" — the persisted
        # "Classify tasks before running" setting decides, exactly
        # like ``useWebTools`` falls back to "Use web tools".
        _raw_classify = cmd.get("classifyTasks")
        _classify_enabled = _raw_classify if isinstance(_raw_classify, bool) else None
        _classify_task_text = prompt + append_to_prompt
        # Decided here, once, for the phase line and the model call
        # alike: a run without the edit tools, or on the caller's base
        # prompt, ignores the verdict, so classifying it would only
        # cost and delay the launch.  The agent names the profile of a
        # run that names none (``review`` for a reviewer's child), once
        # it holds this run's name instead of its previous run's.
        _seed_profile = _seed_tool_profile(cmd.get("toolProfile"))
        if _seed_profile is not None:
            agent._tool_profile_name = _seed_profile
        if _seed_profile is None or not classification_chooses_prompt(
            resolve_tool_profile(agent._tool_profile(_classify_task_text)),
            _seed_profile != NO_TOOLS_PROFILE,
            system_prompt_override,
        ):
            _classify_enabled = False
        # No model is asked for a sender who is a user no more, the
        # classifier's included.
        refusal = self._removed_user_refusal(cmd)
        if refusal:
            raise guest.Refused(refusal)
        if classification_enabled(_classify_enabled):
            # The classifier is a blocking model round trip (seconds);
            # tell the user what the wait is (cleared below, once the
            # previous worktree is retired too).
            self.printer.broadcast_launch_phase("Classifying task…", tab_id=tab_id)
        agent.classify_task_for_run(
            model_name=model,
            task=_classify_task_text,
            model_config=_effective_config,
            enabled=_classify_enabled,
        )
        if getattr(agent, "_wt_pending", False):
            # A worktree left pending by an earlier run on this tab
            # (stopped, or never merged) is preserved on its own
            # ``kiss/wt-*`` branch before this run starts: a new task
            # must not inherit it, and it is never merged behind the
            # user's back.  The retire rewrites ``.kiss-worktrees``
            # and commits with an LLM-generated message, so it holds
            # the merge claim exactly as a merge does:
            # ``_state_owns_thread`` then refuses the Stop watchdog's
            # asynchronous ``KeyboardInterrupt``, which would
            # otherwise land mid-sequence.  A Stop pressed meanwhile
            # is honoured right after.
            prior_claim = locked_call(self._state_lock, _claim_merge, state)
            try:
                agent._retire_after_task_saved()
            finally:
                locked_call(self._state_lock, _set_merge_claim, state, *prior_claim)
            if locked_call(self._state_lock, _stop_requested, state):
                raise KeyboardInterrupt("Stopped during worktree retire")
        inherit_worktrees = getattr(agent, "inherit_worktrees", None)
        if callable(inherit_worktrees):
            inherit_worktrees(_inherited_isolated_repos(cmd, parent_task_id))
        self.printer.broadcast_launch_phase("", tab_id=tab_id)

        continued_task_id = self._take_continued_task(cmd, tab_id, state.chat_id)
        if continued_task_id:
            agent.resume_from_task_id(continued_task_id)

        logger.info(
            "Task started: tab_id=%s model=%s prompt=%r",
            tab_id,
            model,
            user_context.log_text(prompt),
        )
        result_summary = "Agent Failed Abruptly"
        # The agent's own ``finish(suggested_next_task=...)`` proposal;
        # empty on every failure path, so no bar is shown.
        suggested_next_task = ""
        task_end_event: dict[str, Any] | None = None
        sub_start_ms = start_ms
        # A failure before the first ``agent.run`` (SEA, config)
        # must not report the previous run's usage of a reused agent.
        _zero_usage_counters(agent)
        task_history_id: str | None = None
        owed_done_row: str | None = None
        # The intermediate rows whose ``subagentDone`` went out
        # (``_send_block_done``).
        done_sent: set[str] = set()
        try:
            subtasks = parse_task_tags(prompt)
            if _sea_run:
                # An SEA run (a ``/xxx text`` command, a
                # ``run_agent`` child) gets its text as ONE atomic
                # task: ``<task>`` blocks in it are the SEA's to
                # interpret, and splitting them here would hand the
                # SEA one fragment (``hello`` out of ``ask /repo what
                # does <task>hello</task> mean?``) and lose the rest.
                subtasks = [prompt]
            if append_to_prompt:
                # The suffix is part of the EXECUTED prompt: appending
                # here (once per subtask, before the loop) keeps the
                # agent run, ``state.last_user_prompt``, and the
                # per-subtask persistence all consistent.
                subtasks = [t + append_to_prompt for t in subtasks]
            # The files each subtask runs with: the submission's for
            # its own ``<task>`` blocks, a queued follow-up's own.
            subtask_files: list[list[Attachment] | None] = [attachments] * len(subtasks)
            # What each subtask's transcript shows of those files is
            # built from their wire entries (``wire_entries``).
            subtask_sent = [wire_entries(cmd.get("attachments"))] * len(subtasks)
            # The task each subtask continues when it is not the one
            # before it: a queued follow-up's, sent after its sender
            # loaded a task (the run's own load is its first subtask's,
            # taken above).
            subtask_parents: list[str] = [""] * len(subtasks)
            # The user each subtask runs for: the submission's sender for
            # its own ``<task>`` blocks, a queued follow-up's own, who
            # may be another user.
            subtask_users: list[str] = [agent.user] * len(subtasks)
            # The same user can type a task into an automatic run, or
            # queue a programmatic run behind a task they typed.
            subtask_origins = [(agent.automatic, agent.is_cron_job)] * len(subtasks)
            # ``load_config()`` fills every key from ``DEFAULTS``, so a
            # literal fallback here would be unreachable code that can
            # only drift away from the one authoritative default.
            _cfg_budget = float(_vcfg["max_budget"])
            _cfg_web = _vcfg["use_web_browser"]
            _agent_budget = coerce_budget_override(cmd.get("maxBudget"))
            # What each subtask may spend, ``None`` for the configured
            # budget: the run's for the submission's ``<task>`` blocks,
            # a queued follow-up's own, and for one sent without a
            # budget the run's again, unless that is the one the user
            # set by hand for the submission's tasks.
            subtask_budgets = [_agent_budget] * len(subtasks)
            _queued_budget = None if user_budget(cmd) is not None else _agent_budget
            _raw_web = cmd.get("useWebTools")
            _agent_web = _raw_web if isinstance(_raw_web, bool) else None
            # Per-run persistent-memory toggle: the ``useMemory`` wire
            # field (``use_memory`` on ``kiss.server.sorcar.run``).
            # Absent or malformed means "no override" (``None``) — the
            # agent then resolves the KISS_USE_MEMORY environment
            # variable / persisted ``use_memory`` setting itself
            # (``sorcar_agent._memory_settings``), so unlike
            # ``useWebTools`` no config fallback is read here: only
            # the setting of the chat's project, when it has one.
            _raw_memory = cmd.get("useMemory")
            _agent_memory = (
                _raw_memory if isinstance(_raw_memory, bool)
                else project_settings.get("use_memory")
            )
            # Per-run context compaction: the ``compaction`` wire field
            # (``compaction`` on ``kiss.server.sorcar.run``, a SEA's
            # ``compaction`` setting, a ``run_agent`` option).  Only an
            # explicit ``False`` turns it off: absent or malformed is
            # the agent's default (on), and the daemon's global
            # Compaction setting (``DEFAULT_CONFIG.tool_output_compaction``,
            # mirrored from the persisted ``compaction`` key) is read by
            # the agent itself at every step.
            _agent_compaction = cmd.get("compaction") is not False
            # Tool profile (``run(tool_profile=...)`` / an agent
            # script's ``tool_profile()``): absent or malformed means
            # the agent's usual choice.  An unknown name is rejected
            # HERE, before the worktree is created and the task row is
            # persisted, so the generic handling below fails the task
            # with the diagnostic instead of leaving a half-set-up run.
            _raw_profile = cmd.get("toolProfile")
            _tool_profile = canonical_tool_profile(
                _raw_profile if isinstance(_raw_profile, str) else ""
            )
            # The run's effective configuration, folded into its
            # ``task_settings`` event (see kiss.agents.sorcar.run_config):
            # the script's provenance record (``apply_sea``),
            # the caller's ``provenance`` / ``timeout`` wire fields and
            # the resolved tool profile.
            _raw_run_config = cmd.get(RUN_CONFIG_FIELD)
            _raw_timeout = cmd.get("timeout")
            agent.run_config = {
                **(_raw_run_config if isinstance(_raw_run_config, dict) else {}),
                "tool_profile": _tool_profile,
                "timeout": _raw_timeout if isinstance(_raw_timeout, int | float) else None,
                "inherited": inherited_keys(cmd.get("provenance")),
            }
            # The record each subtask is published with: the run's.  What
            # it says of the budget is not true of every queued
            # follow-up: one sent with a budget of its own runs under
            # that, and one sent with none, behind a run whose budget
            # its user set by hand, under the default.
            subtask_records = [agent.run_config] * len(subtasks)
            _own_budget_record = without_budget_marks(agent.run_config)
            _no_budget_record = (
                with_default_budget(agent.run_config)
                if user_budget(cmd) is not None
                else agent.run_config
            )
            # Docker image (or ``container:<id>``) the run's shell and
            # file tools execute in; absent or malformed means the host.
            _raw_docker = cmd.get("dockerImage")
            _docker_image = _raw_docker if isinstance(_raw_docker, str) else ""
            # Agent-script hooks (``llm_call_hook`` /
            # ``tool_call_hook``), staged onto the command dict by
            # ``apply_sea``; the signatures are ``ChatSorcarAgent.run``'s.
            _llm_call_hook: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = (
                _staged_hook(cmd, "llmCallHook")
            )
            _tool_call_hook: Callable[[str, dict[str, Any]], Verdict] | None = _staged_hook(
                cmd, "toolCallHook"
            )
            _llm_response_hook: Callable[[LLMReply], Verdict] | None = _staged_hook(
                cmd, "llmResponseHook"
            )

            on_task_id_allocated = partial(
                self._on_run_task_id_allocated,
                source_tab_id=tab_id,
                start_ms=start_ms,
                client_task_id=_client_task_id_of(cmd),
                is_subagent=bool(parent_task_id),
                work_dir=str(work_dir or ""),
            )

            # The SEA's ``system_prompt`` and ``tools`` methods, staged
            # as callables the same way; the run applies them where it
            # assembles its system prompt and builds its toolset.  The
            # ``none`` tool profile strips the run to ``finish`` plus
            # what ``tools()`` returns.
            _system_prompt_hook: Callable[[str], str] | None = _staged_hook(cmd, "systemPromptHook")
            _tools_hook: Callable[[list[Callable[..., Any]]], list[Callable[..., Any]]] | None = (
                _staged_hook(cmd, "toolsHook")
            )
            _append_basic_tools = _tool_profile != NO_TOOLS_PROFILE
            # A ``run_agent`` sub-task (wire field ``inheritTools``)
            # also gets the extra tools of the calling task — the
            # ``tools()`` of ITS SEA, plus those it inherited itself —
            # so the tools the inherited system prompt refers to exist.
            # Not when this run's SEA fixed the whole set with the
            # ``none`` profile.
            _inherited_tools: list[Callable[..., Any]] = []
            if _append_basic_tools and cmd.get("inheritTools") is True:
                _inherited_tools = _parent_extra_tools(parent_task_id)

            # A ``while`` over a growable list, not a ``for``: a
            # steering message of ``<task>`` blocks sent while a
            # subtask runs is queued on
            # ``state.queued_followup_tasks`` (see
            # ``_cmd_append_user_message``) and drained below after
            # the subtask finishes, extending this list so the queued
            # tasks run one-by-one as further sequential subtasks.
            subtask_index = 0
            while subtask_index < len(subtasks):
                task_prompt = subtasks[subtask_index]
                if subtask_parents[subtask_index]:
                    agent.resume_from_task_id(subtask_parents[subtask_index])
                agent.user = subtask_users[subtask_index]
                if not parent_task_id:  # sub-agents keep the parent's cron setting
                    agent.automatic, agent.is_cron_job = subtask_origins[subtask_index]
                agent.run_config = subtask_records[subtask_index]
                # Each subtask's row and failure banner carry that
                # subtask's OWN usage: ``agent.run`` zeroes the
                # counters in its ``_reset`` anyway, and zeroing here
                # first keeps a run that fails anywhere before
                # ``_reset`` (the prompt bookkeeping below included)
                # from reporting the previous run's numbers.
                _zero_usage_counters(agent)
                # A slash command keeps the tab's ``last_user_prompt``
                # on the raw ``/xxx text`` the user typed, so the tab
                # title / history rebind / merge flow all still show
                # what was submitted.
                _is_slash_run = display_prompt is not prompt and subtask_index == 0
                state.last_user_prompt = display_prompt if _is_slash_run else task_prompt
                # Reset per subtask: a later subtask that fails must not
                # publish an earlier subtask's suggestion.
                suggested_next_task = ""
                if subtask_index > 0:
                    sub_start_ms = int(time.time() * 1000)
                # Tells this subtask's row from the previous one's
                # (see ``_subtask_row``).
                row_before_run = getattr(agent, "last_task_id", "") or None
                subtask_failed = False
                subtask_exc: BaseException | None = None
                try:
                    # Asked of every block: whoever takes a user off
                    # this machine stops the runs of that user
                    # (``AgentState.sender``), and a block that starts
                    # after that finds its sender taken off here and
                    # starts nothing.
                    refusal = self._removed_user_refusal(cmd)
                    if refusal:
                        raise guest.Refused(refusal)
                    # Every block runs on the one configuration.
                    agent._launch_owns_endpoint = _owns_endpoint
                    agent_returned = agent.run(
                        prompt_template=task_prompt,
                        model_name=model,
                        work_dir=work_dir,
                        printer=self.printer,
                        current_editor_file=active_file,
                        attachments=subtask_files[subtask_index],
                        ask_user_question_callback=self._ask_user_question,
                        is_parallel=state.use_parallel,
                        max_budget=(
                            _cfg_budget
                            if subtask_budgets[subtask_index] is None
                            else subtask_budgets[subtask_index]
                        ),
                        web_tools=(_agent_web if _agent_web is not None else _cfg_web),
                        live_browser=self.browser_tabs,
                        app_tools=make_app_tools,
                        use_memory=_agent_memory,
                        compaction=_agent_compaction,
                        model_config=_effective_config,
                        tools_hook=_tools_hook,
                        append_basic_tools=_append_basic_tools,
                        inherited_tools=_inherited_tools,
                        # Already part of ``task_prompt`` (see the
                        # ``subtasks`` suffixing above); recorded so a
                        # ``run_agent`` sub-task inherits it.
                        prompt_suffix=append_to_prompt,
                        base_system_prompt=system_prompt_override,
                        _open_bare_path=_open_bare_path,
                        # ``SorcarAgent.run``'s ``system_prompt`` is an
                        # append-only suffix on the base system prompt
                        # — exactly the ``appendToSystemPrompt``
                        # contract.
                        system_prompt=append_to_system_prompt,
                        system_prompt_hook=_system_prompt_hook,
                        llm_call_hook=_llm_call_hook,
                        tool_call_hook=_tool_call_hook,
                        llm_response_hook=_llm_response_hook,
                        tool_profile=_tool_profile,
                        docker_image=_docker_image or None,
                        _skip_persistence=True,
                        # A later subtask's viewers are subscribed
                        # under the run's key so far (its previous
                        # row): they keep their transcript.
                        _on_task_id_allocated=partial(
                            on_task_id_allocated,
                            previous_task_id=state.task_id if subtask_index else None,
                            task_text=str(state.last_user_prompt),
                            sent_files=subtask_sent[subtask_index],
                        ),
                        # Persist the raw ``/xxx text`` (not the SEA's
                        # task text) in the task-history row and the
                        # chat's last-user-prompt cache; every other
                        # run persists as before.
                        _history_prompt=display_prompt if _is_slash_run else None,
                        # This block's start, already carried by the
                        # ``status running:true`` broadcast and the
                        # final row (``_save_task_extra`` below): the
                        # row the agent creates must not date the run
                        # by its own, later, allocation time.
                        _start_ms=sub_start_ms,
                        # The row's id names the run and this block, so
                        # a client back from a lost connection is
                        # answered from the history alone.
                        _task_id=_run_row_id(_client_task_id_of(cmd), subtask_index),
                    )
                    _run_parsed = parse_result_yaml(agent_returned) if agent_returned else None
                    if _run_parsed and _run_parsed.get("summary"):
                        result_summary = str(_run_parsed["summary"])
                    else:
                        result_summary = "No summary available"
                    if (
                        _run_parsed
                        and _run_parsed.get("success") is False
                        and not self._task_printed_a_result(agent)
                    ):
                        # The agent returned a failure without printing
                        # its terminal ``result`` event: only the agent
                        # loop's ``finish`` prints one, and
                        # ``SorcarAgent.run``'s catch-all answers
                        # ``success: False / summary: Task failed with
                        # error: ...`` for an error raised before the
                        # loop started (a work dir that cannot be
                        # created, say). Broadcast it here, as the
                        # raise path below does, else the viewer tab and
                        # a ``run_agent`` caller — local or on another
                        # machine: ``daemon_client`` reads the sub-task's
                        # text from this event — see a bare "Task failed"
                        # with the reason lost.  The summary is HTML,
                        # as in the event a ``finish`` prints.
                        self._broadcast_failure_result(
                            agent=agent,
                            result_summary=result_summary,
                            task_history_id=getattr(agent, "last_task_id", "") or None,
                            tab_id=tab_id,
                            summary_is_html=True,
                        )
                    suggested_next_task = str(
                        (_run_parsed or {}).get("suggested_next_task") or "",
                    ).strip()
                    task_end_event = {"type": "task_done"}
                    if _run_parsed and isinstance(_run_parsed.get("success"), bool):
                        # The agent's own verdict rides on the terminal
                        # event too (the frontend's markTabDone reads
                        # ``success === false``), so a run that ended
                        # with finish(success=False) — a sub-agent's
                        # partial result on budget exhaustion, say — is
                        # not shown as a plain success.
                        task_end_event["success"] = _run_parsed["success"]
                    logger.info(
                        "Agent returned: tab_id=%s task_id=%s summary=%r",
                        tab_id,
                        _subtask_row(agent, row_before_run),
                        user_context.log_text(result_summary),
                    )
                except KeyboardInterrupt as ki:
                    result_summary, task_end_event = self._cancel_outcome(state)
                    subtask_failed = True
                    subtask_exc = ki
                    logger.info(
                        "%s: tab_id=%s task_id=%s",
                        result_summary,
                        tab_id,
                        _subtask_row(agent, row_before_run),
                    )
                except Exception as e:
                    subtask_failed = True
                    subtask_exc = e
                    if locked_call(self._state_lock, _stop_requested, state):
                        # The agent raised while a Stop was pending
                        # (a tool aborted by the stop, typically): the
                        # run is a stop, and acknowledging it here
                        # keeps the watchdog from injecting into the
                        # failure broadcast below, which would have
                        # produced a SECOND terminal result.
                        result_summary, task_end_event = self._cancel_outcome(state)
                        logger.info(
                            "%s (agent raised %s): tab_id=%s task_id=%s",
                            result_summary,
                            type(e).__name__,
                            tab_id,
                            _subtask_row(agent, row_before_run),
                        )
                    else:
                        result_summary = f"Task failed: {e}"
                        task_end_event = {"type": "task_error", "text": str(e)}
                        logger.warning(
                            "Task failed: tab_id=%s task_id=%s error=%s",
                            tab_id,
                            _subtask_row(agent, row_before_run),
                            e,
                            exc_info=True,
                        )
                finally:
                    # ``None`` for a subtask that allocated no row keeps
                    # the teardown below off the previous, already
                    # persisted row, as for an agent that has never
                    # published a row.
                    task_history_id = _subtask_row(agent, row_before_run)
                if subtask_failed:
                    # A failure aborts the queued follow-ups, so no
                    # further drain will happen: close the queue so
                    # late ``<task>`` messages take the steering path
                    # instead of being silently cleared by the
                    # end-of-run cleanup.
                    locked_call(
                        self._state_lock,
                        setattr,
                        state,
                        "followup_queue_closed",
                        True,
                    )
                    already_broadcast = bool(
                        getattr(subtask_exc, "terminal_result_broadcast", False)
                    )
                    if not already_broadcast:
                        self._broadcast_failure_result(
                            agent=agent,
                            result_summary=result_summary,
                            task_history_id=task_history_id,
                            tab_id=tab_id,
                        )
                    break
                # Drain follow-up tasks the user queued mid-run with a
                # ``<task>``-tagged steering message BEFORE deciding
                # whether this subtask is the last one: extending
                # ``subtasks`` here makes the just-finished subtask an
                # intermediate one, so its row is persisted below and
                # the queued tasks then run one-by-one exactly like
                # the subtasks of a multi-``<task>`` submission.
                # A queued ``/xxx`` command runs as its SEA's own run
                # after this one (see ``_drain_followup_subtasks``) —
                # not in a sub-agent, whose leftovers are never re-run
                # (``_release_run_state``): there it stays a subtask.
                # A follow-up of another user is no subtask anywhere.
                queued_snapshot: list[str] = locked_call(
                    self._state_lock, list, state.queued_followup_tasks
                )
                command_index = (
                    None if parent_task_id else _first_command_index(queued_snapshot)
                )
                queued_followups, queued_files = locked_call(
                    self._state_lock,
                    _drain_followup_subtasks,
                    state,
                    subtask_index >= len(subtasks) - 1,
                    command_index,
                    viewer,
                )
                if queued_followups:
                    subtask_files.extend(files or None for files in queued_files)
                    subtask_sent.extend(wire_entries(files) for files in queued_files)
                    subtask_parents.extend(continued_task_of(t) for t in queued_followups)
                    subtask_users.extend(user_of(t) for t in queued_followups)
                    subtask_origins.extend(origin_of(t) for t in queued_followups)
                    subtask_budgets.extend(
                        budget_of(t) or _queued_budget for t in queued_followups
                    )
                    subtask_records.extend(
                        _own_budget_record if budget_of(t) else _no_budget_record
                        for t in queued_followups
                    )
                    if append_to_prompt:
                        # Same executed-prompt suffix contract as the
                        # pre-loop application to the submitted
                        # subtasks.
                        queued_followups = [t + append_to_prompt for t in queued_followups]
                    # The plain text runs: what a follow-up remembers of
                    # its sender (``IdentifiedPrompt``) is taken above.
                    subtasks.extend(str(t) for t in queued_followups)
                if subtask_index < len(subtasks) - 1:
                    self._persist_subtask_row(
                        state,
                        task_id=task_history_id,
                        result_summary=result_summary,
                        model=model,
                        work_dir=work_dir,
                        sub_start_ms=sub_start_ms,
                        # The run goes on from this block: said where a
                        # client the daemon died on finds it
                        # (``_run_goes_on``).
                        end_event={**task_end_event, "run_continues": True},
                    )
                    # The row is final: a stop (or any raise) from here
                    # on must find no row to re-persist as stopped, as
                    # for a run that never allocated one.  A sub-agent's
                    # row is owed its ``subagentDone`` until that is
                    # sent; a Stop landing in between leaves it to the
                    # end of the run, as the last row's.
                    owed_done_row, task_history_id = task_history_id, None
                    if owed_done_row is not None and parent_task_id:
                        # A multi-``<task>`` dispatch allocates one
                        # child row (and broadcasts one ``new_tab``)
                        # per subtask: complete each intermediate
                        # row's sub-agent tab as its subtask ends —
                        # the end-of-run signal below covers only
                        # the LAST row.  Persisted and re-keyed off
                        # the row FIRST, as the last row is signalled
                        # only once its thread slot is released
                        # (C3-F1): the registry reported the finished
                        # row live until the NEXT row re-keyed the
                        # state, so a parent replay landing after the
                        # signal reopened the row as running and
                        # nothing closed it again (A20-1).  The next
                        # row re-keys the state once more
                        # (``_register_agent_task`` finds it by agent).
                        agent_state.rekey(state, uuid.uuid4().hex)
                        # Sent and noted as sent in one step the
                        # injected Stop waits for: raised between
                        # the two, the end of the run sent the
                        # signal that was out a second time.
                        tool_interrupt.call_without_injection(
                            self._send_block_done, done_sent, owed_done_row, model, parent_tab_id,
                        )
                    owed_done_row = None
                    if locked_call(self._state_lock, _stop_requested, state):
                        # A Stop the run sees between two blocks ends
                        # it here, as one injected here would: the
                        # next block would allocate its row and
                        # announce itself before its first model call
                        # noticed the stop.
                        raise KeyboardInterrupt
                subtask_index += 1
        except BaseException as _outer_exc:
            # Raised outside the per-subtask handlers: in the setup
            # before the first ``agent.run`` (an unknown tool profile,
            # the SEA loader, where a stop injected while caller code
            # ran surfaces as an ``SeaError`` wrapping the interrupt)
            # or in the between-subtask bookkeeping, where
            # ``result_summary`` and ``task_end_event`` still carry the
            # finished subtask's success.  Either way the raise is the
            # run's outcome.  A cancellation goes through
            # ``_cancel_outcome`` whatever the summary holds: it
            # acknowledges the stop (without it the watchdog
            # re-injected into the end-of-run cleanup, aborting
            # persistence and the worktree presentation), labels a
            # shutdown as a shutdown, and its label/event replace the
            # success ones so the stopped run is not persisted — and
            # auto-merged — as a completed success.
            if _is_cancellation(_outer_exc, state):
                result_summary, task_end_event = self._cancel_outcome(state)
            else:
                _exc_name = type(_outer_exc).__name__
                result_summary = f"Task failed: {_exc_name}: {_outer_exc}"
                task_end_event = {
                    "type": "task_error",
                    "text": f"{_exc_name}: {_outer_exc}",
                }
            self._broadcast_failure_result(
                agent=agent,
                result_summary=result_summary,
                task_history_id=task_history_id,
                tab_id=tab_id,
            )
        finally:
            _end_run(state, _end_agent_loop)
            end_event_broadcast = False
            # The LAST child row, kept past ``cleanup_task`` (which
            # nulls ``task_history_id``) for the ``subagentDone`` owed
            # to it in the mandatory-cleanup finally below.
            last_row_id = task_history_id or owed_done_row
            if last_row_id in done_sent:
                last_row_id = None
            try:
                # Warnings left by the pre-run retirement of a
                # carried-over worktree (``_retire_previous_worktree``
                # above) are normally broadcast by ``agent.run``.  A failure
                # BEFORE the first ``agent.run`` (tool profile, config,
                # SEA) would otherwise swallow them and the user
                # would never learn where that worktree's work went.
                # The flush is a take-and-clear, so it never
                # re-delivers what ``run`` already broadcast; it sits
                # inside this guarded block so a stop interrupt landing
                # in the broadcast cannot skip the mandatory cleanup.
                _flush_warnings = getattr(agent, "_flush_warnings", None)
                if _flush_warnings is not None:
                    _flush_warnings(self.printer)
                assert task_end_event is not None
                end_ms = int(time.time() * 1000)
                # One shared persistence body with the per-subtask
                # path (C-R2).  ``cleanup=False``: this finally
                # releases the printer's persist-agent itself, below,
                # after the terminal broadcast (S3-08).  A persistence
                # failure is logged inside: the worktree presentation
                # and the file refresh below must still run.
                self._persist_subtask_row(
                    state,
                    task_id=task_history_id,
                    result_summary=result_summary,
                    model=model,
                    work_dir=work_dir,
                    sub_start_ms=sub_start_ms,
                    end_event=task_end_event,
                    end_ms=end_ms,
                    cleanup=False,
                )
                if getattr(agent, "_wt_pending", False):
                    # The agent did not ``commit_and_merge`` its
                    # worktree (the task was stopped, failed, or
                    # finished without merging): the work stays on its
                    # branch for the user to Merge / Discard / keep,
                    # never merged behind their back, and the next run
                    # on this tab preserves it on its branch.  A
                    # worktree without changes has nothing to review:
                    # it is discarded, and the pages are told how that
                    # went (a discard that the repository's lock refuses
                    # leaves the worktree pending).
                    try:
                        self._present_pending_worktree(tab_id, announce_discard=True)
                    except BaseException:
                        logger.debug("Worktree presentation error", exc_info=True)
                locked_call(self._state_lock, setattr, state, "is_task_active", False)
                # ``subagent`` tells the pages a dispatched child's end
                # (its synthetic ``api-…`` tab reaches every remote
                # page) from the user's own task finishing: only the
                # latter plays the "received" sound, and ``cron`` keeps a
                # scheduled run's end silent too.  ``chatId`` is the
                # run's chat: a page that does not have the launching
                # tab finds the chat's project with it, whose sound
                # setting has a say.  Kept on the command for the tabs
                # viewing the run, which ``_run_task`` tells once the
                # run's slot is free.
                cmd["_end_event"] = {
                    **task_end_event,
                    "startTs": start_ms,
                    "endTs": end_ms,
                    "subagent": state.is_subagent,
                    "cron": bool(cmd.get("cronJob")),
                    "chatId": state.chat_id,
                }
                self.printer.broadcast({**cmd["_end_event"], "tabId": tab_id})
                end_event_broadcast = True
                self._refresh_files_after_task(work_dir)
                logger.info(
                    "Task lifecycle complete: tab_id=%s task_id=%s elapsed_ms=%d event_type=%s",
                    tab_id,
                    task_history_id,
                    end_ms - start_ms,
                    task_end_event["type"],
                )
                hist_id = task_history_id
                if hist_id is not None:
                    if suggested_next_task:
                        # The agent proposed the follow-up itself via
                        # ``finish(suggested_next_task=...)``.  The
                        # transient broadcast (one ``tabId``-stamped copy
                        # per watching tab) is never auto-persisted, so
                        # the explicit ``_append_chat_event`` below is
                        # the single persistence path (S3-08) and the
                        # replayed transcript shows the bar exactly once.
                        followup_event: dict[str, Any] = {
                            "type": "followup_suggestion",
                            "text": suggested_next_task,
                        }
                        stamp_event_ts(followup_event)
                        self.printer.broadcast_transient(
                            followup_event,
                            task_id=hist_id,
                            tab_id=tab_id,
                        )
                        _append_chat_event(dict(followup_event), task_id=hist_id)
                    self.printer.cleanup_task(hist_id)
                    task_history_id = None
            except BaseException:  # pragma: no cover — cleanup interrupted
                logger.debug("Cleanup interrupted", exc_info=True)
                # Only emit the terminal event if the normal path did
                # not already broadcast it — a failure AFTER that
                # broadcast (refresh/follow-up/cleanup) must not send
                # the same terminal event twice.
                if task_end_event and not end_event_broadcast:
                    try:
                        cmd["_end_event"] = {
                            **task_end_event,
                            "startTs": start_ms,
                            "endTs": int(time.time() * 1000),
                            "subagent": state.is_subagent,
                            "cron": bool(cmd.get("cronJob")),
                            "chatId": state.chat_id,
                        }
                        self.printer.broadcast({**cmd["_end_event"], "tabId": tab_id})
                    except BaseException:
                        logger.debug(
                            "End-event broadcast failed",
                            exc_info=True,
                        )
            finally:
                # S3-07: mandatory lifecycle/identity cleanup lives in
                # its own ``finally`` so an exception anywhere in the
                # persistence/merge/broadcast block above can no longer
                # leave the tab flagged active or retain its task id,
                # the printer's persist-agent/recording, or the worker
                # thread-local task id.
                locked_call(self._state_lock, setattr, state, "is_task_active", False)
                if parent_task_id and last_row_id is not None:
                    # The completion signal of a run_parallel worker
                    # (``subagentDone`` to every watching tab) is owed
                    # to the LAST row; ``_run_task`` sends it once the
                    # state's thread slot is released, so a parent
                    # replay can never announce the finished child as
                    # live after the signal went out (C3-F1).  (The
                    # fan-out subscriber registry the viewer list is
                    # read from outlives ``cleanup_task`` by design.)
                    cmd["_subagent_done"] = (last_row_id, model, parent_tab_id)
                if task_history_id is not None:
                    try:
                        self.printer.cleanup_task(task_history_id)
                    except BaseException:
                        logger.debug(
                            "cleanup_task failed",
                            exc_info=True,
                        )
                    task_history_id = None
                self.printer._thread_local.task_id = ""
                # The binding is per THREAD — that is how a model
                # stream learns about a stop — so it has to end with
                # the run, or anything this thread does next would
                # inherit it.  It ends BEFORE ``_run_task``'s deferred
                # disposal: retiring a closed tab's worktree
                # auto-commits with an LLM-generated message, and the
                # model layer turns any request failure into the stop
                # interrupt while the thread's stop signal is set.
                # That interrupt used to escape
                # ``_teardown_tab_resources`` with the disposal claim
                # (``is_merging``) still set, and every later
                # main-tree run on the repo was refused with "A
                # worktree merge is in progress".
                self.printer._thread_local.stop_event = None

    def _broadcast_early_failure(self, text: str, state: AgentState | None, tab_id: str) -> None:
        """Deliver the failure ``result`` of a run that ended before its agent loop.

        A setup failure and a run refused for want of a model both end
        before ``ChatSorcarAgent.run`` starts a recording, and a
        tabId-only result is transport-only: a viewer that attached
        during setup would receive only status booleans, and a replay
        an empty transcript (audit0903 F4).  The result is therefore
        recorded under the run's (possibly provisional) task id,
        dropped after the same linger the subscriber map gets, and
        delivered to the launcher and every viewer.

        Args:
            text: The failure text shown in the ``result``.
            state: The run's state, or ``None`` when none was resolved.
            tab_id: The launcher tab.
        """
        setup_result = {**_result_event(text, success=False), "tabId": tab_id}
        # pragma-no-branch: the false arm needs a state that is still
        # ``None`` — ``_run_task`` resolves one whenever it is missing
        # and only fails if the registry itself is broken — or an
        # ``AgentState`` with an empty ``task_id``, which the
        # constructor cannot produce through
        # ``_cmd_run``/``_resolve_run_state``.
        if state is not None and state.task_id:  # pragma: no branch
            setup_result["taskId"] = state.task_id
            self._record_early_end(state.task_id)
        # Recording the result (the launcher's copy) and choosing the
        # viewers that get live copies form one step under
        # ``delivery_lock``: a viewer's replay snapshot then either
        # holds the result and supersedes the live copy, or lacks it
        # and is followed by it — never both.
        locked_call(
            self.printer.delivery_lock,
            self._broadcast_setup_result,
            setup_result,
            state,
            tab_id,
        )

    def _record_early_end(self, task_id: str) -> None:
        """Open a recording for the ``result`` of a run that ends before its agent loop.

        Kept for the linger the task's subscriber map gets, then freed
        with the task's other printer state: a viewer whose replay
        attached to the run before it ended takes its snapshot, or its
        corrective one (``AgentServer._finalize_viewer_attach``), from
        this recording.

        Args:
            task_id: The run's key (provisional: such a run has no row
                of its own to be re-keyed to).
        """
        self.printer.ensure_recording_for_task(task_id)
        try:
            cleanup_timer = threading.Timer(300.0, self.printer.cleanup_task, args=(task_id,))
            cleanup_timer.daemon = True
            # On the run's thread: a Stop raised as the start takes the lock
            # of the thread's event would leave the timer never run.  The
            # timer outlives the run, and with it the hold of a guest's
            # store: it is started for nobody.
            tool_interrupt.call_without_injection(
                user_context.run_in, None, cleanup_timer.start,
            )
        except RuntimeError:
            # Thread exhaustion ("can't start new thread") — the same
            # regime ``_enforce_stop``'s inline fallback and ``_cmd_run``'s
            # spawn-failure handler already survive.  The timer was this
            # recording's ONLY releaser, so drop it now instead of
            # leaking it forever; the caller's ``result`` broadcast
            # happens all the same.
            logger.warning(
                "Early-end cleanup timer for task %s could not be started; "
                "dropping the recording now",
                task_id,
                exc_info=True,
            )
            self.printer.cleanup_task(task_id)

    def _broadcast_setup_result(
        self,
        setup_result: dict[str, Any],
        state: AgentState | None,
        tab_id: str,
    ) -> None:
        """Under ``delivery_lock``: broadcast the ``result`` of a run that ended before its agent
        loop to the launcher and every viewer.

        ``broadcast`` takes ``delivery_lock`` again, which is why that
        lock is re-entrant.
        """
        self.printer.broadcast(setup_result)
        if state is None or not state.task_id:
            return
        # Viewers that attached during setup are subscribed to the
        # provisional task id (the launcher is not: it is subscribed
        # only once a task id is allocated).  Give each one live copy,
        # as the normal end-of-run result fan-out does.  The copies
        # drop ``taskId`` so they stay transient: the launcher's copy
        # above already recorded the result once for replay.
        viewer_result = {k: v for k, v in setup_result.items() if k not in ("tabId", "taskId")}
        if setup_result.get("taskId") != state.task_id:
            # A ``/xxx help`` answer, filed under the row it was given:
            # the viewers' replays read the run's recording, under the
            # key they attached to (``_record_early_end``).
            self.printer._record_task_event({**viewer_result, "taskId": state.task_id})
        for viewer_tab_id in self.printer._fanout_targets(state.task_id):
            if viewer_tab_id != tab_id:
                self.printer.broadcast({**viewer_result, "tabId": viewer_tab_id})

    def _persist_subtask_row(
        self,
        state: AgentState,
        *,
        task_id: str | None,
        result_summary: str,
        model: str,
        work_dir: str,
        sub_start_ms: int,
        end_event: dict[str, Any],
        end_ms: int | None = None,
        cleanup: bool = True,
    ) -> None:
        """Persist a completed subtask's (or the final run's) history row.

        W2-F2: a multi-``<task>`` prompt runs ``tab.agent.run`` once
        per subtask and each run allocates its OWN ``task_history``
        row (with ``_skip_persistence=True`` suppressing the agent's
        internal result save).  Persists the end event, result
        summary, and the ``extra`` payload with the subtask's own
        metrics and timestamps, then broadcasts ``tasks_updated``.

        The task-level cleanup ``finally`` in :meth:`_run_task_inner`
        shares this body for the LAST subtask's row (C-R2), with
        ``end_event`` carrying the run's real lifecycle event,
        and ``cleanup=False`` (the finally releases the printer's
        persist-agent itself, after the terminal broadcast).  Failures
        are logged and swallowed: a persistence hiccup for one subtask
        must not abort the remaining subtasks, and one for the final
        row must not skip the worktree presentation.

        A run that unwound before ``ChatSorcarAgent.run`` allocated
        its row (an unknown tool profile, a stop during setup) has
        ``task_id=None`` and nothing to persist: its failure was
        already broadcast, and the persistence helpers' missing-id
        fallback would write onto the latest row of the same prompt
        or of the whole table.  Every row the runner finishes has an
        id, so the helpers are never given a prompt to resolve by.

        Args:
            state: The owning agent state.
            task_id: The just-finished subtask's ``task_history`` row
                id, or ``None`` for a run that never allocated one.
            result_summary: The subtask's result summary.
            model: Model name used for the task.
            work_dir: Working directory the task ran from.
            sub_start_ms: The subtask's start timestamp (ms epoch).
            end_event: The chat end event to append.  Its ``success`` key, when
                the agent's result carried one, is the verdict the
                row stores (``_save_task_result``), so the history
                sidebar shows a ``finish(success=False)`` run as
                failed just like the tab strip does.
            end_ms: End timestamp (ms epoch) for the ``extra``
                payload; defaults to now.
            cleanup: Release the printer's per-task resources via
                ``cleanup_task`` after persisting, also when persisting
                fails.
        """
        if task_id is None:
            return
        try:
            _append_chat_event(end_event, task_id=task_id)
            verdict = end_event.get("success")
            _save_task_result(
                result=result_summary,
                task_id=task_id,
                success=verdict if isinstance(verdict, bool) else None,
            )
            # Read and saved under TASK_USAGE_LOCK, so a sub-task's late
            # charge either lands on the ledger before this read or
            # finds the finished row and adds to it
            # (charge_side_channel_usage).
            locked_call(
                TASK_USAGE_LOCK,
                _save_subtask_extra,
                state,
                task_id,
                model,
                work_dir,
                sub_start_ms,
                end_ms if end_ms is not None else int(time.time() * 1000),
            )
            self.printer.broadcast({"type": "tasks_updated"})
            logger.info(
                "Task result persisted: task_id=%s result=%r",
                task_id,
                user_context.log_text(result_summary),
            )
        except Exception:
            logger.warning(
                "Failed to persist subtask row: task_id=%s",
                task_id,
                exc_info=True,
            )
        finally:
            # Even when persisting failed: the run moves on to its next
            # subtask, and the end-of-run cleanup frees only the last
            # subtask's id, so this one's retired recording would leak.
            if cleanup:
                self.printer.cleanup_task(task_id)

    def _finish_sea_help_task(
        self,
        state: AgentState,
        *,
        prompt: str,
        text: str,
        success: bool,
        tab_id: str,
        model: str,
        work_dir: str,
        start_ms: int,
        sent_files: list[dict[str, Any]] | None = None,
        continued_task_id: str = "",
    ) -> None:
        """Record and answer a ``/xxx help`` prompt without running an agent.

        The exchange gets a real ``task_history`` row in the tab's chat
        (prompt, ``result`` and ``task_done`` chat events, before them an
        ``attachments`` event for a prompt sent with files, plus the usual
        ``extra`` payload with zero usage) so it survives a reload and
        shows up in the history sidebar like any other task, and the
        launcher tab receives the terminal ``result`` event addressed
        by task id — the printer records and persists it under that
        row (see :meth:`JsonPrinter._keep_tab_stamped_task_event`).
        A viewer that opened the chat while ``description()`` ran is
        subscribed to the run's provisional id, not to this row: it
        gets a transient copy, as after a setup failure
        (:meth:`_broadcast_setup_result`), and its replay, when that
        takes its snapshot only now, finds the answer in the run's
        recording (:meth:`_record_early_end`) instead of sending an
        empty transcript over it.

        Args:
            state: The launching tab's agent state; its ``chat_id`` is
                continued (or created) by the new row.
            prompt: The raw ``/xxx help`` prompt.
            text: The SEA's ``description()`` text, or the diagnostic.
            success: ``False`` when *text* is a ``SeaError`` message.
            tab_id: The launcher tab id.
            model: The model the run would have used (for the row's extra).
            work_dir: The run's working directory (for the row's extra).
            start_ms: The run's start timestamp (ms since epoch).
            sent_files: The wire entries of the files the prompt was
                sent with (:func:`wire_entries`), if any.
            continued_task_id: The task the user loaded before the
                prompt (:meth:`_take_continued_task`), which the row
                continues in the chat's tree; ``""`` continues the
                chat's last task.
        """
        from kiss.core._version import __version__

        end_ms = int(time.time() * 1000)
        extra = build_task_extra_payload(
            model=model,
            work_dir=work_dir,
            version=__version__,
            tokens=0,
            cost=0.0,
            steps=0,
            is_parallel=state.use_parallel,
            start_ms=start_ms,
            end_ms=end_ms,
        )
        agent = state.agent
        # A dispatched child's parentage, persisted the way
        # ``ChatSorcarAgent._build_extra_payload`` persists it: without
        # it the row passes the chat readers' root filter and replays
        # as a turn of the parent's chat.
        sub_info = getattr(agent, "_subagent_info", None)
        if sub_info:
            extra["subagent"] = sub_info
        if agent is not None and agent.is_cron_row:
            extra["is_cron"] = True
        # The loaded task, else the chat's last, of those the row's
        # sender may read.
        extra["chat_parent_id"] = _next_task_parent_among(
            state.chat_id, continued_task_id, getattr(agent, "readable_tasks", ("", ())),
        )
        # Whose command this is; the row of a sub-agent takes its
        # parent's user instead (``_add_task``).
        extra["user"] = getattr(agent, "user", "")
        task_id, state.chat_id = _add_task(
            prompt, chat_id=state.chat_id, extra=extra,
            # The run's only row, found as an agent's are by a client
            # that was away when the answer came.
            task_id=_run_row_id(state.client_run_token, 0),
            follows=getattr(agent, "follows", None),
        )
        if agent is not None:
            agent._chat_id = state.chat_id
        # What the prompt was sent with, which the launching tab was
        # shown as the run was announced: a reload shows it too.
        previews = self.printer.sent_file_previews(sent_files or [], "")
        if previews:
            _append_chat_event({"type": "attachments", **previews}, task_id=task_id)
        _append_chat_event(
            name_prompts(
                {"type": "prompt", "text": prompt}, sent_by(str(prompt), _task_user(task_id)),
            ),
            task_id=task_id,
        )
        result = {
            **_result_event(text, success=success),
            "taskId": str(task_id),
            "tabId": tab_id,
        }
        self._record_early_end(state.task_id)
        locked_call(
            self.printer.delivery_lock,
            self._broadcast_setup_result,
            result,
            state,
            tab_id,
        )
        _append_chat_event(
            {"type": "task_done"} if success else {"type": "task_error"},
            task_id=task_id,
        )
        _save_task_result(result=text, task_id=task_id, success=success)
        # The row is finished: its tags and its chat's summary are
        # derived from the saved result, as for a task an agent ran.
        _save_task_extra(extra, task_id)
        self.printer.cleanup_task(str(task_id))

    def _task_printed_a_result(self, agent: object) -> bool:
        """Return whether the run of *agent* that just returned printed a ``result`` event.

        Looked up in the task's own recording, by its id: the run
        retired the recording (``stop_recording``) and restored the
        worker thread's previous task binding before returning, so a
        thread-keyed lookup would read another task's recording, or
        none.  The recording of a retired task is kept until
        ``cleanup_task`` (the end of :meth:`_run_task_inner`).
        ``True`` when the agent allocated no task id: nothing to
        broadcast to then.

        Args:
            agent: The agent whose ``run`` returned.
        """
        task_id = getattr(agent, "last_task_id", "") or ""
        if not task_id:
            return True
        events = self.printer.peek_recording_for_task(str(task_id))
        return any(event.get("type") == "result" for event in events)

    def _broadcast_failure_result(
        self,
        *,
        agent: object,
        result_summary: str,
        task_history_id: str | None,
        tab_id: str,
        summary_is_html: bool = False,
    ) -> None:
        """Broadcast a failed run's terminal ``result`` event.

        Single shared body (C-R3) of the per-subtask failure path and
        the outer catch-all in :meth:`_run_task_inner`.  Metrics are
        the failed subtask's own usage.  The event is
        addressed by task id when one was allocated — so it reaches
        every viewer tab subscribed to the task — and falls back to
        the launcher tab id otherwise.  As ``print(type="result")``
        does for the agent's own result, the task's buffered bash
        output is flushed first, so a stopped command's trailing
        ``system_output`` never lands after the ``result``; keyed by
        the task id because the worker thread's task binding is
        already restored by now.

        Args:
            agent: The (possibly ``None``) agent to read counters from.
            result_summary: The failure text shown to the user.
            task_history_id: The failed run's ``task_history`` row id,
                or ``None``/empty when none was allocated.
            tab_id: The launcher tab, used when no task id exists.
            summary_is_html: True for an agent's own result summary:
                the event carries it as ``summary``, which a client
                renders as HTML.  A runner's label is plain text and
                goes out as ``text`` alone, which a client escapes.
        """
        failure_result = _result_event(result_summary, success=False, agent=agent)
        if summary_is_html:
            failure_result["summary"] = result_summary
        if task_history_id:
            failure_result["taskId"] = str(task_history_id)
            self.printer.flush_bash_output(task_history_id)
        else:
            failure_result["tabId"] = tab_id
        self.printer.broadcast(failure_result)

    @staticmethod
    def _cancel_outcome(
        state: AgentState,
    ) -> tuple[str, dict[str, Any]]:
        """Resolve the result label + end event for a cancelled task.

        A task is cancelled by injecting a ``KeyboardInterrupt`` into
        the worker thread.  Two unrelated paths do this and are
        otherwise indistinguishable at the ``except KeyboardInterrupt``
        site:

        * the user clicking "Stop" (:meth:`_signal_stop`), and
        * a graceful server shutdown on ``SIGTERM`` — e.g. a daemon /
          LaunchAgent restart triggered by a KISS Sorcar extension
          update — which routes through
          :meth:`RemoteAccessServer._stop_active_agent_tasks`.

        The shutdown path sets :attr:`AgentState.interrupted_by_shutdown`
        on the state *before* injecting the interrupt, so this flag is
        the single source of truth.  Returning the shutdown-specific label
        and ``task_interrupted`` event prevents the long-standing
        mislabelling where a server restart was reported to the user as
        "Task stopped by user".

        Calling this IS the acknowledgement of the cancellation: it
        raises :attr:`AgentState.stop_acknowledged` so the Stop
        watchdog (:meth:`_force_stop_thread`, via
        :func:`_state_owns_thread`) stops re-injecting into a thread
        that is now performing the run's legitimate cleanup.

        Args:
            state: The running agent state whose task was cancelled.

        Returns:
            ``(result_summary, task_end_event)`` — the persisted result
            string and the lifecycle end-event dict.
        """
        locked_call(agent_state.STATE_LOCK, setattr, state, "stop_acknowledged", True)
        if state.interrupted_by_shutdown:
            return (
                "Task interrupted by server restart/shutdown",
                {"type": "task_interrupted"},
            )
        return ("Task stopped by user", {"type": "task_stopped"})

    def _subscribe_chat_viewers(
        self,
        task_id: str,
        chat_id: str,
        *,
        source_tab_id: str,
        start_ms: int,
        client_task_id: str = "",
        previous_task_id: str | None = None,
        work_dir: str = "",
        task_text: str = "",
    ) -> None:
        """Subscribe every tab that has *chat_id* open to a new task's stream.

        Invariant: when a task is running on a chat, every tab — in
        any browser window — that has that
        chat open must see the task's events streaming live.  Tabs
        that open the chat WHILE the task is already running are
        handled by ``_replay_session`` → ``_attach_viewer_to_running_chat``;
        this hook covers the tabs that opened the chat BEFORE the
        task started (e.g. the tab that ran the previous task of the
        chat, or a history viewer in a sibling window).

        Called via ``_on_task_id_allocated`` from
        :meth:`ChatSorcarAgent.run` as soon as the run's
        ``task_history`` row id exists, before any agent event is
        broadcast.  For each viewer tab (excluding the launcher,
        which :meth:`_on_run_task_id_allocated` subscribed just
        before) it mirrors the launcher's start
        sequence: ``setTaskText`` (the text that heads the new
        transcript: without it the viewer would show the new task's
        events under the text of the task it showed before, which is
        what a second user's tab on the chat is), ``clear`` (resets the
        viewer's replayed content and
        per-tab stream state) followed by ``status running=True``
        (flips the viewer's spinner / stop button), after which the
        printer's per-subscriber fan-out delivers every live event.

        Args:
            task_id: The freshly allocated ``task_history`` row id.
            chat_id: The chat id the task runs on.
            source_tab_id: The tab that launched the task (skipped).
            start_ms: The agent's start timestamp (ms since epoch),
                echoed on the ``status`` broadcast so viewer tabs
                anchor their "Running …" timer correctly.
            client_task_id: The client-stamped ``taskId`` of the run
                command (echoed on viewer ``status`` events).
            previous_task_id: For a later subtask of a
                multi-``<task>`` run, the key the run's viewers are
                subscribed under so far; ``None`` for a run's first
                row.
            work_dir: The folder the run started in, named in each
                viewer's ``clear`` as in the launcher's (see
                ``commands._announce_run_locked``); ``""`` leaves the
                field out.
            task_text: The text of the task, as its history row has
                it; ``""`` sends no ``setTaskText``.
        """
        if not chat_id:
            return
        # On the task thread at startup: every ``_state_lock`` hold
        # goes through ``locked_call`` (see ``kiss.core.locked``).
        viewers = locked_call(
            self._state_lock,
            self._chat_viewer_tabs_locked,
            chat_id,
            source_tab_id,
        )
        _race_delay()  # test hook: widens the scan-to-subscribe window
        viewer_status: dict[str, Any] = {
            "type": "status",
            "running": True,
            "startTs": start_ms,
        }
        if client_task_id:
            viewer_status["taskId"] = client_task_id
        for viewer_tab_id in viewers:
            # Guard, subscribe AND broadcast under one ``_state_lock``
            # hold, as ``_broadcast_status_end_to_viewers`` does: with
            # the lock released in between, ``_cmd_run`` could install
            # the viewer's OWN run after the check passed, and this
            # ``clear`` would wipe that run's fresh transcript while
            # every later event of THIS task fanned out into it.
            locked_call(
                self._state_lock,
                self._subscribe_idle_viewer_locked,
                task_id,
                chat_id,
                viewer_tab_id,
                viewer_status,
                previous_task_id,
                work_dir,
                task_text,
            )

    def _chat_viewer_tabs_locked(self, chat_id: str, source_tab_id: str) -> list[str]:
        """Under ``_state_lock``: the tabs viewing *chat_id* other than *source_tab_id*."""
        return [
            viewer_tab_id
            for viewer_tab_id, viewed_chat_id in self._tab_chat_views.items()
            if viewed_chat_id == chat_id and viewer_tab_id != source_tab_id
        ]

    def _subscribe_idle_viewer_locked(
        self,
        task_id: str,
        chat_id: str,
        viewer_tab_id: str,
        viewer_status: dict[str, Any],
        previous_task_id: str | None,
        work_dir: str,
        task_text: str,
    ) -> None:
        """Under ``_state_lock``: subscribe *viewer_tab_id*, which shows the chat, to *task_id*.

        The viewer the scan found is re-validated in this hold, since
        the lock was released in between: a tab closed or moved to
        another chat meanwhile is skipped (its teardown already
        dropped its subscriptions and nothing would drop this one;
        one closed at work keeps its view until its run ends, and is
        told by ``frontend_closed``), as is a tab that shows a run of
        its own.  A viewer subscribed to *previous_task_id* is
        already watching this run and only gains the new row: like
        the launcher's, its transcript runs on across the subtasks.

        A tab follows the run it shows.  One whose own run goes on
        unseen, because a replay bound the tab to this chat
        (``_shown_own_state_locked``), is a viewer like an idle tab:
        skipped for being at work, it was shown the task the run was
        on at that replay and nothing after it, and nothing at all of
        a run started in the chat since.  Its ``status`` stays its own
        run's (``_viewer_owns_other_busy_run``).
        """
        if self._tab_chat_views.get(viewer_tab_id) != chat_id:
            return
        owner = agent_state.find_by_tab(viewer_tab_id)
        if owner is not None and owner.frontend_closed:
            return
        watching_run = previous_task_id in self.printer.tasks_for_tab(viewer_tab_id)
        shown_own = self._shown_own_state_locked(viewer_tab_id)
        # ``busy()``, not ``is_task_active`` (C-RC1): the
        # worker raises the flag only after its thread starts
        # (S3-05), so a tab whose OWN task is in that startup
        # window would otherwise be subscribed to this OTHER
        # task's stream — its replayed content cleared and its
        # status hijacked by a task it never launched.
        if not watching_run and shown_own is not None and shown_own.busy():
            return
        # A tab follows the task only when its user may read it: a chat
        # is shown task by task, and somebody who holds a share of one
        # task of it is not shown the next.  The task has its row.
        if not access.may_follow(self._tab_viewer(viewer_tab_id), task_id, ""):
            return
        self.printer.subscribe_tab(task_id, viewer_tab_id)
        if watching_run:
            return
        if task_text:
            self.printer.broadcast(
                {"type": "setTaskText", "text": task_text, "tabId": viewer_tab_id},
            )
        start: dict[str, Any] = {"type": "clear", "chat_id": chat_id, "tabId": viewer_tab_id}
        if work_dir:
            start["workDir"] = work_dir
        self.printer.broadcast(start)
        if owner is None or not owner.busy():
            self.printer.broadcast({**viewer_status, "tabId": viewer_tab_id})

    def _resolve_running_state(
        self,
        tab_id: str,
        run_token: str = "",
    ) -> AgentState | None:
        """Resolve *tab_id* to the running task state a stop-like command targets.

        Shared by :meth:`_signal_stop` (whole-task Stop) and
        ``_cmd_interrupt_tool`` (per-panel Stop).  Callers hold
        ``self._state_lock``.

        The tab's own state is used when it owns a stoppable run; a
        viewer tab that merely subscribes to a task (a second browser
        window, a history click on a running chat) is resolved through
        the printer's per-task subscriber map instead.

        So is a tab that a replay bound to another chat than its own
        run's (``_shown_own_state_locked``, the rule its answers and
        typed lines follow): the Stop is for the task the tab shows,
        and when that chat runs nothing it finds no task, never the
        run its user cannot see.  A command naming a run by its token
        is for that run whatever the tab shows.

        Args:
            tab_id: The tab the command names.
            run_token: When non-empty, only a state created by the
                ``run`` carrying this client-minted ``taskId``
                qualifies (see :meth:`_signal_stop`).

        Returns:
            The owning state, or ``None`` when no running task is
            reachable from *tab_id*.
        """
        owner_state = (
            agent_state.find_by_tab(tab_id) if run_token else self._shown_own_state_locked(tab_id)
        )
        if owner_state is not None and owner_state.stop_event is None:
            owner_state = None
        if owner_state is not None and run_token and (owner_state.client_run_token != run_token):
            # The tab's current run is not the one this command was
            # minted for: the original run already finished and the
            # tab was reused.  Nothing to act on.
            owner_state = None
        if owner_state is None:
            # The tab does not own a running task itself; it may be a
            # viewer subscribed to one.  Resolve through the printer's
            # per-task subscriber map.
            for candidate in self._find_viewer_task_states(tab_id):
                if run_token and candidate.client_run_token != run_token:
                    # Token-qualified commands must never leak onto a
                    # different run through the subscriber map.
                    continue
                if candidate.stop_event is not None or candidate.thread_alive():
                    owner_state = candidate
                    break
        return owner_state

    def _interrupt_tool_of_locked(
        self,
        owner_state: AgentState,
        tab_id: str,
        tool_name: str = "",
        call_id: int | None = None,
    ) -> bool:
        """Interrupt the tool call the thread of *owner_state*'s task runs.

        The step both the per-panel Stop (``_cmd_interrupt_tool``)
        and a forced message (``_cmd_force_steer_message``) take.  A
        pending ``ask_user_question`` that the interrupt ends is closed
        on every tab showing it.

        The interrupt is issued under ``_state_lock``, the lock the
        printer bridge clears ``task_thread`` under when a run ends, so
        a thread whose run has already finished (and whose ident the
        OS may have reused for an unrelated thread) is never hit.

        MUST be called while holding ``self._state_lock``.

        Args:
            owner_state: The running task's state.
            tab_id: The tab the command names.
            tool_name: When non-empty, the only tool to interrupt.
            call_id: When given, the only call to interrupt.

        Returns:
            Whether a matching tool call was (or already is) interrupted.
        """
        task_thread = owner_state.task_thread
        pending_ask = owner_state.ask_pending()
        # A finished thread's ident may already name another
        # thread running another task's tool: only a live thread
        # is a target.
        tid = task_thread.ident if task_thread is not None and task_thread.is_alive() else None
        accepted = tid is not None and tool_interrupt.interrupt_tool_call(
            tid,
            tool_name,
            call_id,
        )
        if accepted and pending_ask:
            # The interrupted tool is a pending ask_user_question:
            # its answer wait is aborted, so the question closes on
            # every tab showing it, as an answer closes it
            # (``_deliver_user_answer``).  Cleared and closed in
            # this hold, the one the task thread publishes its next
            # question under: a close names no question, and one
            # sent after the release could follow that question to
            # the clients and dismiss it, leaving the task waiting
            # on a prompt no surface shows.  A session replay cannot
            # re-emit the question after its close either.
            owner_state.clear_pending_ask()
            self.printer.broadcast_transient(
                {"type": "askUserDone"},
                owner_state.task_id,
                tab_id,
            )
        return accepted

    def _signal_stop(
        self, tab_id: str, run_token: str, state: AgentState | None = None,
    ) -> Callable[[], None] | None:
        """Acknowledge a Stop and signal the task it is for; return its watchdog.

        The task's cooperative stop event is set.  A task thread that
        does not honour it (blocked in a model request or other I/O,
        it reaches no ``_check_stop()``) is interrupted by the returned
        watchdog, which the caller starts with :meth:`_enforce_stop`
        once it holds ``_state_lock`` no longer: ``_cmd_stop`` checks
        the task and calls this in one hold of that lock.

        A *tab_id* that only views a running task (a second browser
        window, a history click) is resolved to the task it shows
        (:meth:`_resolve_running_state`).

        Args:
            tab_id: The tab to stop.  Empty stops nothing: a missing
                ``tabId`` is a frontend bug that must not stop every
                tab's task.
            run_token: When non-empty, only the run whose ``run``
                command carried this client-minted ``taskId``
                (``AgentState.client_run_token``) is stopped.  The
                abort cascade of ``daemon_client.run`` sends it, so
                that a stop arriving after its own run finished and a
                NEWER run reused the same synthetic ``api-…`` tab
                stops nothing.  Empty for a UI stop.
            state: When given, the running task to stop, whatever
                *tab_id* shows: the caller found it by something else
                than its tab (whose task it is) and holds
                ``_state_lock`` from there to here.

        Returns:
            :meth:`_force_stop_thread` bound to the task thread to
            stop, for :meth:`_enforce_stop`; ``None`` when the Stop was
            not accepted or there is no thread to enforce it on.
        """
        if not tab_id:
            logger.warning("Stop requested without a tabId; ignoring")
            return None
        with self._state_lock:
            owner_state = state or self._resolve_running_state(tab_id, run_token)
            stop_event = owner_state.stop_event if owner_state is not None else None
            task_thread = owner_state.task_thread if owner_state is not None else None
            owner_task_id = owner_state.task_id if owner_state is not None else ""
            # Ident-aware liveness (S3-05 / C-R4): ``_cmd_run``
            # installs and registers the worker thread, then writes
            # the tab registry and broadcasts ``clear`` BEFORE
            # ``thread.start()``.  A stop processed in that window
            # (daemon_client's stop-on-timeout / abort-cascade frames)
            # used to see ``is_alive() == False`` and arm no watchdog —
            # leaving nothing to enforce the stop against the run's
            # untrusted setup code (SEA getters, tools files), which
            # never checks the cooperative event.  Read under the lock
            # ``_cmd_run`` starts the thread under: a thread inside
            # ``start()`` has an ident and is not alive yet.
            thread_alive = agent_state.thread_alive(task_thread)

        if stop_event is None and not thread_alive:
            # A stop the server cannot route used to vanish behind a
            # disabled logger.debug, so a mis-targeted click looked
            # exactly like a click on a wedged task.  Say so, in the log
            # and in the UI, instead of dropping it.
            logger.info(
                "Stop requested for tab %s but no running task owns it",
                tab_id,
            )
            self._broadcast_stop_ack(tab_id, accepted=False)
            return None

        logger.info(
            "Stop requested for tab %s (task %s)",
            tab_id,
            owner_task_id,
        )
        # Acknowledged BEFORE the event is set: the task can die on the
        # very next bytecode, and the user needs to see that the click
        # landed even when it does.
        self._broadcast_stop_ack(tab_id, accepted=True)
        if stop_event is not None:
            stop_event.set()
        if thread_alive and task_thread is not None and owner_state is not None:
            still_owns = partial(
                _state_owns_thread,
                owner_state,
                task_thread,
            )
            return partial(self._force_stop_thread, task_thread, still_owns)
        return None

    @staticmethod
    def _enforce_stop(tab_id: str, watchdog: Callable[[], None] | None) -> None:
        """Run the *watchdog* of :meth:`_signal_stop` on a thread of its own.

        Never called under ``_state_lock``: the watchdog waits for the
        task thread, which takes that lock to acknowledge the Stop and
        to end its run, and so does the pre-start handshake of
        ``_cmd_run`` for a run that has not started yet.

        Args:
            tab_id: The tab whose Stop was accepted.
            watchdog: What :meth:`_signal_stop` returned.
        """
        if watchdog is None:
            return
        try:
            threading.Thread(target=watchdog, daemon=True).start()
        except RuntimeError:
            # Thread exhaustion ("can't start new thread"): the stop
            # is already acknowledged and the event set, so a task
            # blocked in a non-cooperative call would otherwise
            # never be interrupted.  Enforce inline instead; the
            # watchdog's waits are bounded, and this handler runs on
            # an executor thread, not the event loop.
            logger.warning(
                "Stop watchdog thread for tab %s could not be started; "
                "enforcing the stop inline",
                tab_id,
                exc_info=True,
            )
            watchdog()

    def _broadcast_stop_ack(self, tab_id: str, accepted: bool) -> None:
        """Tell *tab_id* that its Stop click was received.

        The button used to give no feedback at all, so a stop that was
        merely *pending* — the agent was inside a quiet model request —
        looked identical to a stop that never arrived, and the only
        sensible reaction was to click again
        (``reports/stop_button_delay_2026-08-05.html``).

        Args:
            tab_id: The tab whose Stop button was pressed.
            accepted: ``True`` when a running task was found and
                signalled, ``False`` when nothing owned the tab.
        """
        self.printer.broadcast(
            {"type": "stop_ack", "accepted": accepted, "tabId": tab_id},
        )

    def _find_viewer_task_states(
        self,
        viewer_tab_id: str,
    ) -> list[AgentState]:
        """Return the agent states of the tasks *viewer_tab_id* views.

        Scans the printer's ``_subscribers`` mapping
        (``task_id -> {tab_ids}``) for the tasks *viewer_tab_id* is
        subscribed to and resolves each directly in the agent-state
        registry.  Because a state is found via its own task id, a
        viewer can never be routed to an unrelated task (the classic
        cross-task stop / answer hijack is structurally impossible).

        Args:
            viewer_tab_id: The subscriber/viewer tab id to look up.

        Returns:
            The registered states of the viewed tasks (stale
            subscriptions to finished tasks resolve to ``None`` and
            are dropped).
        """
        if not viewer_tab_id:
            return []
        task_keys = self.printer.tasks_for_tab(viewer_tab_id)
        # ``locked_call``, not ``with``: this runs on the task thread at
        # the end of a run (``_end_viewer_status``), where a Stop's
        # injected ``KeyboardInterrupt`` landing right after a plain
        # ``with``'s ``__enter__`` left ``STATE_LOCK`` held for good
        # (CPython gh-74174; seen under injection on Windows).
        return locked_call(self._state_lock, self._viewer_task_states_locked, task_keys)

    @staticmethod
    def _viewer_task_states_locked(task_keys: list[str]) -> list[AgentState]:
        """Under ``_state_lock``: the registered states among *task_keys*, in order."""
        states: list[AgentState] = []
        for task_key in task_keys:
            state = agent_state.get(task_key)
            if state is not None:
                states.append(state)
        return states

    @staticmethod
    def _force_stop_thread(
        task_thread: threading.Thread,
        still_owns: Callable[[], bool],
    ) -> None:
        """Watchdog that forces ``KeyboardInterrupt`` in *task_thread*.

        Waits 1 second for the cooperative stop-event mechanism to work.
        If the thread is still alive, raises ``KeyboardInterrupt``
        asynchronously in it.  Retries once after 5 seconds in case the
        first exception was swallowed or the thread was in C code — but
        only while *still_owns* still holds, which it no longer does
        once the runner has acknowledged the stop and is cleaning up.

        Args:
            task_thread: The thread running the task being stopped.
            still_owns: Ownership guard evaluated — under
                :data:`agent_state.STATE_LOCK` — immediately
                before every injection.  When it returns ``False`` the
                watchdog exits without injecting: the task being
                stopped has already finished, acknowledged the stop
                and is inside its cleanup (:func:`_state_owns_thread`),
                or is awaiting a merge — an interrupt there would abort
                row persistence or a ``git merge``.  A UI task has its
                own ``threading.Thread``, dead once the run is over; a
                run the printer bridge registered may be on a pooled
                one (the merge-conflict resolver of an interactive
                worktree action), which goes on to other work that
                only this guard keeps the injection out of.  The
                bridge drops such a state under the same lock when the
                run finishes, whatever Stop lands in its wait for it
                (``JsonPrinter.agent_task_finished``), making the
                check+inject pair race-free.
        """
        # A stop can land between ``_cmd_run`` registering the worker
        # thread and ``thread.start()`` (the registry disk write and
        # the ``clear`` broadcast run in between).  ``Thread.join``
        # raises on a thread that has not started, so the watchdog
        # WAITS for the start instead of crashing (or, before the
        # ident-aware ``_signal_stop`` check, never being armed at all).
        # Ownership is re-checked while waiting: ``_cmd_run``'s
        # pre-start handshake routes a stopped run through terminal
        # cancellation without starting it (clearing
        # ``state.task_thread``), and a ``thread.start()`` that raised
        # clears it too (``_cmd_run``'s except) — both drop ownership
        # and end the wait.  The 30 s give-up is a backstop only: the
        # handshake honors the accepted stop even when it fires.
        if not wait_for_thread_start(
            task_thread,
            still_owns,
            deadline=time.monotonic() + 30.0,
        ):
            return
        task_thread.join(timeout=1)
        for _ in range(2):  # pragma: no branch — thread always dies within 2 attempts
            if not task_thread.is_alive():
                return
            if inject_if_owned(task_thread, still_owns) in (None, 0):
                return
            task_thread.join(timeout=5)

    def _publish_ask(
        self,
        q: queue.Queue[str] | None,
        state: AgentState | None,
        question: str,
    ) -> None:
        """Under ``_state_lock``: drop stale answers, record *question* as pending, broadcast it.

        The broadcast names this ask with a fresh ``questionId`` (kept
        as ``pending_ask_id``), which an answer echoes so that it
        reaches only this ask (see ``_cmd_user_answer``).

        Nothing is published for a tool call whose Stop was already
        accepted (``_interrupt_tool_of_locked``, under this lock): that Stop
        found no question to close and the wait aborts at once, so the
        question would stay open on every surface with nobody waiting
        for its answer.
        """
        if q is not None:
            # The queue's lock, like the one a slice of the wait takes
            # (:meth:`_await_user_response`), is not left to an injected Stop.
            tool_interrupt.call_without_injection(agent_state.drain_queue, q)
        call = tool_interrupt.current_tool_call()
        if call is not None and call.interrupted:
            return
        question_id = uuid.uuid4().hex
        if state is not None:
            state.pending_ask_question = question
            state.pending_ask_id = question_id
        self.printer.broadcast({"type": "askUser", "question": question, "questionId": question_id})

    def _await_user_response(self, q: queue.Queue[str] | None) -> str:
        """Block until the user sends a response, checking stop_event periodically.

        Args:
            q: The answer queue to wait on: the one
                :meth:`_ask_user_question` already resolved (and drained
                / registered in the pending-answer registry), so both
                steps operate on the SAME queue object.  Re-resolving it
                here opened a TOCTOU window in which the owner tab could
                be disposed and re-created (closeTab + reopen), making
                the agent drain and register queue #1 but block on a
                DIFFERENT queue #2 that no ``userAnswer`` routed to the
                registry entry would ever fill.  ``None`` (the task is
                not registered, or its tab is gone) aborts the wait.

        Returns:
            The user's answer string.

        Raises:
            KeyboardInterrupt: If the stop event is set before an answer arrives.
            ToolCallInterrupted: If the user pressed the tool call's own
                Stop button (``interruptTool``) before answering: the
                timed ``queue.get`` below observes the tool call's
                interrupt event between waits, and the interrupt is
                raised here cooperatively.
        """
        stop = getattr(self.printer._thread_local, "stop_event", None)
        if stop is None:
            raise KeyboardInterrupt("No stop event set")
        if q is None:
            raise KeyboardInterrupt(
                "User answer queue is missing (tab closed?); aborting wait",
            )
        interrupt = tool_interrupt.current_tool_interrupt_event()
        while True:
            with suppress(queue.Empty):
                # A Stop is injected into this thread: raised as a slice takes
                # the queue's lock, it would leave that lock held.
                return tool_interrupt.call_without_injection(q.get, timeout=0.1)
            if stop.is_set():
                raise KeyboardInterrupt("Stopped while waiting for user")
            if interrupt is not None and interrupt.is_set():
                # Woken by the tool call's own Stop: raise its
                # ToolCallInterrupted cooperatively (draining an injected
                # one first if the grace period had already passed).
                tool_interrupt.raise_if_interrupted()
                raise KeyboardInterrupt("Stopped while waiting for user")

    def _resolve_task_state(self) -> AgentState | None:
        """Resolve the calling thread's task to its registered agent state.

        The state lives in the registry keyed by the task's own id, so
        the calling thread's task id resolves it directly — no viewer
        tab can ever be routed to another task's state.

        Returns:
            The task's agent state, or ``None`` when the thread-local
            ``task_id`` is unset or the task is not registered (e.g.
            it was not launched from a UI tab, or its run ended).
        """
        return agent_state.get(
            JsonPrinter._coerce_task_id(
                getattr(self.printer._thread_local, "task_id", None),
            ),
        )

    def _ask_user_question(self, question: str) -> str:
        """Callback for agent questions.

        The question is remembered on the task's agent state as
        ``pending_ask_question`` for as long as the agent thread is
        blocked on it, so session replays (``resumeSession``) can
        re-broadcast the question to clients that connect or reload while
        the question is pending.  ``_cmd_user_answer`` clears the field
        the moment an answer is consumed (under ``_state_lock``, so a
        concurrent replay can never re-show an answered question); the
        ``finally`` below also clears it when the wait aborts (task
        stopped) without an answer.

        The History panel marks a task waiting on a question with a
        ``?`` in place of its spinner (``awaiting_answer`` in
        ``_get_history``), so a ``tasks_updated`` is broadcast when the
        question opens and again when the wait ends, for every surface
        to repaint its rows.  The explicit empty ``tabId`` keeps it on
        the printer's verbatim all-clients path: this runs on the agent
        thread, where an unstamped event is routed to the task's tab
        subscribers only (none, once the user closed the task's tabs)
        and a History panel with no tab on the task would miss it.

        The answer is a user message, which remembers its sender
        (``_deliver_user_answer``), and the agent is given it on the
        terms of any message (:func:`~kiss.server.json_printer.reaches_agent`):
        it is the result of a tool call, which the agent acts on with
        the keys of the user the task runs for.  So the answer of
        anybody else, whom the task is shared with in full, is no
        answer: it is queued as a message of theirs, which runs once
        this task ended, and the question is asked again.  The printer
        is told who answered, so that the ``tool_result`` event of this
        call names that user, in the live broadcast and in the stored
        event.
        """
        state = self._resolve_task_state()
        q = state.user_answer_queue if state is not None else None
        runs_for, owner = run_user(), access.viewer_of({})
        try:
            while True:
                # The pending-state assignment and the initial ``askUser``
                # broadcast form ONE critical section: publishing the
                # pending question and then broadcasting outside the lock
                # would let a session replay re-emit the question AND a
                # client answer it (``askUserDone``) before the initial
                # broadcast hits the wire — reopening the question on every
                # client after its answer already closed it.
                locked_call(self._state_lock, self._publish_ask, q, state, question)
                self.printer.broadcast({"type": "tasks_updated", "tabId": ""})
                answer = self._await_user_response(q)
                if reaches_agent(answer, runs_for, owner):
                    self.printer.answer_given_by(user_of(answer))
                    return answer
                locked_call(self._state_lock, _queue_message, state, answer)
        finally:
            if state is not None:
                locked_call(self._state_lock, state.clear_pending_ask)
            self.printer.broadcast({"type": "tasks_updated", "tabId": ""})
