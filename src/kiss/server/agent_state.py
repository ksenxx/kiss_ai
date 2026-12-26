# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Task-keyed registry of running agent and sub-agent states.

This module is the single place where the Sorcar server keeps the
state of live agent runs.  The registry maps a **task id** — the
``task_history`` row id once the run has allocated it, or the
client-minted run id before that — to one :class:`AgentState`.

Agents themselves (``kiss.agents.sorcar``) never import this module:
the layering invariant only lets them depend on ``kiss.core``.  They
reach the registry exclusively through the duck-typed bridge methods
on :class:`kiss.server.json_printer.JsonPrinter`
(``agent_task_allocated`` / ``agent_task_finished`` /
``drain_pending_user_messages`` / ``live_worktree_branches``).
"""

from __future__ import annotations

import logging
import queue
import threading
from typing import TYPE_CHECKING, Any

from kiss.core.locked import locked_call

if TYPE_CHECKING:
    from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
    from kiss.core.models.model import Attachment

logger = logging.getLogger(__name__)

STATE_LOCK = threading.RLock()
"""Guards :data:`agent_states` and every :class:`AgentState` field.

Every function here takes it through :func:`locked_call`: they run on
task threads (each display event a task broadcasts files itself for
persistence through :func:`get`), where the runner's Stop injects
``KeyboardInterrupt`` at any check point, including the one right
after a plain ``with``'s ``__enter__`` returned, which leaks the lock
for the daemon's life (CPython gh-74174).
"""

agent_states: dict[str, AgentState] = {}
"""The registry: task id → live agent state."""

chat_admissions: dict[str, int] = {}
"""Chat id → how many runs were registered on it, or moved onto it, so far (sub-agents not counted).

A replay reads it when it attaches its tab and tells by it a run of
the chat admitted since, also once that run is over and unregistered
(``AgentServer._admitted_since_locked``).
"""


def drain_queue(q: queue.Queue[str]) -> None:
    """Discard every item queued in *q* without blocking.

    Used on the ``maxsize=1`` ask-answer queues before a new question
    is published or a new answer is put, so a stale answer never
    satisfies a later question.

    Args:
        q: The queue to empty.
    """
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            return


def thread_alive(thread: threading.Thread | None) -> bool:
    """True while *thread* is installed and not dead.

    A thread that has been created but not yet started (``ident is
    None``) counts as alive: between submitting a run and the worker
    raising ``is_task_active`` the task is real and must not be
    treated as finished.  Shared by :meth:`AgentState.thread_alive`
    and the stop path, which evaluates the thread it captured under
    :data:`STATE_LOCK` rather than the state's current one.

    Args:
        thread: The worker thread, or ``None`` when none is installed.
    """
    return thread is not None and (thread.ident is None or thread.is_alive())


class AgentState:
    """State of one agent (or sub-agent) task run.

    Created by the server when a ``run`` command arrives (keyed by the
    client-minted task id) or by the printer bridge when an agent
    allocates its ``task_history`` row (sub-agents, standalone runs).
    Re-keyed to the persisted task id via :func:`rekey` as soon as the
    row exists.

    A tab's state lives until its tab is explicitly closed (tabs are
    global state shared by every client, so a mere disconnect never
    disposes one) — in particular a server-owned worktree run whose
    pending worktree (or an in-flight merge/discard) outlives the task
    stays registered until the user merges or discards, because the
    merge flow needs the agent that owns the worktree.
    """

    __slots__ = (
        "task_id",
        "agent",
        "chat_id",
        "tab_id",
        "parent_task_id",
        "server_owned",
        "admitted_by",
        "stop_event",
        "task_thread",
        "user_answer_queue",
        "pending_ask_question",
        "pending_ask_id",
        "pending_user_messages",
        "pending_user_attachments",
        "unattributed_prompt_echoes",
        "queued_followup_tasks",
        "queued_followup_files",
        "followup_queue_closed",
        "is_task_active",
        "is_merging",
        "merge_thread",
        "merge_server",
        "interrupted_by_shutdown",
        "stop_acknowledged",
        "frontend_closed",
        "closed_by_run",
        "publication",
        "published",
        "use_parallel",
        "last_user_prompt",
        "client_run_token",
        "run_start_ms",
        "sender",
    )

    def __init__(
        self,
        task_id: str,
        *,
        agent: ChatSorcarAgent | None = None,
        chat_id: str = "",
        tab_id: str = "",
        parent_task_id: str | None = None,
        server_owned: bool = False,
        stop_event: threading.Event | None = None,
        task_thread: threading.Thread | None = None,
        is_task_active: bool = False,
    ) -> None:
        self.task_id: str = task_id
        self.agent: ChatSorcarAgent | None = agent
        self.chat_id: str = chat_id
        self.tab_id: str = tab_id
        self.parent_task_id: str | None = parent_task_id
        self.server_owned: bool = server_owned
        # The label of the agent server that admitted this run (its
        # ``_admission``, not the server: this state outlives it), set
        # where it does; ``None`` for a run no server admitted.  A
        # server that stops sweeps its own runs and these, not another
        # server's.
        self.admitted_by: object | None = None
        self.stop_event: threading.Event | None = stop_event
        self.task_thread: threading.Thread | None = task_thread
        self.user_answer_queue: queue.Queue[str] | None = None
        # The live ``ask_user_question`` text this task is currently
        # blocked on, or ``""`` when no question is pending.  Set by
        # the asking agent thread, cleared when an answer is consumed
        # or the wait aborts; session replays re-broadcast it so a
        # client that connects mid-question also shows the modal.
        # Read/written under the server's ``_state_lock``.
        self.pending_ask_question: str = ""
        # The ``questionId`` minted for the pending ``ask_user_question``
        # call (every ``askUser`` frame of that call carries it), ``""``
        # when none is pending: set with ``pending_ask_question`` and
        # cleared with it (``clear_pending_ask``).  Two asks of the same
        # text get different ids, so an answer naming one never answers
        # the other.  Read/written under the server's ``_state_lock``.
        self.pending_ask_id: str = ""
        self.pending_user_messages: list[str] = []
        # The files attached to the queued steering messages, one list
        # per message (index-aligned with ``pending_user_messages``),
        # drained with them under :data:`STATE_LOCK`: the live agent
        # shows them all as one user message right after the texts,
        # the re-run of a message queued after the run's last step
        # carries only that message's own files.
        self.pending_user_attachments: list[list[Attachment]] = []
        self.unattributed_prompt_echoes: list[str] = []
        # Follow-up tasks the user queued mid-run by sending a
        # steering message wrapped in ``<task>...</task>`` tags.
        # Unlike ``pending_user_messages`` (injected into the LIVE
        # model conversation before the next step), these run as
        # additional sequential subtasks of the same submission once
        # the current task finishes (drained by the task runner's
        # per-subtask loop).  Read/written under :data:`STATE_LOCK`.
        self.queued_followup_tasks: list[str] = []
        # The files attached to each queued follow-up (index-aligned
        # with ``queued_followup_tasks``): the task runs with them.
        self.queued_followup_files: list[list[Attachment]] = []
        # Raised (under :data:`STATE_LOCK`) the moment the runner's
        # subtask loop decides no further drain of
        # ``queued_followup_tasks`` will happen — the final drain
        # found the queue empty, a subtask failed, or the run entered
        # its end-of-run finalization.  From then on a ``<task>``
        # message routes to the plain steering path instead of being
        # queued: a task queued after the last drain would be echoed
        # to the user and then silently discarded by the end-of-run
        # cleanup.  ``_cmd_run`` creates a fresh state per run; a
        # direct ``_run_task`` caller's reused idle state is re-opened
        # by ``_resolve_run_state_locked``.
        self.followup_queue_closed: bool = False
        self.is_task_active: bool = is_task_active
        self.is_merging: bool = False
        # The thread holding the ``is_merging`` claim: the stop guard
        # recognises its own thread's merge, and a claim whose thread
        # died is released as orphaned (``merge_in_progress``).  An
        # interactive merge runs in the event loop's default executor,
        # not in ``task_thread``; shutdown waits for the claim, not the
        # (pooled, long-lived) thread.
        self.merge_thread: threading.Thread | None = None
        # The agent server whose merge, discard or tab disposal the
        # claim is (its ``_admission``), with the thread that claimed
        # it for that server: it holds only while that thread is
        # ``merge_thread``, so no release has to clear it.  That server
        # need not be the one that admitted the run (``admitted_by``):
        # a worktree is merged by the server the action was sent to,
        # and that server's shutdown waits for the claim.  The claim
        # of a run's own thread carries none: the server that admitted
        # the run waits for it.
        self.merge_server: tuple[threading.Thread, object] | None = None
        self.interrupted_by_shutdown: bool = False
        # Raised by the task runner the moment a cancelling
        # ``KeyboardInterrupt`` has been caught and turned into the
        # run's stopped result.  From then on the worker thread is
        # doing legitimate cleanup (persisting the row, presenting the
        # worktree, broadcasting), so the Stop watchdog must not
        # inject a second interrupt merely because the thread is still
        # alive.  Reset with the other per-run flags when the run ends.
        self.stop_acknowledged: bool = False
        self.frontend_closed: bool = False
        # Whether the close that marked the state named its run (an API
        # client's close of its own tab, ``_close_tab``): the next run
        # started in the tab is another one's and does not inherit it.
        self.closed_by_run: bool = False
        # The registry generation the run published its tab with
        # (``_cmd_run``): ``0`` when the tab was closed meanwhile, ``None``
        # for a run whose tab is client-local (a sub-agent's).  What the
        # run's script changes of the tab is published only while the tab
        # is still at it.
        self.publication: int | None = None
        # The tokens the registry gave that publication, which it adds
        # under its lock as it lists the tab (``TabRegistry.update_tab``).
        # The state has them from the row's change on, ``publication``
        # from the run's announcement: a tab that loses its row in
        # between is known by them (``server._run_since_removal``).
        self.published: list[int] = []
        self.use_parallel: bool = True
        self.last_user_prompt: str = ""
        # The client-minted per-submission ``taskId`` of the ``run``
        # command that created this state (``""`` for runs whose
        # client sent none).  A ``stop`` command carrying a ``taskId``
        # only stops the state whose token matches: a late cascade
        # stop from an interrupted ``daemon_client.run`` must never
        # kill a NEWER run that reused the same synthetic ``api-…``
        # tab after the original run finished.
        self.client_run_token: str = ""
        # When the run this state executes began (ms since the epoch),
        # from its admission to its end; 0 for a state that no ``run``
        # command made (a sub-agent's).  The ``startTs`` of every status
        # that shows the run, by which a page's Stop names the run it
        # was pressed for (``_cmd_stop``).
        self.run_start_ms: int = 0
        # The stamps of the ``run`` command this state's task works for
        # that say who sent it (``user``, ``isOwner``, ``userEpoch``, see
        # ``ServerApi._stamp_sender``), from the registration of the
        # run on: whose run it is can be asked before its worker has an
        # agent (``TaskRunner._removed_user_refusal``).  A state that no
        # ``run`` command made (a helper of a task) has those of the
        # task it helps, from its registration on.
        self.sender: dict[str, Any] = {}

    @property
    def is_subagent(self) -> bool:
        """True when this state belongs to a parallel sub-agent run."""
        return self.parent_task_id is not None

    def thread_alive(self) -> bool:
        """True while the run's worker thread is installed and not dead (:func:`thread_alive`)."""
        return thread_alive(self.task_thread)

    def clear_pending_ask(self) -> None:
        """Under the server's ``_state_lock``: forget the pending question, its text and its id."""
        self.pending_ask_question = ""
        self.pending_ask_id = ""

    def ask_pending(self) -> bool:
        """Under the server's ``_state_lock``: True while an ``ask_user_question`` call waits.

        Keyed on the call's ``pending_ask_id``, which every ask gets:
        its text may be empty, and the ask still blocks the task until
        an answer arrives.
        """
        return bool(self.pending_ask_id)

    def running(self) -> bool:
        """True while this state's task is live.

        The one liveness predicate for "is a task running here": the
        worker has raised ``is_task_active``, or its thread is still
        installed and not dead (:meth:`thread_alive`, which counts a
        created-but-unstarted thread so a follow-up typed, a viewer
        attached or a merge requested during ``_cmd_run``'s startup
        window sees the task).  Callers act on the result under
        :data:`STATE_LOCK`.
        """
        return self.is_task_active or self.thread_alive()

    def merge_in_progress(self) -> bool:
        """True while a merge, discard or tab-disposal claim is live.

        Every ``is_merging`` claim records the claiming thread in
        ``merge_thread`` and is released by that same thread in a
        ``finally`` block.  A claim whose thread has died therefore
        can never be released by its owner: it is a leak (the thread
        escaped through a ``BaseException`` its cleanup did not catch)
        that would refuse every later main-tree run on the repository
        and keep a closed tab busy forever, until the daemon restarts.
        Such an orphaned claim is released here, with a warning, so
        the daemon heals itself instead of wedging.

        The check and the release happen under :data:`STATE_LOCK` (a
        re-entrant lock, so callers already holding it are fine): an
        unlocked caller such as the shutdown-signal snapshot must not
        clear a fresh claim that another thread installed between the
        liveness check and the release.
        """
        return locked_call(STATE_LOCK, self._merge_in_progress_locked)

    def _merge_in_progress_locked(self) -> bool:
        if not self.is_merging:
            return False
        thread = self.merge_thread
        if thread is None or thread_alive(thread):
            return True
        logger.warning(
            "Releasing orphaned merge claim on tab %s (task %s): thread %s "
            "died without releasing it",
            self.tab_id, self.task_id, thread.name,
        )
        self.is_merging = False
        self.merge_thread = None
        return False

    def busy(self) -> bool:
        """True when the state is owned by a live task or merge/discard.

        Callers must hold :data:`STATE_LOCK` while acting on the
        result.
        """
        return self.running() or self.merge_in_progress()


def register(state: AgentState) -> None:
    """Install *state* in the registry under ``state.task_id``.

    Last registration wins; replacing a different live entry is legal
    (the old owner keeps its object and cleans up via the
    identity-checked :func:`unregister`).

    Args:
        state: The state to install.
    """
    # ``state.task_id`` is read under the lock: ``rekey`` moves the
    # state (and rewrites the key) under the same lock, so reading it
    # first would install the state under a key ``rekey`` just retired.
    locked_call(STATE_LOCK, _register_locked, state)


def _register_locked(state: AgentState) -> None:
    agent_states[state.task_id] = state
    if not state.is_subagent:
        admit_to_chat_locked(state.chat_id)


def admit_to_chat_locked(chat_id: str) -> None:
    """Under :data:`STATE_LOCK`: count a run admitted to *chat_id* in :data:`chat_admissions`.

    Args:
        chat_id: The chat the run is on; ``""`` (no chat yet) counts nothing.
    """
    if chat_id:
        chat_admissions[chat_id] = chat_admissions.get(chat_id, 0) + 1


def _unregister_locked(task_id: str, state: AgentState | None) -> None:
    if state is not None and agent_states.get(task_id) is not state:
        return
    agent_states.pop(task_id, None)


def unregister(task_id: str, state: AgentState | None = None) -> None:
    """Remove *task_id* from the registry.

    Args:
        task_id: The registry key to remove.
        state: When provided, remove the entry only if it is this
            exact object — a replaced owner must not delete its
            replacement.
    """
    locked_call(STATE_LOCK, _unregister_locked, task_id, state)


def _rekey_locked(state: AgentState, new_task_id: str) -> None:
    if agent_states.get(state.task_id) is state:
        agent_states.pop(state.task_id, None)
    state.task_id = new_task_id
    agent_states[new_task_id] = state


def rekey(state: AgentState, new_task_id: str) -> None:
    """Move *state* to *new_task_id*, updating ``state.task_id``.

    Used when the persisted ``task_history`` row id becomes known for
    a run that was registered under a provisional client id, and for
    each subtask of a multi-``<task>`` prompt.

    Args:
        state: The registered state to move.
        new_task_id: The new registry key.
    """
    if not new_task_id:
        return
    locked_call(STATE_LOCK, _rekey_locked, state, new_task_id)


def get(task_id: object) -> AgentState | None:
    """Return the state registered under *task_id*, or ``None``.

    Args:
        task_id: The task id (any type; coerced to ``str``).
    """
    if task_id is None or task_id == "":
        return None
    return locked_call(STATE_LOCK, agent_states.get, str(task_id))


def _find_by_tab_locked(tab_id: str) -> AgentState | None:
    for state in agent_states.values():
        if state.tab_id == tab_id and state.server_owned:
            return state
    for state in agent_states.values():
        if state.tab_id == tab_id:
            return state
    return None


def find_by_tab(tab_id: str) -> AgentState | None:
    """Return the state launched from *tab_id*, or ``None``.

    The tab's server-owned state when it has one: at most one exists
    per tab (a new run on a tab replaces the tab's previous state).
    Otherwise the first state registered under that tab id, such as a
    sub-agent's, which carries a synthetic tab id of its own.

    Args:
        tab_id: The frontend tab id to look up.
    """
    if not tab_id:
        return None
    return locked_call(STATE_LOCK, _find_by_tab_locked, tab_id)


def _find_by_agent_locked(agent: object) -> AgentState | None:
    for state in agent_states.values():
        if state.agent is agent:
            return state
    return None


def find_by_agent(agent: object) -> AgentState | None:
    """Return the state whose ``agent`` is *agent*, or ``None``.

    Args:
        agent: The live agent instance to look up (identity match).
    """
    if agent is None:
        return None
    return locked_call(STATE_LOCK, _find_by_agent_locked, agent)


def _agent_of_thread_locked(thread: threading.Thread) -> ChatSorcarAgent | None:
    for state in agent_states.values():
        if state.task_thread is thread and state.agent is not None:
            return state.agent
    return None


def current_agent() -> ChatSorcarAgent | None:
    """Return the agent whose task thread is the calling thread, or ``None``.

    Lets code that runs on a task's worker thread without a handle to
    its agent — a SEA's tool, for example — find the agent (and thus
    its ``work_dir``, model and usage counters).  ``None`` when the
    calling thread is not a registered task thread.
    """
    return locked_call(STATE_LOCK, _agent_of_thread_locked, threading.current_thread())


def snapshot() -> list[AgentState]:
    """Return a stable snapshot of every registered state.

    Each state carries its registry key as ``state.task_id``, so
    callers that need ``(task_id, state)`` pairs read it off the
    snapshot directly.
    """
    return locked_call(STATE_LOCK, list, agent_states.values())
