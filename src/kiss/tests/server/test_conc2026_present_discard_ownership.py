# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""M-C1: ``_present_pending_worktree``'s empty-branch discard must
re-check ownership under the lock before claiming ``is_merging``.

The empty-branch discard in ``_present_pending_worktree`` was the only
``is_merging`` claim site with no ``state.busy()`` / pending re-check:
it saved, overwrote and blindly restored the flag.  The presenter's
changed-files probe runs outside the lock, so two consequences follow
in the window between that probe and the discard's locked section:

1. **Own-task variant** — a run submitted on the tab in that window
   sets up a fresh (still empty) worktree; the presenter's probe finds
   it empty and ``wt_agent.discard`` deletes the directory and branch
   out from under the running task.

2. **Foreign-holder variant** — another thread legitimately holding
   the tab's ``is_merging`` (a session resume's
   ``_emit_pending_worktree`` presentation) has its live flag captured
   as ``prev_merging=True`` and blindly restored after the real owner
   cleared it, wedging the tab (every later run / merge / discard
   refused) until restart.

The fix re-checks, in the same critical section that takes the claim:
the state and agent are still the ones read outside the lock, the
worktree is still pending, and the tab is idle or busy solely with the
CURRENT thread's own claim (the ``_emit_pending_worktree`` caller).

Everything here is real: a real git repository, a real linked worktree
created by the agent's own ``create_worktree`` tool, real ``run`` /
``worktreeAction`` commands dispatched through
``AgentServer._handle_command``, real threads.  The model is a local
stand-in that scripts each task (``create_worktree``, what the test
queued, ``finish``), and the racing presenter is held at a natural
seam by a :class:`~kiss.tests.server.pause.Pause`, which observes the
real method and replaces nothing.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
import unittest
from collections import deque
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.conftest import (
    clear_agent_states,
    init_repo,
    join_run_workers,
    kiss_wt_branches,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    OfflineFastModel,
    StandInModelServer,
    finish_response,
    tool_call_response,
)
from kiss.tests.server.pause import Pause

_WAIT = 30.0

#: A model reply: the task writes ordinary output into its worktree (its Bash tool's directory).
_LATE_WRITE = tool_call_response("Bash", {
    "command": "printf 'must survive\\n' > late-output.txt",
    "description": "write the late output",
})


def _create_worktree() -> dict[str, Any]:
    """A task's first model reply: isolate in a worktree, with the agent's own tool."""
    return tool_call_response("create_worktree", {})


def _held(
    started: threading.Event, release: threading.Event, reply: dict[str, Any],
) -> dict[str, Any]:
    """A model reply held from *started* until *release* (bounded), then *reply*.

    The task has its worktree by then and waits for the model, so the
    worktree stays live, with nothing written into it, until the release.
    A reply nobody released ends the task without what *reply* asks for.
    """
    started.set()
    if not release.wait(_WAIT):
        return finish_response("the held model reply was never released")
    return reply


def _about_to_discard(
    thread: threading.Thread, found_empty: list[Any], frame_locals: dict[str, Any],
) -> bool:
    """Match *thread* entering ``_discard_if_clean``; note the worktree its probe found empty."""
    if threading.current_thread() is not thread:
        return False
    found_empty.append(frame_locals["wt"])
    return True


class _ProbeGate:
    """Hold one thread once, right after its presentation's unlocked changed-files probe.

    That probe (the server's real ``_list_pending``) opens a
    presentation's race window.  A presentation whose probe found every
    pending worktree empty goes on to ``_discard_if_clean``, and the
    thread is held as it enters it (a :class:`Pause`: the real method
    is observed, nothing is replaced); ``found_empty`` then holds the
    worktree it is about to discard.  On exit the hold is released and
    the held thread is joined (bounded).
    """

    def __init__(self, thread: threading.Thread) -> None:
        self.thread = thread
        self.found_empty: list[Any] = []
        self._pause = Pause(
            AgentServer._discard_if_clean.__code__,
            partial(_about_to_discard, thread, self.found_empty),
            hold=_WAIT,
        )
        self.parked = self._pause.paused

    def __enter__(self) -> _ProbeGate:
        self._pause.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        self._pause.__exit__(*exc)
        if self.thread.ident is not None:
            self.thread.join(_WAIT)

    def resume(self) -> None:
        """Release the held thread and require it to end within the bound."""
        self._pause.release()
        self.thread.join(_WAIT)
        assert not self.thread.is_alive(), "the held presenter never finished"
        assert not self._pause.expired, "the held presenter was released by its timeout"


class TestPresentDiscardOwnership(unittest.TestCase):
    """Real server, real git repo, isolated persistence, a local stand-in for the model."""

    def setUp(self) -> None:
        # Every resource is undone by a cleanup registered as soon as it
        # exists (cleanups run last-first, also after a failed setUp or
        # test): the task threads end first, then the worktrees go, the
        # stand-in model stops and the history DB is drained and released
        # before the tree holding it is removed.
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-conc2026-mc1-")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.repo = str(Path(self.tmpdir) / "repo")
        init_repo(self.repo)
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        self._earlier = set(threading.enumerate())
        self.enterContext(OfflineFastModel())
        self._replies: deque[Callable[[], dict[str, Any]]] = deque()
        self.standin = StandInModelServer(self._respond)
        self.addCleanup(self.standin.stop)
        self.addCleanup(self._discard_pending_worktrees)
        self._releases: list[threading.Event] = []
        self.addCleanup(self._end_tasks)
        self.printer = MemoryPrinter()
        self.server = AgentServer(self.printer)
        self.server.work_dir = self.repo

    def _respond(self, _request: dict[str, Any]) -> dict[str, Any]:
        """The stand-in model: the next reply queued for the task, then ``finish``."""
        try:
            reply = self._replies.popleft()
        except IndexError:
            return finish_response()
        return reply()

    def _end_tasks(self) -> None:
        """Let every held model reply go and require every task worker to end.

        The workers are the live ``_run_task`` threads this test started,
        not the registry's ``task_thread`` field, which a finishing run
        clears before its terminal status.
        """
        for release in self._releases:
            release.set()
        join_run_workers(self._earlier, timeout=_WAIT)

    @staticmethod
    def _discard_pending_worktrees() -> None:
        """Discard every worktree a test left pending, then empty the registry."""
        for state in agent_state.snapshot():
            if state.agent is not None and state.agent._wt_pending:
                try:
                    state.agent.discard()
                except Exception:  # pragma: no cover — cleanup best-effort
                    pass
        clear_agent_states()

    # -- helpers ---------------------------------------------------

    def _release_event(self) -> threading.Event:
        """Return an event a held model reply waits on; tearDown sets it on every path."""
        release = threading.Event()
        self._releases.append(release)
        return release

    def _status_ends(self, tab_id: str) -> list[dict[str, Any]]:
        return [
            ev
            for ev in list(self.printer.emitted)
            if ev.get("type") == "status"
            and ev.get("running") is False
            and ev.get("tabId") == tab_id
        ]

    def _dispatch_run(self, tab_id: str, *then: Callable[[], dict[str, Any]]) -> None:
        """Start a task that isolates itself in a worktree, gets the replies *then* and finishes.

        It never calls ``commit_and_merge``: its first ``finish`` with the
        worktree unmerged is refused once, the next one ends the task.
        """
        self._replies.extend((_create_worktree, *then))
        self.server._handle_command({
            "type": "run",
            "prompt": "task",
            "workDir": self.repo,
            "tabId": tab_id,
            "model": STANDIN_MODEL,
            "modelConfig": self.standin.model_config,
            "classifyTasks": False,
        })

    def _wait_task_end(self, tab_id: str, before: int) -> None:
        deadline = time.time() + 60
        while time.time() < deadline:
            if len(self._status_ends(tab_id)) > before:
                return
            time.sleep(0.01)
        raise AssertionError(f"task on tab {tab_id!r} never finished")

    def _make_pending_empty_worktree(self, tab_id: str) -> tuple[Path, str]:
        """Run a real worktree task, then leave the tab an empty pending worktree.

        The post-task path discards an empty worktree, so the state a
        later resume's presentation probes (a pending, empty
        ``kiss/wt-*`` worktree — what a daemon that died mid-task
        leaves behind) is made on the idle tab's agent directly.
        """
        before = len(self._status_ends(tab_id))
        self._dispatch_run(tab_id)
        self._wait_task_end(tab_id, before)
        discarded = [
            (ev.get("action"), ev.get("success"))
            for ev in list(self.printer.emitted)
            if ev.get("type") == "worktree_result" and ev.get("tabId") == tab_id
        ]
        assert discarded == [("discard", True)], f"the task left no worktree: {discarded}"
        state = agent_state.find_by_tab(tab_id)
        assert state is not None
        agent = state.agent or ChatSorcarAgent("Sorcar")
        assert not agent._wt_pending, "the empty worktree is discarded post-task"
        agent._enter_work_dir(self.repo)
        assert agent.create_worktree().startswith("Created worktree")
        with agent_state.STATE_LOCK:
            state.agent = agent
        wt_dir = state.agent._wt_dir
        branch = state.agent._wt_branch
        assert wt_dir is not None and branch is not None
        self.assertTrue(wt_dir.exists())
        self.assertIn(branch, kiss_wt_branches(self.repo))
        return wt_dir, str(branch)

    # -- tests -----------------------------------------------------

    def test_present_refuses_to_discard_a_running_tasks_fresh_worktree(
        self,
    ) -> None:
        """Own-task variant: a presenter that probed the tab's pending
        empty worktree and was descheduled must NOT discard the fresh,
        still-empty worktree of a task that started on the tab in the
        meantime (the new run retires the old pending worktree and the
        agent creates a new one with ``create_worktree``)."""
        tab_id = "tab-mc1-own"
        old_wt_dir, _old_branch = self._make_pending_empty_worktree(tab_id)

        # The task isolates itself in a fresh worktree and its next model
        # call is held, so that worktree stays live (and empty) while A
        # resumes.
        stub_started = threading.Event()
        stub_release = self._release_event()
        held_finish = partial(_held, stub_started, stub_release, finish_response())

        a_error: list[BaseException] = []

        def present() -> None:
            try:
                self.server._present_pending_worktree(tab_id)
            except BaseException as exc:  # pragma: no cover — must not raise
                a_error.append(exc)

        thread_a = threading.Thread(target=present, daemon=True)
        # Park A inside its presentation, right after the unlocked
        # changed-files probe — the production race window.
        with _ProbeGate(thread_a) as gate:
            thread_a.start()
            self.assertTrue(gate.parked.wait(_WAIT), "A never probed")

            # A new run starts on the tab inside A's window: it retires
            # the old pending worktree and sets up a fresh one.
            self._dispatch_run(tab_id, held_finish)
            deadline = time.time() + 30
            wt_dir: Path | None = None
            fresh_branch: str | None = None
            while time.time() < deadline:
                state = agent_state.find_by_tab(tab_id)
                if (
                    state is not None
                    and state.agent is not None
                    and state.agent._wt_pending
                    and stub_started.is_set()
                ):
                    wt_dir = state.agent._wt_dir
                    fresh_branch = state.agent._wt_branch
                    break
                time.sleep(0.005)
            self.assertIsNotNone(wt_dir, "run never set up its worktree")
            assert wt_dir is not None
            self.assertNotEqual(wt_dir, old_wt_dir)
            self.assertFalse(old_wt_dir.exists(), "old worktree not retired")
            self.assertTrue(wt_dir.exists())
            branches = kiss_wt_branches(self.repo)
            self.assertIn(fresh_branch, branches)

            # A resumes: its re-probe finds the fresh worktree empty —
            # and must now refuse the discard because the tab is busy
            # with a thread that is not A.
            gate.resume()
            self.assertEqual(a_error, [])

            self.assertTrue(
                wt_dir.exists(),
                "presentation discarded the running task's worktree",
            )
            self.assertEqual(kiss_wt_branches(self.repo), branches)
            state = agent_state.find_by_tab(tab_id)
            assert state is not None
            self.assertFalse(
                state.is_merging,
                "presentation left a stale is_merging claim",
            )
            self.assertIsNone(state.merge_thread)

        # The parked task finishes normally afterwards.
        stub_release.set()
        self._wait_task_end(tab_id, before=1)

    def test_present_refuses_while_a_foreign_thread_holds_the_claim(
        self,
    ) -> None:
        """Foreign-holder variant: while thread B legitimately holds
        the tab's ``is_merging`` (a resume's ``_emit_pending_worktree``
        presentation), a concurrent presenter must refuse instead of
        capturing B's live flag and blindly restoring it after B cleared
        it."""
        tab_id = "tab-mc1-foreign"
        wt_dir, branch = self._make_pending_empty_worktree(tab_id)

        b_error: list[BaseException] = []

        def emit() -> None:
            try:
                self.server._emit_pending_worktree(tab_id)
            except BaseException as exc:  # pragma: no cover — must not raise
                b_error.append(exc)

        thread_b = threading.Thread(target=emit, daemon=True)
        # Park B inside its presentation, right after the changed-files
        # probe, while it holds the is_merging claim taken by
        # _emit_pending_worktree.
        with _ProbeGate(thread_b) as gate:
            thread_b.start()
            self.assertTrue(gate.parked.wait(_WAIT), "B never probed")

            state = agent_state.find_by_tab(tab_id)
            assert state is not None
            self.assertTrue(state.is_merging)
            self.assertIs(state.merge_thread, thread_b)

            # A concurrent presenter (a second resume) must refuse.
            self.server._emit_pending_worktree(tab_id)

            self.assertTrue(
                wt_dir.exists(),
                "concurrent presenter discarded the claimed worktree",
            )
            self.assertIn(branch, kiss_wt_branches(self.repo))
            self.assertTrue(
                state.is_merging,
                "concurrent presenter clobbered the owner's claim",
            )
            self.assertIs(
                state.merge_thread,
                thread_b,
                "concurrent presenter overwrote the owner's merge_thread",
            )

            # B resumes and, as the claim owner, discards the empty
            # branch itself; the claim is released afterwards — the
            # tab must NOT be wedged by a stale restore.
            gate.resume()
            self.assertEqual(b_error, [])

        self.assertFalse(wt_dir.exists(), "owner's own discard never ran")
        self.assertNotIn(branch, kiss_wt_branches(self.repo))
        state = agent_state.find_by_tab(tab_id)
        assert state is not None
        self.assertFalse(
            state.is_merging,
            "stale is_merging restore wedged the tab",
        )
        self.assertIsNone(state.merge_thread)
        self.assertFalse(state.busy())

    def test_present_refuses_when_the_pending_worktree_is_already_gone(
        self,
    ) -> None:
        """Pending-cleared variant: a user Discard landing between the
        presenter's probe and its locked claim clears ``_wt_pending``;
        the presenter must stand down instead of re-discarding."""
        tab_id = "tab-mc1-gone"
        wt_dir, branch = self._make_pending_empty_worktree(tab_id)

        a_error: list[BaseException] = []

        def present() -> None:
            try:
                self.server._present_pending_worktree(tab_id)
            except BaseException as exc:  # pragma: no cover — must not raise
                a_error.append(exc)

        thread_a = threading.Thread(target=present, daemon=True)
        with _ProbeGate(thread_a) as gate:
            thread_a.start()
            self.assertTrue(gate.parked.wait(_WAIT), "A never probed")

            # The user clicks Discard while A is parked: the real
            # worktreeAction command discards the pending branch.
            self.server._handle_command({
                "type": "worktreeAction",
                "action": "discard",
                "tabId": tab_id,
            })
            self.assertFalse(wt_dir.exists())
            state = agent_state.find_by_tab(tab_id)
            assert state is not None
            agent = state.agent
            assert agent is not None
            self.assertFalse(agent._wt_pending)

            gate.resume()
            self.assertEqual(a_error, [])

            self.assertFalse(
                state.is_merging,
                "stood-down presenter left a stale is_merging claim",
            )
            self.assertIsNone(state.merge_thread)
            self.assertFalse(state.busy())

    def test_stale_empty_probe_never_discards_late_task_output(self) -> None:
        """Review finding 8: the discard decision must not rest on a
        probe taken BEFORE the ownership claim.

        Schedule: the presenter probes the running task's worktree and
        sees ``[]``; the task then writes ordinary output and fully
        finishes (clearing ``busy``, keeping the pending worktree);
        the presenter resumes — state, agent and pending all still
        match and the busy check passes.  Pre-fix it accepted the
        stale empty answer and the automatic ``discard()`` deleted
        the completed output and its branch.  Post-fix the probe is
        repeated under the claim, so the presenter sees the output and
        presents the Merge/Discard buttons instead.
        """
        tab_id = "tab-mc1-stale-empty"
        stub_started = threading.Event()
        allow_write = self._release_event()

        # The task isolates itself in a worktree; its next model call is
        # held, then answered with the write of its output.
        late_write = partial(_held, stub_started, allow_write, _LATE_WRITE)

        errors: list[BaseException] = []

        def present() -> None:
            try:
                self.server._present_pending_worktree(tab_id)
            except BaseException as exc:  # pragma: no cover — must not raise
                errors.append(exc)

        presenter = threading.Thread(target=present, daemon=True)
        before = len(self._status_ends(tab_id))
        with _ProbeGate(presenter) as gate:
            self._dispatch_run(tab_id, late_write)
            self.assertTrue(stub_started.wait(30), "task never started")
            deadline = time.time() + 30
            state = None
            while time.time() < deadline:
                state = agent_state.find_by_tab(tab_id)
                if (
                    state is not None
                    and state.agent is not None
                    and state.agent._wt_pending
                ):
                    break
                time.sleep(0.005)
            assert state is not None and state.agent is not None
            self.assertTrue(state.agent._wt_pending, "no pending worktree")
            wt_dir = state.agent._wt_dir
            branch = state.agent._wt_branch
            assert wt_dir is not None and branch is not None
            self.assertTrue(wt_dir.exists())

            presenter.start()
            self.assertTrue(gate.parked.wait(_WAIT), "presenter never probed")
            self.assertEqual(
                [wt.wt_dir for wt in gate.found_empty],
                [wt_dir],
                "the first probe must be the empty one",
            )

            # The task writes AFTER the empty probe, then fully ends.
            allow_write.set()
            self._wait_task_end(tab_id, before)
            self.assertTrue(Path(wt_dir, "late-output.txt").is_file())
            state = agent_state.find_by_tab(tab_id)
            assert state is not None
            deadline = time.time() + 30
            while state.busy() and time.time() < deadline:
                time.sleep(0.005)
            self.assertFalse(state.busy())

            emitted_before = len(self.printer.emitted)
            gate.resume()
            self.assertEqual(errors, [])

            # The completed output survives, on disk and on the branch.
            self.assertTrue(
                wt_dir.exists(),
                "stale empty probe discarded the finished task's worktree",
            )
            self.assertTrue(Path(wt_dir, "late-output.txt").is_file())
            self.assertIn(branch, kiss_wt_branches(self.repo))
            # The presenter re-probed under its claim and presented
            # the Merge/Discard buttons for the late output instead.
            done_events = [
                ev for ev in self.printer.emitted[emitted_before:]
                if ev.get("type") == "worktree_done"
                and ev.get("tabId") == tab_id
            ]
            self.assertTrue(
                any(ev.get("branch") == branch for ev in done_events),
                f"no worktree_done presenting the late output: "
                f"{done_events!r}",
            )
            self.assertFalse(state.is_merging, "stale is_merging claim")
            self.assertIsNone(state.merge_thread)

    def test_idle_empty_pending_worktree_is_still_auto_discarded(self) -> None:
        """The ownership re-check must not break the legitimate path:
        an idle tab's empty pending worktree is auto-discarded by the
        ``_emit_pending_worktree`` presentation on resume."""
        tab_id = "tab-mc1-idle"
        wt_dir, branch = self._make_pending_empty_worktree(tab_id)
        probes: list[str] = []

        def count_probe(local: dict[str, Any]) -> bool:
            probes.append(local["self"].__class__.__name__)
            return False

        # The presentation already runs under the resume's claim, so
        # its empty answer cannot go stale: the worktree is probed once.
        with Pause(AgentServer._list_pending.__code__, count_probe):
            self.server._emit_pending_worktree(tab_id)
        self.assertEqual(len(probes), 1, probes)

        self.assertFalse(wt_dir.exists(), "empty branch was not discarded")
        self.assertNotIn(branch, kiss_wt_branches(self.repo))
        state = agent_state.find_by_tab(tab_id)
        assert state is not None
        self.assertFalse(state.is_merging)
        self.assertIsNone(state.merge_thread)
        self.assertFalse(state.busy())


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
