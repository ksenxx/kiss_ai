# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The launch phase line ("Classifying task…") around a task launch.

A full-chain run: ``AgentServer._run_task`` with the classifier ON,
a stand-in model endpoint answering the classifier call and the
agent's turn, an isolated ``~/.kiss`` and a real git repo.  While the
classifier (a blocking model round trip) is out the user sees
"Classifying task…"; the line is cleared when the agent takes over.
With the classifier off no phase is shown, only the clear.
"""

from __future__ import annotations

import json
import os
import threading
import time
import unittest
from typing import Any

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar.task_classifier import (
    _DISABLE_ENV as _CLASSIFIER_DISABLE_ENV,
)
from kiss.core import config as config_module
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.conftest import clear_classification_cache
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    CapturePrinter,
    IsolatedKissHome,
    StandInModelServer,
    finish_response,
    request_text,
)
from kiss.tests.server.pause import Pause

_CLASSIFIER_MARKER = "You are a task classifier"
_TAB = "launch-phase-tab"
_KEY_FIELDS = (
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENROUTER_API_KEY",
)


def _restore_env(name: str, value: str | None) -> None:
    """Set environment variable *name* back to *value* (``None``: unset)."""
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value


def _restore_keys(saved: dict[str, str]) -> None:
    """Put the provider keys of :data:`_KEY_FIELDS` back."""
    for name, value in saved.items():
        setattr(config_module.DEFAULT_CONFIG, name, value)


def _discard_worktrees() -> None:
    """Discard the worktree of every registered agent that still has one."""
    with agent_state.STATE_LOCK:
        states = list(agent_state.agent_states.values())
    for state in states:
        agent = state.agent
        if agent is not None and getattr(agent, "_wt", None) is not None:
            try:
                agent.discard()
            except Exception:
                pass


def _always(_locals: dict[str, Any]) -> bool:
    """Hold whichever thread enters."""
    return True


def _verdict_body() -> dict[str, Any]:
    """A chat-completions body carrying a "simple task" classifier verdict."""
    return {
        "id": "chatcmpl-kiss-classifier",
        "object": "chat.completion",
        "created": 0,
        "model": STANDIN_MODEL,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": json.dumps({"is_simple": True}),
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 40, "completion_tokens": 12, "total_tokens": 52},
    }


class TestLaunchPhases(unittest.TestCase):
    """Server + agent + repo + endpoint, with the classifier ON."""

    def setUp(self) -> None:
        # Each undo is registered as soon as its change is made, so a
        # setUp that fails part-way still undoes what it did (tearDown
        # runs only after a setUp that succeeded).
        saved_env = os.environ.get(_CLASSIFIER_DISABLE_ENV)
        self.addCleanup(_restore_env, _CLASSIFIER_DISABLE_ENV, saved_env)
        os.environ[_CLASSIFIER_DISABLE_ENV] = "0"
        self.home = IsolatedKissHome(prefix="kiss-launch-phase-")
        self.addCleanup(self.home.cleanup)
        self.repo = self.home.repo
        self.home.write_config(
            max_budget=5.0,
            use_web_browser=False,
            classify_tasks=True,
        )
        self.addCleanup(clear_classification_cache)
        clear_classification_cache()
        keys = config_module.DEFAULT_CONFIG
        saved_keys = {name: getattr(keys, name) for name in _KEY_FIELDS}
        self.addCleanup(_restore_keys, saved_keys)
        for name in _KEY_FIELDS:
            setattr(keys, name, "")
        keys.OPENAI_API_KEY = "kiss-launch-phase-standin-key"
        self.classifier_calls = 0
        # What a test has a client do while the classifier is out, the
        # worker it then joins, and what the agent's turns were sent.
        # With ``held`` the replay is another thread's, and the
        # classifier answers once that thread is held.
        self.replayed_meanwhile: tuple[str, str] | None = None
        self.held: Pause | None = None
        self.replay = threading.Thread(target=self._replay_meanwhile, daemon=True)
        self.worker: threading.Thread | None = None
        self.agent_requests: list[str] = []
        self._lock = threading.Lock()
        self.standin = StandInModelServer(self._respond)
        self.addCleanup(self.standin.stop)
        self.printer = CapturePrinter()
        self.server = AgentServer(printer=self.printer)
        self.server.work_dir = str(self.repo)
        self.addCleanup(_discard_worktrees)
        # Last registered, so run first: no thread of the test is still
        # running when the worktrees, the model and the home go.
        self.addCleanup(self._join_threads)

    def _join_threads(self) -> None:
        """Release a held replay, then join it and the run's worker, failing if one hangs."""
        if self.held is not None:
            self.held.release()
        state = agent_state.find_by_tab(_TAB)
        worker = self.worker or (state.task_thread if state is not None else None)
        for thread in (self.replay, worker):
            if thread is not None and thread.ident is not None:
                thread.join(60)
                self.assertFalse(thread.is_alive(), f"{thread.name} never finished")

    def _respond(self, request: dict[str, Any]) -> dict[str, Any]:
        if _CLASSIFIER_MARKER in request_text(request):
            with self._lock:
                self.classifier_calls += 1
            if self.replayed_meanwhile is not None:
                self.worker = agent_state.find_by_tab(_TAB).task_thread  # type: ignore[union-attr]
                if self.held is None:
                    self._replay_meanwhile()
                else:
                    self.replay.start()
                    self.held.paused.wait(30)
            return _verdict_body()
        with self._lock:
            self.agent_requests.append(request_text(request))
        return finish_response("launch phase done")

    def _replay_meanwhile(self) -> None:
        """Open the task of ``replayed_meanwhile`` in the tab, as a client's history click does."""
        assert self.replayed_meanwhile is not None
        chat_id, task_id = self.replayed_meanwhile
        self.server._replay_session(chat_id, _TAB, task_id=task_id)

    def _cmd(self, *, classify: bool | None = None, **fields: Any) -> dict[str, Any]:
        cmd: dict[str, Any] = {
            "type": "run",
            "tabId": _TAB,
            "prompt": "say hello",
            "model": STANDIN_MODEL,
            "workDir": str(self.repo),
            "isParallel": False,
            "useWebTools": False,
            "maxBudget": 5.0,
            "modelConfig": self.standin.model_config,
            **fields,
        }
        if classify is not None:
            cmd["classifyTasks"] = classify
        return cmd

    def _run(self, *, classify: bool | None = None, **fields: Any) -> None:
        self.server._run_task(self._cmd(classify=classify, **fields))

    def test_launch_phases_are_shown_and_cleared(self) -> None:
        """The user sees "Classifying task…" while the classifier is
        out and the line is cleared when the agent takes over."""
        self._run()
        self.assertEqual(self.classifier_calls, 1)
        events = self.printer.events_of_type("launch_phase")
        self.assertEqual([e["text"] for e in events], ["Classifying task…", ""])
        # Transient: every copy is addressed to the launching tab (the
        # run has no registered task yet, so the printer cannot resolve
        # the tab itself) and never recorded under a taskId.
        self.assertEqual([e.get("tabId") for e in events], ["launch-phase-tab"] * 2)
        self.assertFalse(any(e.get("taskId") for e in events))
        results = self.printer.events_of_type("result")
        self.assertTrue(results and results[-1].get("success") is not False)

    def test_no_classifying_phase_when_the_classifier_is_off(self) -> None:
        self._run(classify=False)
        self.assertEqual(self.classifier_calls, 0)
        phases = [e["text"] for e in self.printer.events_of_type("launch_phase")]
        self.assertEqual(phases, [""])

    def test_a_run_on_a_fixed_prompt_is_not_classified(self) -> None:
        """No edit tools, a caller's base prompt, a rejected profile: no verdict to pay for."""
        for fields in (
            {"toolProfile": "review"},
            {"systemPrompt": "Answer in one word."},
            {"toolProfile": "no-such-profile"},
            # A reviewer's child names no profile: the agent infers ``review``.
            {"parentTaskId": "no-such-parent", "parentReviewer": True},
        ):
            with self.subTest(fields):
                self._run(classify=True, **fields)
                self.assertEqual(self.classifier_calls, 0)
                phases = [e["text"] for e in self.printer.events_of_type("launch_phase")]
                self.assertNotIn("Classifying task…", phases)

    def test_chat_opened_in_the_tab_meanwhile_keeps_its_task_pin(self) -> None:
        """A client opens another chat's task in the tab while the classifier is out.

        The task that replay pins is the tab's: the run then starting in
        its own chat must not take it, or it is seeded with the other
        conversation and the tab forgets the task it shows.
        """
        other_task, other_chat = th._add_task("an older conversation")
        self.replayed_meanwhile = (other_chat, str(other_task))
        self.server._cmd_run(self._cmd(classify=True))
        deadline = time.monotonic() + 60
        while self.worker is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert self.worker is not None, "the run never reached its classification"
        self.worker.join(120)
        self.assertFalse(self.worker.is_alive())
        self.assertEqual(self.server._tab_opened_task_ids.get(_TAB), str(other_task))
        self.assertEqual(len(self.agent_requests), 1)
        self.assertNotIn("an older conversation", self.agent_requests[0])

    def test_a_chat_being_opened_in_the_tab_does_not_seed_the_run_admitted_before_it(self) -> None:
        """The same click, held before it publishes the tab: the tab still shows the run's chat.

        The task that replay pins is the tab's once the replay commits
        the chat with it.  Pinned before, while the tab's view is the
        chat of the run, it is taken by the run for the task it
        continues, and the run is seeded with the other conversation.
        """
        other_task, other_chat = th._add_task("an older conversation")
        self.replayed_meanwhile = (other_chat, str(other_task))
        self.held = Pause(AgentServer._publish_replay_reopen.__code__, _always)
        with self.held:
            self.server._cmd_run(self._cmd(classify=True))
            self.assertTrue(self.held.paused.wait(60), "the replay never reached its publication")
            assert self.worker is not None
            self.worker.join(50)  # a held thread is let go after 60 seconds
            self.assertFalse(self.worker.is_alive())
            self.assertEqual(len(self.agent_requests), 1)
            self.assertNotIn("an older conversation", self.agent_requests[0])
            self.held.release()
            self.replay.join(30)
            self.assertFalse(self.replay.is_alive())
        self.assertFalse(self.held.expired, "the replay was let go before the run ended")
        with self.server._state_lock:
            self.assertEqual(self.server._tab_view_locked(_TAB), (other_chat, str(other_task)))


if __name__ == "__main__":
    unittest.main()
