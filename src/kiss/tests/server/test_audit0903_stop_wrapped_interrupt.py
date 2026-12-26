# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-09-03 (server-core): a Stop landing in untrusted setup code.

``_signal_stop``'s watchdog cancels a run by injecting an asynchronous
``KeyboardInterrupt`` into the task thread.  The untrusted-code
loader — ``load_layers`` (which resolves the SEA's ``settings()``)
and ``apply_sea`` (which runs its ``prompt()``) —
executes caller-supplied Python on that thread and converts EVERY
raise, ``BaseException`` included, into its diagnostic error type.
An injected stop landing while such a method runs was therefore
swallowed:

* the run was reported ``"Task failed: SeaError: SEA
  '...': settings() raised: KeyboardInterrupt"`` instead of ``"Task
  stopped by user"``;
* ``_cancel_outcome`` never ran, so the stop was never acknowledged
  (``AgentState.stop_acknowledged`` stayed ``False``) and the
  watchdog's 5-second retry could land a SECOND interrupt in the
  result broadcasting / persistence should they take that long.

Everything here is real: a ``RemoteAccessServer`` serving its local
endpoint, ``run`` / ``stop`` commands sent as ``daemon_client``
would (the ``run`` carries a client-minted ``taskId`` run token and
the ``stop`` repeats it, exercising the run-token guard end to end),
the real worker thread and the real watchdog.  The interrupt lands
deterministically inside the untrusted getter because the getter
blocks (polling for a release file) until the watchdog's injection
arrives.  No LLM is ever invoked: releasing the getter makes it raise,
so a run that survives the stop still dies in setup.

Branch-coverage notes for the fix (``_stop_interrupt_wrapped``):

* ``id(cur) in seen`` (cause/context cycle guard) is unreachable
  without hand-building an exception whose ``__context__`` chain is
  cyclic — real raises never produce one — so it stays uncovered by
  design.
* ``state.interrupted_by_shutdown`` as the stop-requested half is the
  shutdown path (``_stop_active_agent_tasks``), already exercised by
  ``test_audit0902_fix2_server_setup_stop_ack.py``'s shutdown case
  for the unwrapped interrupt; the wrapped variant differs only in
  the flag consulted.
* ``_run_task``'s ``state is None`` re-resolve in its outer catch is
  reachable only when the interrupt lands in the two-statement window
  between ``apply_sea`` returning and the state
  resolution in the try — an interrupt INSIDE the overrides is always
  wrapped, so no deterministic test can park there; the arm stays
  uncovered by design.
"""

from __future__ import annotations

import os
import tempfile
import textwrap
import threading
import time
from pathlib import Path
from typing import Any
from unittest import TestCase

from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.server.task_runner import _stop_interrupt_wrapped
from kiss.tests.conftest import wait_for
from kiss.tests.server.parallel_agent_harness import (
    LocalJsonClient,
    blocking_sea_script,
    join_workers,
    parked_worker,
    rmtree_when_drained,
    serve_local_daemon,
)

_STOP_LABEL = "Task stopped by user"

_BROKEN_GETTER = textwrap.dedent(
    """
    from kiss.agents.seas.base.base_sea import BaseSea


    class Sea(BaseSea):
        def settings(self, settings):
            \"\"\"Raise immediately — a genuinely broken SEA.\"\"\"
            raise ValueError("script bug")
    """
)


class TestStopWrappedInterrupt(TestCase):
    """An injected stop swallowed by a loader is still a user stop."""

    def setUp(self) -> None:
        os.environ.setdefault("KISS_WORKDIR", "/tmp")
        agent_state.agent_states.clear()
        self.tmp = Path(tempfile.mkdtemp(prefix="kiss-audit0903-wrap-"))
        self.addCleanup(rmtree_when_drained, self.tmp)
        self.work_dir = self.tmp / "wd"
        self.work_dir.mkdir()
        # Shut down (pending handler tasks settled) even when the start
        # fails; the loop is stopped, joined and closed.
        self.enterContext(
            serve_local_daemon(str(self.tmp / "sorcar-local.json"), str(self.work_dir)),
        )
        self.client = LocalJsonClient(self.tmp / "sorcar-local.json")
        self.addCleanup(self.client.close)
        # Cleanups run last-first: release any still-blocked getter (it
        # raises on release, failing the run in setup, so no model call
        # can ever happen), then join the workers pinned while parked,
        # failing before the registry is cleared.
        self.workers: list[threading.Thread] = []
        self.addCleanup(join_workers, self.workers, 30.0)
        self.addCleanup((self.tmp / "release").write_text, "1", encoding="utf-8")

    def _write_script(self, name: str, getter: str, marker: str) -> str:
        path = self.tmp / name
        path.write_text(
            blocking_sea_script(
                signature=f"{getter}(self, value)",
                entered=f"entered-{marker}",
                on_release='raise RuntimeError("released before the stop landed")',
            ),
            encoding="utf-8",
        )
        return str(path)

    def _run_and_stop(self, tab_id: str, marker: str, **run_fields: Any) -> None:
        """Send a real ``run``, park it in the getter, and stop it."""
        run_token = f"tok-{tab_id}"
        self.client.send({
            "type": "run",
            "prompt": f"wrapped-stop {tab_id}",
            "tabId": tab_id,
            "taskId": run_token,
            "workDir": str(self.work_dir),
            "useWorktree": False,
            "isParallel": False,
            "autoCommit": False,
            **run_fields,
        })
        entered = self.tmp / f"entered-{marker}"
        self.assertTrue(wait_for(entered.exists, 30.0), f"{entered} never appeared")
        self.workers.append(parked_worker(tab_id))
        # The stop mirrors daemon_client's frames: same tab, same
        # client-minted run token — the run-token guard must accept it.
        self.client.send({
            "type": "stop", "tabId": tab_id, "taskId": run_token,
        })
        ack = self.client.wait_for("stop_ack", tab_id)
        self.assertTrue(ack["accepted"])
        result = self.client.wait_for("result", tab_id)
        self.assertEqual(
            result["text"],
            _STOP_LABEL,
            "BUG: the loader wrapped the stop's KeyboardInterrupt into "
            f"a task error: {result['text']!r}",
        )
        self.assertFalse(result["success"])
        # The terminal status the daemon_client stop confirmation
        # waits on must still arrive.
        self.client.wait_for("status", tab_id, running=False)

    def test_stop_during_agent_script_getter_is_a_user_stop(self) -> None:
        """KI inside ``settings()`` (SeaError site, ``_run_task``)."""
        script = self._write_script("agent.py", "settings", "agent")
        self._run_and_stop("wrap-agent-tab", "agent", seaPath=script)

    def test_stop_during_agent_script_prompt_method_is_a_user_stop(self) -> None:
        """KI inside ``prompt()`` (the other method the loader runs eagerly)."""
        prompt = self._write_script("prompt.py", "prompt", "prompt")
        self._run_and_stop("wrap-prompt-tab", "prompt", seaPath=prompt)

    def test_broken_script_without_stop_stays_a_task_error(self) -> None:
        """No stop requested → a raising getter keeps its diagnostic.

        Covers ``_stop_interrupt_wrapped``'s stop-not-requested early
        return: the run's stop event exists but is never set, so the
        loader's error must surface verbatim, not as a cancellation.
        """
        script = self.tmp / "broken.py"
        script.write_text(_BROKEN_GETTER, encoding="utf-8")
        tab_id = "wrap-broken-tab"
        self.client.send({
            "type": "run",
            "prompt": "broken script",
            "tabId": tab_id,
            "workDir": str(self.work_dir),
            "useWorktree": False,
            "isParallel": False,
            "autoCommit": False,
            "seaPath": str(script),
        })
        result = self.client.wait_for("result", tab_id)
        self.assertIn("SeaError", result["text"])
        self.assertIn("script bug", result["text"])
        self.assertFalse(result["success"])
        self.client.wait_for("status", tab_id, running=False)
        # Once the connection is gone, a wait for an event that never
        # came fails at once instead of waiting out its timeout.
        self.client.ws.close()
        started = time.monotonic()
        with self.assertRaisesRegex(AssertionError, "connection closed"):
            self.client.wait_for("stop_ack", tab_id, timeout=30.0)
        self.assertLess(time.monotonic() - started, 10.0)


class TestStopInterruptWrappedPredicate(TestCase):
    """Remaining branches of ``_stop_interrupt_wrapped``, on real objects.

    The daemon tests above cover the setup catch site of ``_run_task``
    (both blocking methods fail before ``_run_task_inner``); the
    predicate's other decision branches are exercised here directly —
    real :class:`AgentState` objects and real exception chains, no
    doubles.  The wire timing needed to land a NON-interrupt script
    failure while a stop is pending (release racing the watchdog's
    one-second injection) is inherently flaky, so the
    stop-pending-but-no-interrupt branch is pinned here instead.
    """

    def test_predicate_branches(self) -> None:
        wrapped_ki = Exception("loader diagnostic")
        wrapped_ki.__cause__ = KeyboardInterrupt()
        plain_error = Exception("loader diagnostic")
        plain_error.__cause__ = ValueError("script bug")

        # No stop requested: never a cancellation, KI in chain or not.
        idle = AgentState("audit0903-idle", stop_event=threading.Event())
        self.assertFalse(_stop_interrupt_wrapped(wrapped_ki, idle))

        # A state whose run already ended (stop event cleared).
        cleared = AgentState("audit0903-cleared")
        self.assertFalse(_stop_interrupt_wrapped(wrapped_ki, cleared))

        # Stop requested, but the failure does not wrap the interrupt:
        # the script's own error keeps its diagnostic.
        stopped = AgentState("audit0903-stopped", stop_event=threading.Event())
        assert stopped.stop_event is not None
        stopped.stop_event.set()
        self.assertFalse(_stop_interrupt_wrapped(plain_error, stopped))

        # Stop requested and the interrupt sits in the cause chain.
        self.assertTrue(_stop_interrupt_wrapped(wrapped_ki, stopped))

        # The interrupt may also arrive via __context__ (a getter that
        # caught it and raised something else).
        contextual = Exception("secondary")
        contextual.__context__ = KeyboardInterrupt()
        self.assertTrue(_stop_interrupt_wrapped(contextual, stopped))

        # Shutdown-flagged states count as stop-requested too.
        shutdown = AgentState("audit0903-shutdown")
        shutdown.interrupted_by_shutdown = True
        self.assertTrue(_stop_interrupt_wrapped(wrapped_ki, shutdown))
        self.assertFalse(_stop_interrupt_wrapped(plain_error, shutdown))
