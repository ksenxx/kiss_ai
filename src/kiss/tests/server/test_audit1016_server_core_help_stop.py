# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-10-16 (server-core): a Stop landing inside ``/xxx help``.

``/xxx help`` is answered by the task runner itself from the SEA's
``description()`` (``help_text_if_command``), untrusted code that runs
on the task thread.  The loader converts every raise there —
``BaseException`` included — into a ``SeaError``, and the help branch
of ``_run_task_inner`` catches that error as "the SEA is broken".  A
Stop whose watchdog injected its ``KeyboardInterrupt`` while
``description()`` ran was therefore swallowed:

* the run was answered with a persisted ``task_error`` row reading
  ``"description() of SEA '...' raised: KeyboardInterrupt"`` instead
  of ``"Task stopped by user"``;
* ``_cancel_outcome`` never ran, so the stop was never acknowledged
  and the watchdog's 5-second retry could land a second interrupt in
  the row persistence.

``_run_task`` already treats the same wrapped interrupt from
``_apply_sea`` as a cancellation (``_stop_interrupt_wrapped``); the
help branch now re-raises it to that handler.

Everything here is real: a ``RemoteAccessServer`` on its local
endpoint, a registered user SEA, the real worker thread and the real
watchdog.  The interrupt lands deterministically inside
``description()`` because the getter blocks (polling for a release
file) until the injection arrives; releasing it makes it raise, so a
run that survives the stop still fails without touching a model.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

from kiss.agents.sorcar import persistence, sea_commands
from kiss.core.config import kiss_home
from kiss.server import agent_state
from kiss.tests.agents.sorcar.conftest import reset_sea_registry
from kiss.tests.conftest import wait_for
from kiss.tests.server.parallel_agent_harness import (
    LocalDaemonTestCase,
    LocalJsonClient,
    blocking_sea_script,
    join_workers,
    parked_worker,
)

_STOP_LABEL = "Task stopped by user"


class TestStopDuringHelp(LocalDaemonTestCase):
    """A stop swallowed by the help loader is still a user stop."""

    home_prefix = "kiss-audit1016-help-"

    def setUp(self) -> None:
        os.environ.setdefault("KISS_WORKDIR", "/tmp")
        agent_state.agent_states.clear()
        super().setUp()
        self.tmp = Path(self.tmpdir)
        self.work_dir = Path(self.repo)
        sea = self.tmp / "seas" / "slowhelp" / "slowhelp_sea.py"
        sea.parent.mkdir(parents=True)
        sea.write_text(
            blocking_sea_script(
                "description(self)",
                on_release='raise RuntimeError("released before the stop landed")',
            ),
            encoding="utf-8",
        )
        self.sea_dir = sea.parent
        # SEAS.md lands in the isolated KISS_HOME, never the session's.
        (kiss_home() / "SEAS.md").write_text(str(self.tmp / "seas") + "\n", encoding="utf-8")
        reset_sea_registry()
        self.addCleanup(reset_sea_registry)
        sea_commands.refresh_registry()
        assert sea_commands.get_command("slowhelp") == sea.resolve()
        # Cleanups run last-first: close the client, release the gate,
        # join the pinned workers, then the daemon's own cleanups.
        self.start_daemon()
        self.workers: list[threading.Thread] = []
        self.addCleanup(join_workers, self.workers)
        self.addCleanup((self.sea_dir / "release").write_text, "1", encoding="utf-8")
        self.client = LocalJsonClient(self.endpoint_file)
        self.addCleanup(self.client.close)

    def _run_and_stop(self, prompt: str, tab_id: str) -> None:
        """Send a real ``run`` of *prompt*, park it in ``description()``, stop it."""
        run_token = f"tok-{tab_id}"
        self.client.send({
            "type": "run",
            "prompt": prompt,
            "tabId": tab_id,
            "taskId": run_token,
            "workDir": str(self.work_dir),
            "useWorktree": False,
            "isParallel": False,
            "autoCommit": False,
        })
        entered = self.sea_dir / "entered"
        self.assertTrue(wait_for(entered.exists), "description() never ran")
        self.workers.append(parked_worker(tab_id))
        self.client.send({"type": "stop", "tabId": tab_id, "taskId": run_token})
        ack = self.client.wait_for("stop_ack", tab_id)
        self.assertTrue(ack["accepted"])
        result = self.client.wait_for("result", tab_id)
        self.assertEqual(
            result["text"],
            _STOP_LABEL,
            "BUG: the SEA loader folded the stop's KeyboardInterrupt "
            f"into the answer: {result['text']!r}",
        )
        self.assertFalse(result["success"])
        self.client.wait_for("status", tab_id, running=False)
        # No help row quoting the interrupt was persisted for the
        # stopped run.
        rows = [e for e in persistence._load_history() if e.get("task") == prompt]
        self.assertEqual(
            [e["result"] for e in rows if "KeyboardInterrupt" in str(e.get("result") or "")],
            [],
        )

    def test_stop_during_help_description_is_a_user_stop(self) -> None:
        """KI inside ``description()`` of ``/slowhelp help`` (``SeaError`` path)."""
        self._run_and_stop("/slowhelp help", "help-stop-tab")

    def test_stop_during_check_is_a_user_stop(self) -> None:
        """KI inside ``description()`` of ``/slowhelp check`` (report-text path).

        ``sea_check`` catches the loader's ``SeaError`` itself and
        returns ``"/slowhelp is broken: … KeyboardInterrupt"`` as a
        SUCCESSFUL answer, so the runner cannot see the wrapped
        interrupt at all: only the requested stop tells it apart.
        """
        self._run_and_stop("/slowhelp check", "check-stop-tab")
