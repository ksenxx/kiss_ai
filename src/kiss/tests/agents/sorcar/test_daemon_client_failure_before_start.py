# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test: ``daemon_client.run`` returns when a task fails before it starts.

``task_runner._run_task`` resolves the chat and work-dir overrides
BEFORE it broadcasts the initial ``status running=true``.  When that
setup raises (a stop injected from the sub-agent tab, a failed state
resolution), the ``except`` broadcasts ``result {success: false}`` and
the ``finally`` broadcasts the terminal ``status running=false`` — and
``running=true`` is never sent.

Before the fix the client's terminal-status branch required
``started`` (set only by ``running=true``), so this terminal status was
ignored: the read loop waited out the whole timeout (forever with
``timeout=None``) for a task that had already finished.  The fix treats
the terminal status as final whenever a ``result`` was already received.

The daemon stand-in is the real local-WSS server of
:class:`~kiss.tests.agents.sorcar.test_daemon_client_tab_close_wave3._ScriptedDaemon`
answering the ``run`` command with exactly that failure sequence.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from kiss.agents.sorcar import daemon_client
from kiss.tests.agents.sorcar.test_daemon_client_tab_close_wave3 import _ScriptedDaemon

#: The task fails in the daemon's setup: its ``result``, then the terminal
#: status, and never ``running=true``.
_FAIL_BEFORE_START = [
    {
        "type": "result",
        "taskId": "task-prestart-1",
        "success": False,
        "text": "Failed to resolve the chat state",
        "cost": "$0.0000",
        "total_tokens": 0,
        "step_count": 0,
    },
    {"type": "status", "running": False},
]


def test_run_returns_failure_when_task_dies_before_running_true() -> None:
    """A ``result`` + terminal status without ``running=true`` ends ``run`` promptly.

    ``timeout=None`` makes the pre-fix behaviour an unbounded hang (the
    loop only wakes every 10 s to re-check for an abort), so the test
    runs the client on a helper thread and bounds the wait itself.
    """
    daemon = _ScriptedDaemon(_FAIL_BEFORE_START)
    outcome: dict[str, Any] = {}

    def call() -> None:
        try:
            outcome["result"] = daemon_client.run(
                "doomed child task", endpoint_file=daemon.endpoint_file, timeout=None,
            )
        except BaseException as exc:  # noqa: BLE001 — capture for assert
            outcome["exc"] = exc

    worker = threading.Thread(target=call, daemon=True)
    started_at = time.monotonic()
    worker.start()
    try:
        worker.join(timeout=5)
        elapsed = time.monotonic() - started_at
        assert not worker.is_alive(), "run() hung after the task's terminal status"
        assert "exc" not in outcome, f"run() raised: {outcome.get('exc')!r}"
        assert elapsed < 5, f"run() took {elapsed:.1f}s to return"
        result = outcome["result"]
        assert result.success is False
        assert result.text == "Failed to resolve the chat state"
        assert result.task_id == "task-prestart-1"
        # The normal exit path still releases the client's synthetic
        # tab; the stop cascade is for aborted waits only.  ``sent``
        # waits for the client to disconnect: the whole transcript.
        assert daemon.sent() == ["closeTab"]
    finally:
        daemon.close()
        # A hung client ends with its peer gone: join it before teardown.
        worker.join(timeout=30)
        assert not worker.is_alive(), "run() outlived its daemon"
