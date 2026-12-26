# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A refused ``run`` must end ``daemon_client.run`` at once, not after its timeout.

The daemon turns a ``run`` down (``commands._refuse_run``, e.g. while a
self-update is being installed) with exactly two frames on the client's
tab: ``status running=false`` and ``error code="prompt_refused"``.
Before the fix the receive loop ignored both — the status because
nothing had started and no result existed, the error because the loop
never looked at ``error`` frames — so the client waited out its whole
``timeout`` and, with ``timeout=None`` (the ``run_agent`` job thread,
cron jobs), hung until the daemon closed the socket.  The fix raises
:class:`daemon_client.RunRefusedError` with the daemon's reason.

End-to-end against the real local-WSS daemon stand-in of
:class:`~kiss.tests.agents.sorcar.test_daemon_client_tab_close_wave3._ScriptedDaemon`
that answers the ``run`` with the refusal and keeps the socket open, as
the daemon does when the install failed and the barrier was lowered.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from kiss.agents.sorcar import daemon_client
from kiss.tests.agents.sorcar.test_daemon_client_tab_close_wave3 import _ScriptedDaemon

_REASON = "An update is being installed; wait for the daemon to restart."
#: What ``commands._refuse_run`` broadcasts on the client's tab.
_REFUSAL: list[dict[str, Any]] = [
    {"type": "status", "running": False},
    {"type": "error", "code": "prompt_refused", "text": _REASON},
]


@pytest.mark.parametrize("timeout", [None, 30.0])
def test_refused_run_raises_at_once(timeout: float | None) -> None:
    """``run`` raises ``RunRefusedError`` with the daemon's reason within a second.

    With ``timeout=None`` the pre-fix behaviour is an unbounded hang
    and with ``timeout=30`` a 30 s wait ending in ``TimeoutError``, so
    the client runs on a helper thread and the test bounds the wait.
    """
    daemon = _ScriptedDaemon(_REFUSAL)
    outcome: dict[str, Any] = {}

    def call() -> None:
        try:
            outcome["result"] = daemon_client.run(
                "refused task", endpoint_file=daemon.endpoint_file, timeout=timeout,
            )
        except BaseException as exc:  # noqa: BLE001 — capture for assert
            outcome["exc"] = exc

    worker = threading.Thread(target=call, daemon=True)
    started_at = time.monotonic()
    worker.start()
    try:
        worker.join(timeout=5)
        elapsed = time.monotonic() - started_at
        assert not worker.is_alive(), "run() did not notice the refusal"
        assert "result" not in outcome, f"run() returned {outcome.get('result')!r}"
        exc = outcome["exc"]
        assert isinstance(exc, daemon_client.RunRefusedError), repr(exc)
        assert not isinstance(exc, (TimeoutError, ConnectionError))
        assert _REASON in str(exc)
        assert elapsed < 5, f"run() took {elapsed:.1f}s to notice the refusal"
        # No task was started, so nothing is stopped: only the client's
        # synthetic tab is released.  ``sent`` waits for the client to
        # disconnect: the whole transcript.
        assert daemon.sent() == ["closeTab"]
        assert daemon.run["type"] == "run"
    finally:
        daemon.close()
        # A hung client ends with its peer gone: join it before teardown.
        worker.join(timeout=30)
        assert not worker.is_alive(), "run() outlived its daemon"
