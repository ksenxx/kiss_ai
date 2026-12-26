# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-09-02 (cross-boundary): ``web_server`` uses the shared ``pid_alive``.

``web_server._is_pid_alive`` was one of three divergent copies of the
"is this pid alive" probe; it now delegates to
:func:`kiss.core.processes.pid_alive`.  The behaviour the
server relies on is exercised end to end through the cloudflared
pidfile adoption path (:func:`_try_adopt_existing_cloudflared`),
which must decline a pidfile that names a dead or non-positive pid
without probing any metrics port.  A real ``KISS_HOME`` temp dir holds
the pidfile; ``KISS_HOME`` is restored afterwards.  The pidfile names a
loopback port this test listens on, so a metrics probe would show up as
a connection in its backlog; the probe's own live/dead/invalid guards
are covered in ``test_audit0902_sorcar_xb_pid_alive.py``.
"""

from __future__ import annotations

import json
import logging
import socket
from pathlib import Path

import pytest

from kiss.server import web_server as ws
from kiss.tests.agents.sorcar.test_audit0902_sorcar_xb_pid_alive import reaped_pid


def _declines_without_probing(
    home: Path, pid: int, caplog: pytest.LogCaptureFixture,
) -> None:
    """Assert a pidfile naming *pid* is declined as dead, with no metrics connection."""
    with socket.create_server(("127.0.0.1", 0)) as metrics:
        (home / "cloudflared.pid").write_text(
            json.dumps({"pid": pid, "metrics_port": metrics.getsockname()[1]}) + "\n",
            encoding="utf-8",
        )
        assert ws._cloudflared_pidfile() == home / "cloudflared.pid"
        with caplog.at_level(logging.INFO, logger=ws.logger.name):
            assert ws._try_adopt_existing_cloudflared() is None
        # A connect would have completed into the backlog by now (the call is synchronous).
        metrics.setblocking(False)
        with pytest.raises(BlockingIOError):
            metrics.accept()
    assert f"cloudflared pidfile points to dead pid {pid}; ignoring" in caplog.messages


def test_adoption_declines_pidfile_of_reaped_process(
    kiss_home: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """A stale pidfile naming a dead pid is not adopted."""
    _declines_without_probing(kiss_home, reaped_pid(), caplog)


def test_adoption_declines_pidfile_with_non_positive_pid(
    kiss_home: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """``pid: 0`` must never be treated as a live cloudflared."""
    _declines_without_probing(kiss_home, 0, caplog)
