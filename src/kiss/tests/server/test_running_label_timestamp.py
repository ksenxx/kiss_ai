# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here


"""Server-side tests of the running label's start/end timestamps.

The browser side of the same clock is covered by
``src/kiss/webapp/test/resumedRunningTaskClock.test.js``.
"""


from __future__ import annotations

import threading
from pathlib import Path

from kiss.agents.sorcar import daemon_client
from kiss.server import web_server
from kiss.tests.server.test_run_agent_subagent_tab import OFFLINE_RUN, DaemonLocalHarness


def test_task_runner_persists_start_end_ts_to_extra():
    """``_save_task_extra`` must persist both timestamps to the
    ``extra`` JSON column so a later history load can flip "Running …"
    to the time the task took without a live ``task_done`` event.  The
    payload is built by :func:`build_task_extra_payload`, so verify the
    returned dict carries ``startTs`` and ``endTs`` end-to-end."""
    from kiss.server.task_runner import build_task_extra_payload

    payload = build_task_extra_payload(
        model="m",
        work_dir="/repo",
        version="v",
        tokens=0,
        cost=0.0,
        steps=0,
        is_parallel=False,
        start_ms=123,
        end_ms=456,
    )
    assert payload["startTs"] == 123, "payload must carry startTs"
    assert payload["endTs"] == 456, "payload must carry endTs"


def _read(p: Path) -> str:
    assert p.is_file(), f"missing: {p}"
    return p.read_text()


class RunTimestampFramesTest(DaemonLocalHarness):
    """A real daemon run's frames carry the agent clock's start and end."""

    def test_running_status_and_task_done_carry_start_and_end_ts(self) -> None:
        """``status: running`` has ``startTs``; ``task_done`` repeats it beside ``endTs``.

        The frontend anchors its "Running …" timer to the first and
        computes the duration from the second, never from its own clock.
        """
        self._install_stub({}, threading.Event(), child_marker="\0no child")
        received = self._open_viewer()
        result = daemon_client.run(
            "time this run", work_dir=self.repo, endpoint_file=self.endpoint_file,
            timeout=60, **OFFLINE_RUN,
        )
        assert result.success is True, result
        self._fence_viewer(received)
        tab = next(
            str(e["tabId"]) for e in received
            if e.get("type") == "status" and str(e.get("tabId", "")).startswith("api-")
        )
        running = [
            e for e in received
            if e.get("type") == "status" and e.get("tabId") == tab and e.get("running") is True
        ]
        done = [e for e in received if e.get("type") == "task_done" and e.get("tabId") == tab]
        assert len(running) == 1 and len(done) == 1, (running, done)
        start_ts = running[0]["startTs"]
        assert isinstance(start_ts, int) and start_ts > 0, running
        assert done[0]["startTs"] == start_ts, done
        assert done[0]["endTs"] >= start_ts, done
        assert received.index(running[0]) < received.index(done[0])


def test_built_html_loads_main_js():
    """Smoke check: the served HTML still references main.js so the
    frontend timestamp handling (driven by
    ``webapp/test/resumedRunningTaskClock.test.js``) is
    actually delivered to the chat page."""
    html = web_server._build_html()  # type: ignore[attr-defined]
    assert "main.js" in html
