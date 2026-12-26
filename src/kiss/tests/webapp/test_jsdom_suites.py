# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Pytest runner for JSDOM integration suites of the chat page.

The assertions live in the ``src/kiss/webapp/test/*.test.js`` files named
below; each runs under ``node`` against the real ``media/main.js`` and must
exit 0 and print its completion line (so a suite that exits early without
running its cases fails).  ``run-all.js`` runs the same files; this module
makes them part of ``uv run pytest`` too.

* ``subagentLiveEventsStream``: a freshly spawned sub-agent's tab renders
  its live events (background or on screen) and its ``task_events``
  replay, never leaking into the parent transcript, on both the stub host
  and the real ``media/transport.js``.
* ``subagentRunningInput``: a sub-agent tab shows ``#input-container``
  while its task runs (follow-ups and ``stop`` carry the sub-agent's tab
  id) and drops it once its ``status`` says ``running: false``.
* ``thoughtPanelEagerToolResult``: a "Thoughts" panel with a ticking
  ``.panel-time`` footer appears right after ``tool_result``, is removed
  again by a following ``tool_call``, is not created after ``finish``,
  and behaves the same in background tabs.
* ``toolResultImages``: base64 ``images`` on a ``tool_result`` render as
  inline zoomable ``<img>`` elements in the tool panel, on the streamed
  bash path too; bad entries are skipped.
* ``fast_complete_picker``: the chat input's fast-complete dropdown (rows
  and icons, suppression, stale replies, Tab/Enter/Escape/arrow keys).
* ``followupSuggestionClickCopies``: a click on a "Suggested next" bar
  copies its prompt into the chat input on every surface the bar is
  rendered on (live, replayed, spliced-in earlier tasks, welcome chips).
* ``historyTaskLeftPadding``: the left whitespace of a History row's
  status-dot column.
* ``historyClickNoInputCopy``: a click on a History row leaves the chat
  input's draft alone and names the tab instead.
* ``historyCronChip``: the CHATS panel's Cron chip hides cron rows until
  it is switched on.
* ``historyFilterDateGroup``: the From/To label, box and picker button of
  the history filter stay on one line.
* ``runAgentSubagentTabParity``: a ``run_agent`` sub-agent's tab opens
  and closes exactly like a ``run_parallel`` child's, on a late connect
  and on a replay of the finished parent too.
* ``runParallelMultiCallNested``: every ``run_parallel`` call, by the
  agent or a sub-agent and at any depth, opens one tab per child, and a
  tab closes only when its own sub-agent finishes.
* ``runParallelSubagentTabDedupe``: one sub-agent, one tab, however many
  times it is announced; announcements for a parent tab this client does
  not own open nothing and resume nothing.
* ``runParallelSpinner``: the composer's wait spinner stays on the
  running parent through a fan-out and a visit to a sub-agent tab.
* ``resumedRunningTaskClock``: a running task loaded into a fresh tab
  shows Stop and a "Running …" label timed from the agent's start at
  once, and a recorded end ahead turns it into the time taken.
* ``settingsClaudeCode``, ``settingsCodex``, ``settingsTunnel``,
  ``settingsTunnelSubpanel``: the settings panel's Claude Code, Codex and
  tunnel subpanels load, paint their status and send their commands.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

_WEBAPP_DIR = Path(__file__).resolve().parents[2] / "webapp"
_JSDOM_PKG = _WEBAPP_DIR / "node_modules" / "jsdom" / "package.json"

# (JS suite, timeout in seconds, completion line the suite prints last)
_SUITES = [
    ("subagentLiveEventsStream", 180, "all subagentLiveEventsStream tests passed"),
    ("subagentRunningInput", 120, "subagentRunningInput.test.js: all tests passed"),
    ("thoughtPanelEagerToolResult", 300, "All tests passed"),
    ("toolResultImages", 300, "All tests passed"),
    ("fast_complete_picker", 120, "passed, 0 failed"),
    ("followupSuggestionClickCopies", 300, "All tests passed"),
    ("historyTaskLeftPadding", 60, "historyTaskLeftPadding.test.js: all assertions passed."),
    ("historyClickNoInputCopy", 60, "historyClickNoInputCopy.test.js: all assertions passed."),
    ("historyCronChip", 120, "historyCronChip.test.js: all tests passed"),
    ("historyFilterDateGroup", 60, "historyFilterDateGroup.test.js: all assertions passed."),
    ("runAgentSubagentTabParity", 120, "runAgentSubagentTabParity: all tests passed"),
    ("runParallelMultiCallNested", 120, "runParallelMultiCallNested.test.js: all tests passed"),
    ("runParallelSubagentTabDedupe", 180, "runParallelSubagentTabDedupe.test.js: all tests passed"),
    ("runParallelSpinner", 120, "runParallelSpinner: all tests passed"),
    ("resumedRunningTaskClock", 60, "resumedRunningTaskClock: all tests passed"),
    ("settingsClaudeCode", 120, "settingsClaudeCode: all tests passed"),
    ("settingsCodex", 120, "settingsCodex: all tests passed"),
    ("settingsTunnel", 120, "settingsTunnel: all tests passed"),
    ("settingsTunnelSubpanel", 120, "settingsTunnelSubpanel: all tests passed"),
]


@pytest.mark.parametrize(("suite", "timeout", "marker"), _SUITES, ids=[s[0] for s in _SUITES])
def test_jsdom_suite(suite: str, timeout: int, marker: str) -> None:
    """The node JSDOM suite exits 0 and prints its completion line."""
    if shutil.which("node") is None:
        pytest.skip("node is not available on PATH")
    if not _JSDOM_PKG.is_file():
        pytest.skip(f"jsdom is not installed under {_JSDOM_PKG.parents[1]}")
    proc = subprocess.run(
        ["node", str(_WEBAPP_DIR / "test" / f"{suite}.test.js")],
        cwd=str(_WEBAPP_DIR),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    output = f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
    assert proc.returncode == 0, f"{suite}.test.js failed (rc={proc.returncode})\n{output}"
    assert marker in proc.stdout, f"{suite}.test.js did not finish\n{output}"
