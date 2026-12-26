# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from another test module)
"""E2E test: the step a task is at pulses only while its chat runs.

The step a running task is at (a tool call that has no result yet) is
marked in the transcript: the node on its rail pulses (``node-pulse``),
a sheen passes over its line (``line-sheen``) and its time counts.  A
chat that does not run shows none of that, however it came to rest.
The daemon may say that nothing runs in a chat without a last event of
the task (``status running:false`` alone, when the task is not live on
it any more), and the step is then left without its result: it stands
still from then on, also after the reader looked at another chat and
unfolded the task's Trajectory.

The page is the real one in a headless Chromium with the fake daemon
of ``scripts/ui_smoothness``; the test says what the daemon says.
(The page's own logic for the marks: webapp/test/panelPulse.test.js.)
"""

from __future__ import annotations

from typing import Any

import pytest

from kiss.tests.webapp.test_chat_smoothness import (
    _harness,
    page_url,  # noqa: F401  (module fixture used by param name)
    playwright,  # noqa: F401  (module fixture used by param name)
)

# The daemon says *events* to the page, one after the other.
SAY_JS = """events => events.forEach(data =>
  window.dispatchEvent(new MessageEvent('message', {data})))"""

# The chat on screen: whether the page shows it as running, which of the
# two animations of a step that runs are on the page, whether the step
# is seen and the time it shows.
STEP_JS = """() => {
  const names = new Set(document.getAnimations().map(animation => animation.animationName));
  const step = document.querySelector('#output .tc');
  return {
    running: document.body.classList.contains('task-running'),
    animations: ['line-sheen', 'node-pulse'].filter(name => names.has(name)),
    seen: step.getClientRects().length > 0,
    elapsed: step.querySelector('.panel-elapsed').textContent,
  };
}"""

SHOW_CHAT_JS = "chat => window._testApi.switchToTab(chat)"

UNFOLD_TRAJECTORY_JS = """() => document
  .querySelectorAll('#output .trajectory.collapsed > .trajectory-h')
  .forEach(header => header.click())"""


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_the_step_of_a_task_pulses_only_while_its_chat_runs(
    playwright: Any, page_url: str, profile: str
) -> None:
    """A step without its result pulses in a running chat and stands still in an idle one."""
    session = _harness("session").Session(playwright, page_url, profile)
    try:
        page = session.page
        chat = page.evaluate("() => window._testApi.getActiveTabId()")
        page.evaluate(SAY_JS, [
            {"type": "status", "running": True, "tabId": chat, "startTs": 1000},
            {"type": "tool_call", "name": "Bash", "command": "sleep 600",
             "description": "Wait", "tabId": chat, "ts": 1000},
        ])
        # The reader looks at another chat and comes back to the one
        # that runs: its step pulses and its time counts.
        page.evaluate("() => window._testApi.createNewTab()")
        other = page.evaluate("() => window._testApi.getActiveTabId()")
        page.evaluate(SHOW_CHAT_JS, chat)
        step = page.evaluate(STEP_JS)
        assert step["running"] and step["seen"], step
        assert step["animations"] == ["line-sheen", "node-pulse"], step
        page.wait_for_function(
            f"elapsed => ({STEP_JS})().elapsed !== elapsed", arg=step["elapsed"], timeout=30000
        )

        # The daemon says that nothing runs in the chat, and no more.
        page.evaluate(SAY_JS, [{"type": "status", "running": False, "tabId": chat}])
        page.evaluate(SHOW_CHAT_JS, other)
        page.evaluate(SHOW_CHAT_JS, chat)
        page.evaluate(UNFOLD_TRAJECTORY_JS)
        step = page.evaluate(STEP_JS)
        # The time of a step that counted would have changed by now.
        page.wait_for_timeout(1500)
        assert page.evaluate(STEP_JS) == {
            "running": False, "animations": [], "seen": True, "elapsed": step["elapsed"],
        }
        assert session.errors == []
    finally:
        session.close()
