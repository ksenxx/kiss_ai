# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The extension's service worker (``chrome_extension/background.js``) in a Node VM.

The shipped script is loaded unmodified into a ``vm`` context whose
``chrome`` API is a small tab model scripted by the test (the one thing
Node does not have), the way the bridge tests script the extension's side
of the socket; ``handleCommand`` is driven with the frames KISS sends.
The model can hold one API call open, which lets a command's deadline
pass in the middle of it deterministically.

Focus-mutating commands serialize on one queue, and a command that
overran its deadline is answered and its queue slot released while its
own promise is still pending.  A timed-out screenshot therefore resumed
after the next command had opened its tab, activated the old tab and
captured it: the later, successful command no longer owned the focus.
Every focus-mutating step that follows an await now checks the deadline
first.

Why a scripted ``chrome`` model rather than a real Chromium: the
interleaving under test is a deadline that expires while one particular
``chrome.tabs`` call (``get`` or ``update``) is still in flight.  A real
browser answers those calls in microseconds and offers no hook to hold
one open, so that ordering cannot be produced there on demand; the
real-browser deadline cases (an overrun, a late answer, a queued
command) live in ``test_chrome_extension_deadline_sweep1030.py``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

BACKGROUND_JS = (
    Path(__file__).parents[3] / "agents" / "sorcar" / "chrome_extension" / "background.js"
)

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")

#: Loads background.js, runs the command named on stdin with a 25 ms
#: deadline while the named chrome API call is held open, runs an
#: open_tab behind it, releases the held call and reports the call that
#: was held and the mutations made when the command was answered (so a
#: case cannot pass without reaching the call it names), every tab or
#: focus mutation the model saw, in order, and the replies.
HARNESS = r"""
const vm = require('vm');
const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const calls = [];
const tabs = new Map([
  [1, { id: 1, windowId: 1, title: 'A', url: 'http://a/', active: true, status: 'complete' }],
]);
let active = 1;
let held = ''; // the chrome call held open, named when the command reaches it
let release = null;
function maybeHold(name, result) {
  if (name === input.hold && release === null) {
    held = name;
    return new Promise((resolve) => { release = () => resolve(result); });
  }
  return Promise.resolve(result);
}
const chrome = {
  runtime: { onStartup: { addListener() {} }, onInstalled: { addListener() {} }, getURL: (p) => p },
  action: { onClicked: { addListener() {} } },
  alarms: { onAlarm: { addListener() {} }, create() {}, clear() {}, async get() {} },
  debugger: { onEvent: { addListener() {} }, onDetach: { addListener() {} } },
  tabs: {
    onRemoved: { addListener() {} },
    onActivated: { addListener() {}, removeListener() {} },
    get: (id) => maybeHold('tabs.get', { ...tabs.get(id) }),
    update(id, props) {
      if (props.active) { active = id; calls.push('activate:' + id); }
      return maybeHold('tabs.update', { ...tabs.get(id) });
    },
    async create(props) {
      const id = tabs.size + 1;
      tabs.set(id, {
        id, windowId: 1, title: '', url: props.url, active: true, status: 'complete',
      });
      active = id;
      calls.push('open:' + id);
      return { ...tabs.get(id) };
    },
    async captureVisibleTab() {
      calls.push('capture:' + active);
      return 'data:image/png;base64,';
    },
  },
  windows: {
    update(windowId) { calls.push('focus:' + windowId); return maybeHold('windows.update', {}); },
  },
  scripting: {
    // The page world: records the script a command runs and answers it.
    async executeScript({ args }) {
      calls.push('script:' + args[0]);
      return [{ result: { ok: true, value: 'ran' } }];
    },
  },
};
const replies = {};
let deadline = null; // the call held and the mutations made when command 1 was answered
const sock = {
  readyState: 1,
  send(text) {
    const reply = JSON.parse(text);
    if (reply.id === 1) deadline = { held, before: [...calls] };
    replies[reply.id] = reply;
  },
};
const context = vm.createContext({
  chrome, WebSocket: { OPEN: 1 }, fetch: () => Promise.reject(new Error('no bridge')),
  setTimeout, clearTimeout, setInterval, clearInterval, console, URL,
});
vm.runInContext(input.source, context, { filename: 'background.js' });
const handleCommand = vm.runInContext('handleCommand', context);
(async () => {
  await handleCommand(sock, {
    id: 1, cmd: input.cmd, args: { tabId: 1 }, timeout_ms: 25,
  });
  await handleCommand(sock, {
    id: 2, cmd: 'open_tab', args: { url: 'http://b/' }, timeout_ms: 1000,
  });
  if (release) release();
  // Past the screenshot's 250 ms paint wait.
  await new Promise((resolve) => setTimeout(resolve, 400));
  console.log(JSON.stringify({ calls, active, replies, deadline }));
  process.exit(0);
})();
"""


#: Loads background.js into a context whose clock and timers are the
#: test's: an open_tab is held open in tabs.create, a close_tab queued
#: behind it with a 10 ms deadline, its deadline timer fired while the
#: clock is still one tick short of the deadline, then the open_tab
#: released. Reports close_tab's reply at that point, every tab mutation
#: that followed, and the final replies.
EARLY_TIMER_HARNESS = r"""
const vm = require('vm');
const source = require('fs').readFileSync(0, 'utf8');
let now = 1000;
const timers = [];
const calls = [];
const replies = {};
let release = null;
const chrome = {
  runtime: { onStartup: { addListener() {} }, onInstalled: { addListener() {} }, getURL: (p) => p },
  action: { onClicked: { addListener() {} } },
  alarms: { onAlarm: { addListener() {} }, create() {}, clear() {}, async get() {} },
  debugger: { onEvent: { addListener() {} }, onDetach: { addListener() {} } },
  tabs: {
    onRemoved: { addListener() {} },
    onActivated: { addListener() {}, removeListener() {} },
    create: () => new Promise((resolve) => { release = () => resolve({ id: 2 }); }),
    async get(id) { return { id, windowId: 1, status: 'complete' }; },
    async remove(id) { calls.push('close:' + id); },
  },
};
const sock = { readyState: 1, send(text) { const r = JSON.parse(text); replies[r.id] = r; } };
const context = vm.createContext({
  chrome, WebSocket: { OPEN: 1 }, fetch: () => Promise.reject(new Error('no bridge')), console,
  URL, Date: { now: () => now },
  setTimeout(fn, delay) { const t = { fn, delay, live: true }; timers.push(t); return t; },
  clearTimeout(t) { if (t) t.live = false; },
  setInterval() {}, clearInterval() {},
});
vm.runInContext(source, context, { filename: 'background.js' });
const handleCommand = vm.runInContext('handleCommand', context);
const settle = async () => { for (let i = 0; i < 30; i++) await Promise.resolve(); };
(async () => {
  const open = handleCommand(sock, { id: 1, cmd: 'open_tab', args: {}, timeout_ms: 100 });
  await settle();
  const close = handleCommand(sock, {
    id: 2, cmd: 'close_tab', args: { tabId: 5 }, timeout_ms: 10,
  });
  await settle();
  now = 1009; // the 10 ms timer fires a tick before Date.now() reaches 1010
  timers.find((t) => t.live && t.delay === 10).fn();
  await close;
  const answered = replies[2];
  release();
  await open;
  await settle();
  console.log(JSON.stringify({ answered, calls, replies }));
})();
"""


# Not covered: a closed socket's server proof completing after its replacement authenticated
# (the ``sock !== ws`` guard in connect()'s hello_ok handler). That handler exists only on a
# socket connect() opened, and the order only with a digest held open: both would be stand-ins.


def test_a_queued_command_answered_by_an_early_timer_never_runs() -> None:
    """Answered "exceeded" by its deadline timer, a queued command stays unrun once its slot frees.

    A timer may fire a fraction of a millisecond before ``Date.now()``
    reaches the deadline (the case ``pastDeadline`` is written for), so
    the context's clock and timers are the test's: the queued ``close_tab``
    was answered with the clock one tick short, and its slot, freed when
    the ``open_tab`` ahead of it completes, must not close the tab.
    """
    completed = subprocess.run(
        ["node", "-e", EARLY_TIMER_HARNESS],
        input=BACKGROUND_JS.read_text(encoding="utf-8"),
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    out = json.loads(completed.stdout)
    assert out["answered"] == {"id": 2, "ok": False, "error": "command exceeded its 0.01s deadline"}
    assert out["replies"]["1"]["ok"] is True
    assert out["calls"] == []


def _run_focus_race(cmd: str, hold: str) -> dict:
    """Run *cmd* with the chrome call *hold* held past its deadline, then an open_tab."""
    payload = {"source": BACKGROUND_JS.read_text(encoding="utf-8"), "cmd": cmd, "hold": hold}
    completed = subprocess.run(
        ["node", "-e", HARNESS], input=json.dumps(payload), capture_output=True, text=True,
        timeout=60, check=True,
    )
    return dict(json.loads(completed.stdout))


@pytest.mark.parametrize(
    ("cmd", "hold", "before"),
    [
        ("screenshot", "tabs.get", []),
        ("screenshot", "windows.update", ["focus:1"]),
        ("screenshot", "tabs.update", ["focus:1", "activate:1"]),
        # Nothing held: the paint wait after the activation alone outlasts the deadline.
        ("screenshot", "", ["focus:1", "activate:1"]),
        ("activate_tab", "tabs.update", ["activate:1"]),
    ],
)
def test_a_timed_out_focus_command_does_not_resume_into_the_next_ones_focus(
    cmd: str, hold: str, before: list[str]
) -> None:
    """Held past its deadline, the command is answered; once released it mutates nothing more.

    A capture is a mutation too: a screenshot resumed after its deadline
    captured the next command's tab (and spent Chrome's capture quota).

    The deadline has to pass where the case says, with the call *hold*
    held open and the mutations *before* made: a command answered
    "exceeded" short of that call would pass the checks below without
    ever resuming from it.
    """
    out = _run_focus_race(cmd, hold)
    assert out["replies"]["1"]["ok"] is False
    assert "exceeded its 0.025s deadline" in out["replies"]["1"]["error"]
    assert out["deadline"] == {"held": hold, "before": before}
    assert out["replies"]["2"]["ok"] is True
    # Nothing after the next command opened its tab: no activation, focus
    # or capture of the old tab.
    assert out["calls"][out["calls"].index("open:2"):] == ["open:2"]
    assert out["active"] == 2
