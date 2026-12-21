# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from
#   kiss.tests.server.test_explorer_scm_commands /
#   kiss.tests.webapp.test_workspace_sections are re-exported
#   for pytest by name)
"""The phone's machine drop-down survives the daemon's reply to its own tap.

A tap on the machine's name, in the strip along the bottom of the window,
opens the page's own list of machines (``media/searchSelect.js``: a search
box and an entry for every ``<option>`` of ``#chat-machine``, which is
never shown), and the list asks the daemon for a fresh machine list as it
opens (``onMachineListOpen`` in main.js).  An open list is painted again
when the options change under it, so the reply must leave the ``<option>``
nodes alone when it changes nothing.  After a page refresh the first tap
always goes through this path: that is the "no list of machines after I
refresh the app" report.

Real ``RemoteAccessServer`` + headless Chromium with a phone's viewport,
touch screen and user agent; the tap is Playwright's touch tap.  The test
sees the list open on the tap, with the keyboard in its search box, and
still open after the reply: the same machines, from option nodes that are
untouched, in a list that was painted once.

The drop-down also follows the registry while the page is open, with
nobody touching it: a machine registered behind the daemon is listed, and
one removed is dropped, as soon as the daemon has seen the change.
"""

from __future__ import annotations

import json

from kiss.agents.sorcar import machines as mach
from kiss.tests.conftest import (
    find_free_port,
    goto_retrying_network_change,
    mark_version_seen,
)
from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_content_tab_editing import _dismiss_toasts
from kiss.tests.webapp.test_workspace_sections import (
    browser,  # noqa: F401  (module fixture used by param name)
)

_IPHONE_UA = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Mobile/15E148 "
    "Safari/604.1"
)

# Tags every option node, so a later look can tell a repaint (new nodes)
# from an untouched list, and counts how often the list's entries are
# painted from now on.
_MARK_JS = """() => {
  const sel = document.getElementById('chat-machine');
  Array.from(sel.options).forEach(o => { o.__kept = true; });
  window.__paints = 0;
  new MutationObserver(() => { window.__paints += 1; }).observe(
    document.getElementById('chat-machine-list'), {childList: true});
  return Array.from(sel.options).map(o => [o.value, o.textContent]);
}"""
_STATE_JS = """() => {
  const sel = document.getElementById('chat-machine');
  const button = sel.parentNode.querySelector('.strip-select-btn');
  const list = sel.parentNode.querySelector('.search-select');
  return {
    kept: Array.from(sel.options).every(o => o.__kept === true),
    options: Array.from(sel.options).map(o => [o.value, o.textContent]),
    entries: Array.from(list.querySelectorAll('.search-select-item'), e => e.textContent),
    paints: window.__paints,
    focused: document.activeElement === list.querySelector('.search-select-search'),
    open: !list.hidden && button.getAttribute('aria-expanded') === 'true',
    visible: list.getClientRects().length > 0,
    phone: document.body.classList.contains('remote-mobile') &&
      !document.body.classList.contains('remote-desktop'),
  };
}"""


def _open_phone_page(browser, harness):
    """The remote page as an iPhone shows it; returns ``(context, page,
    sent, received)`` where the lists hold the page's WebSocket frames."""
    context = browser.new_context(
        ignore_https_errors=True, viewport={"width": 390, "height": 844},
        is_mobile=True, has_touch=True, user_agent=_IPHONE_UA,
    )
    mark_version_seen(context)
    page = context.new_page()
    sent: list[dict] = []
    received: list[dict] = []

    def _record(frames, payload) -> None:
        try:
            frames.append(json.loads(payload))
        except Exception:
            pass

    def _on_ws(ws) -> None:
        ws.on("framesent", lambda payload: _record(sent, payload))
        ws.on("framereceived", lambda payload: _record(received, payload))

    page.on("websocket", _on_ws)
    goto_retrying_network_change(page, harness.base_url + "/")
    return context, page, sent, received


def _count(frames, kind: str) -> int:
    return len([f for f in frames if f.get("type") == kind])


def _wait_for_count(page, frames, kind: str, above: int) -> None:
    for _ in range(80):
        if _count(frames, kind) > above:
            return
        page.wait_for_timeout(250)
    raise AssertionError(f"no new {kind} frame")


def _wait_for_boot(page, received) -> None:
    """The page is up and the boot's machine list has been painted."""
    page.wait_for_selector("#task-input", state="visible", timeout=30000)
    _wait_for_count(page, received, "machines", 0)
    page.wait_for_function(
        "document.getElementById('chat-machine').options.length > 0",
        timeout=15000,
    )


def test_a_tap_after_a_refresh_keeps_the_list_s_entries(browser, harness):
    context, page, sent, received = _open_phone_page(browser, harness)
    try:
        _wait_for_boot(page, received)
        page.reload()
        sent.clear()
        received.clear()
        _wait_for_boot(page, received)
        _dismiss_toasts(page)
        before = page.evaluate(_MARK_JS)
        assert not page.evaluate(_STATE_JS)["open"], "closed before the tap"
        asked = _count(sent, "getMachines")
        answered = _count(received, "machines")
        page.tap("#chat-machine-wrap .strip-select-btn")
        _wait_for_count(page, sent, "getMachines", asked)
        opened = page.evaluate(_STATE_JS)
        assert opened["phone"], "the phone layout is on"
        assert opened["focused"], "the tap put the keyboard in the list's search box"
        assert opened["open"], "the tap opened the list"
        _wait_for_count(page, received, "machines", answered)
        page.wait_for_timeout(300)
        state = page.evaluate(_STATE_JS)
        assert state["open"], "the list is still open after the reply"
        assert state["visible"] and state["focused"]
        assert state["options"] == before
        assert state["entries"] == [text for _value, text in before]
        assert state["kept"], "the daemon's reply replaced the option nodes"
        assert state["paints"] == 1, "the daemon's reply painted the open list again"
        # A phone has no Escape key: a tap away from the list closes it.
        page.tap("#output", position={"x": 20, "y": 20})
        page.wait_for_function(
            "document.querySelector('#chat-machine-wrap .search-select').hidden",
            timeout=5000,
        )
        assert not page.evaluate(_STATE_JS)["open"]
    finally:
        context.close()


_LISTS_JS = """text => Array.from(
  document.getElementById('chat-machine').options).some(o => o.textContent === text)"""
_HAS_JS = """name => Array.from(
  document.getElementById('chat-machine').options).some(o => o.value === name)"""


def test_the_drop_down_follows_the_registry_at_once(browser, harness):
    """A machine added and removed while the page is open is listed and dropped untouched.

    The registry is written behind the daemon, as a ``/machine add``
    task or the CLI writes it.  The machine does not answer: it is
    listed all the same, and marked so once its ping has failed.
    Nothing opens the drop-down and nothing reloads the page: the
    list follows what the daemon pushes, well inside the 30 seconds of
    the page's own poll.
    """
    mach.save_machines([])
    context = browser.new_context(ignore_https_errors=True)
    mark_version_seen(context)
    page = context.new_page()
    try:
        goto_retrying_network_change(page, harness.base_url + "/")
        page.wait_for_selector("#task-input", state="visible", timeout=30000)
        page.wait_for_function(
            "document.getElementById('chat-machine').options.length > 0", timeout=15000,
        )
        assert not page.evaluate(_HAS_JS, "silent")
        silent = mach.Machine("silent", url=f"https://127.0.0.1:{find_free_port()}")
        mach.save_machines([silent])
        page.wait_for_function(_HAS_JS, arg="silent", timeout=5000)
        page.wait_for_function(_LISTS_JS, arg="silent (not reachable)", timeout=20000)
        mach.save_machines([])
        page.wait_for_function(f"name => !({_HAS_JS})(name)", arg="silent", timeout=5000)
    finally:
        mach.save_machines([])
        context.close()
