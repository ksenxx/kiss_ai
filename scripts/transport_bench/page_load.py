# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Loads of the daemon's real page in headless Chromium, timed until the page is usable.

    python page_load.py

The whole page runs: its document, every script and style sheet, its
service worker and its WebSocket.  The driver (:mod:`run_bench`) writes
one JSON command per line on stdin and reads one JSON answer per line:

``{"op": "first", "url": ..., "password": ...}``
    A first load: a new browser context (an empty HTTP cache, no
    service worker, no storage), the page of *url*.  *password* is what
    a page that is not on the daemon's machine signs in with: it is put
    into the page's storage before the page's scripts run, as if the
    user had typed it on an earlier visit.
``{"op": "worker"}``
    Wait until the page's service worker is active (it has cached the
    app shell); the answer says whether there is one.
``{"op": "reload"}``
    Load the page again in the same context: a reload.
``{"op": "close"}``
    Close the context of the last ``first``.
``{"op": "quit"}``

``first`` and ``reload`` answer with the page's own clock, milliseconds
from the start of the navigation (``performance.now()`` of the new
document):

``usable``     the later of ``composer`` and ``history``;
``composer``   the composer accepts input: the page took the daemon's
               ``daemonStatus``, uncovered the app (``setServerLoading``
               in ``main.js``) and has returned to its event loop, so
               that a key press would be handled;
``history``    the Chats list arrived (the first ``history`` frame);
``connected``  the page heard that its WebSocket is authenticated;
``dcl``        ``DOMContentLoaded``;
``response_start`` / ``response_end``  the document's first and last byte;
``requests`` / ``transfer``  the sub-resources of the load and their bytes
               on the wire;
``worker``     whether a service worker controls the page.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright

LAUNCH_ARGS = ["--ignore-certificate-errors"]
"""The daemon's certificate is self-signed; without this Chromium also refuses the page its
service worker."""

LOAD_TIMEOUT_MS = 60_000

PROBE_SCRIPT = """
(() => {
  const load = window.__load = {};
  const mark = name => {
    if (load[name] === undefined) load[name] = performance.now();
  };
  const uncovered = () => {
    const overlay = document.getElementById('kiss-server-loading');
    const app = document.getElementById('app');
    const input = document.getElementById('task-input');
    return !!(overlay && app && input && overlay.style.display === 'none' &&
      app.style.display !== 'none' && !input.disabled);
  };
  // After the task that uncovered the app: the page is back in its event loop.
  const settle = () => {
    if (uncovered()) mark('composer');
    else requestAnimationFrame(settle);
  };
  window.addEventListener('message', event => {
    const data = event.data;
    if (!data || typeof data.type !== 'string') return;
    if (data.type === 'history' && !data.project) mark('history');
    if (data.type === 'daemonStatus' && data.connected) {
      mark('connected');
      setTimeout(settle, 0);
    }
  });
  document.addEventListener('DOMContentLoaded', () => mark('dcl'));
})();
"""

READ_SCRIPT = """
(() => {
  const nav = performance.getEntriesByType('navigation')[0];
  const resources = performance.getEntriesByType('resource');
  const load = window.__load;
  return {
    usable: Math.max(load.composer, load.history), composer: load.composer,
    history: load.history, connected: load.connected, dcl: load.dcl,
    response_start: nav.responseStart, response_end: nav.responseEnd,
    requests: resources.length,
    transfer: resources.reduce((sum, entry) => sum + (entry.transferSize || 0), 0),
    worker: !!(navigator.serviceWorker && navigator.serviceWorker.controller),
  };
})()
"""

WORKER_SCRIPT = """
(async () => {
  if (!navigator.serviceWorker) return false;
  const registration = await Promise.race([
    navigator.serviceWorker.ready,
    new Promise(resolve => setTimeout(() => resolve(null), 20000)),
  ]);
  if (!registration) return false;
  const worker = registration.active;
  if (worker.state !== 'activated') {
    await new Promise(resolve => worker.addEventListener('statechange', () => {
      if (worker.state === 'activated') resolve();
    }));
  }
  return true;
})()
"""


def timings(page: Page) -> dict[str, Any]:
    """Wait until *page* is usable and return the timings of its load."""
    page.wait_for_function(
        "window.__load && window.__load.composer !== undefined"
        " && window.__load.history !== undefined",
        timeout=LOAD_TIMEOUT_MS,
    )
    read: dict[str, Any] = page.evaluate(READ_SCRIPT)
    return read


def first_load(browser: Browser, url: str, password: str) -> tuple[BrowserContext, Page]:
    """Open *url* in a new context of *browser*; return the context and its page."""
    context = browser.new_context(
        ignore_https_errors=True, viewport={"width": 1440, "height": 900},
    )
    page = context.new_page()
    if password:
        stored = json.dumps(password)
        page.add_init_script(
            f"try {{ localStorage.setItem('sorcar-remote-pwd', {stored}); }} catch (_e) {{}}",
        )
    page.add_init_script(PROBE_SCRIPT)
    page.goto(url, wait_until="commit", timeout=LOAD_TIMEOUT_MS)
    return context, page


def main() -> None:
    """Obey the driver's commands until ``quit``."""
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, args=LAUNCH_ARGS)
        context: BrowserContext | None = None
        page: Page | None = None
        for line in sys.stdin:
            req = json.loads(line)
            op = req["op"]
            answer: dict[str, Any] = {"op": op}
            try:
                if op == "quit":
                    break
                if op == "first":
                    context, page = first_load(browser, req["url"], req.get("password", ""))
                    answer.update(timings(page))
                elif op == "close":
                    assert context is not None
                    context.close()
                    context = page = None
                else:
                    assert page is not None
                    if op == "worker":
                        answer["active"] = page.evaluate(WORKER_SCRIPT)
                    else:
                        page.reload(wait_until="commit", timeout=LOAD_TIMEOUT_MS)
                        answer.update(timings(page))
            except Exception as exc:  # the driver reports it and ends the workload
                answer = {"op": "error", "error": f"{op}: {exc}"[:500]}
            print(json.dumps(answer), flush=True)
        browser.close()


if __name__ == "__main__":
    main()
