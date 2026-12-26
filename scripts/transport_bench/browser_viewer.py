# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A real page of the benchmark: headless Chromium running the daemon's ``media/transport.js``.

    python browser_viewer.py <http url of the daemon's page>

Loads the daemon's own page with the scripts up to ``transport.js``
(the rest of the app is left out: its rendering is not the transport),
so the WebSocket, the joining of parts, the parsing and the dispatch of
one ``message`` event per frame are the page's real code, and a
``message`` listener stands for the app.  Obeys the JSON line protocol
of ``page_viewer.mjs`` (``open``, ``send``, ``rr``, ``await``,
``collect``, ``replay``, ``quit``).

The page cannot read CLOCK_MONOTONIC, so an event's latency is taken
from the wall-clock stamp ``bench_sea.py`` puts on it and the page's
``performance.timeOrigin + performance.now()``; a round trip is timed
with ``performance.now()`` alone.  Chromium rounds both to 0.1 ms for
an ordinary page, which moves every latency of a page launch by up to
that much, a third of what a paced stream measures.  The document is
therefore served with the headers that make a page cross-origin
isolated: its clock steps by 5 µs.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from playwright.sync_api import Page, Route, sync_playwright

KEPT_SCRIPTS = ("/panelCopy.js", "/signInCard.js", "/transport.js")
"""The scripts of the page that run: ``transport.js`` and the two it follows."""

ISOLATION = {
    "cross-origin-opener-policy": "same-origin",
    "cross-origin-embedder-policy": "require-corp",
}
"""The headers of a cross-origin isolated page, which gets Chromium's fine clock."""

LAUNCH_ARGS = ["--disable-features=LocalNetworkAccessChecks,LocalNetworkAccessChecksWebSockets"]
"""Chromium takes a document that a route fulfils for one from a public address and would
refuse it a socket to the daemon on loopback, so that check is off."""

PAGE_SCRIPT = """
(() => {
  const wallNs = () => (performance.timeOrigin + performance.now()) * 1e6;
  const waiters = new Set();
  const matches = (msg, match) => {
    for (const key in match) if (msg[key] !== match[key]) return false;
    return true;
  };
  window.addEventListener('message', event => {
    for (const waiter of waiters) waiter(event.data);
  });
  window.__bench = {
    send(cmd) { window.acquireTransport().postMessage(cmd); },
    next(match) {
      return new Promise(resolve => {
        const waiter = msg => {
          if (!matches(msg, match)) return;
          waiters.delete(waiter);
          resolve(msg);
        };
        waiters.add(waiter);
      });
    },
    arm(id, n) {
      const prefix = id + ':';
      const spans = new Array(n);
      const gaps = [];
      let count = 0, ordered = true, first = 0, last = 0;
      this.collected = new Promise(resolve => {
        const waiter = msg => {
          if (msg.type !== 'text_delta' || !msg.text.startsWith(prefix)) return;
          const at = wallNs();
          const fields = msg.text.split(':', 4);
          const stamp = Number(fields[3]);
          if (Number(fields[1]) !== count) ordered = false;
          spans[count] = Math.round(at - stamp);
          if (count === 0) first = stamp;
          else gaps.push(Math.round(at - last));
          last = at;
          count += 1;
          if (count < n) return;
          waiters.delete(waiter);
          resolve({op: 'collect', id, ordered, spans, gaps, total: Math.round(at - first)});
        };
        waiters.add(waiter);
      });
    },
    async rr(cmd, reply, count, match) {
      const spans = [];
      let error = '';
      for (let i = 0; i < count; i++) {
        const got = this.next({type: reply, ...match});
        const started = performance.now();
        this.send(cmd);
        const msg = await got;
        spans.push(Math.round((performance.now() - started) * 1e6));
        if (msg.error) error = String(msg.error);
      }
      return {op: 'rr', spans, error};
    },
    async replay(cmd) {
      const started = performance.now();
      const got = this.next({type: 'task_events', tabId: cmd.tabId});
      this.send(cmd);
      const msg = await got;
      const ns = Math.round((performance.now() - started) * 1e6);
      return {op: 'replay', ns, events: msg.events.length, chars: JSON.stringify(msg).length};
    },
  };
  window.__connected = window.__bench.next({type: 'daemonStatus', connected: true});
})();
"""


def serve_page_only(route: Route) -> None:
    """Let the document and the scripts up to ``transport.js`` load; empty every other request.

    The document gets the headers of ``ISOLATION`` on its way.
    """
    request = route.request
    path = request.url.split("?", 1)[0]
    if request.resource_type == "document":
        response = route.fetch()
        route.fulfill(response=response, headers={**response.headers, **ISOLATION})
    elif path.endswith(KEPT_SCRIPTS):
        route.continue_()
    else:
        route.fulfill(status=200, content_type="application/javascript", body="")


def obey(page: Page, url: str, req: dict[str, Any]) -> dict[str, Any] | None:
    """Carry out one command of the driver; return its answer, if it has one."""
    op = req["op"]
    if op == "open":
        page.goto(url)
        if not page.evaluate("crossOriginIsolated"):
            raise RuntimeError("the page is not cross-origin isolated: its clock steps by 0.1 ms")
        page.evaluate("window.__connected")
        return {"op": "open"}
    if op == "send":
        page.evaluate("cmd => window.__bench.send(cmd)", req["cmd"])
        return None
    if op == "rr":
        trips: dict[str, Any] = page.evaluate(
            "r => window.__bench.rr(r.cmd, r.reply, r.count, r.match)", req,
        )
        return trips
    if op == "await":
        page.evaluate("match => window.__bench.next(match).then(() => null)", req["match"])
        return {"op": "await"}
    if op == "collect":
        page.evaluate("([id, n]) => window.__bench.arm(id, n)", [req["id"], req["n"]])
        print(json.dumps({"op": "armed", "id": req["id"]}), flush=True)
        collected: dict[str, Any] = page.evaluate("window.__bench.collected")
        return collected
    replayed: dict[str, Any] = page.evaluate("cmd => window.__bench.replay(cmd)", req["cmd"])
    return replayed


def main() -> None:
    """Obey the driver's commands until ``quit``."""
    url = sys.argv[1]
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, args=LAUNCH_ARGS)
        page = browser.new_page()
        page.set_default_timeout(900_000)
        page.route("**/*", serve_page_only)
        page.add_init_script(PAGE_SCRIPT)
        for line in sys.stdin:
            req = json.loads(line)
            if req["op"] == "quit":
                break
            answer = obey(page, url, req)
            if answer is not None:
                print(json.dumps(answer), flush=True)
        browser.close()


if __name__ == "__main__":
    main()
