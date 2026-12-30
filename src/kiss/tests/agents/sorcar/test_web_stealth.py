# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: the browser tool looks and behaves like a person's Chrome.

Bot-protection vendors blocked 95 hosts in the task history.  These tests
drive a REAL Chromium (no mocks) against local HTTP servers and check the
properties :mod:`kiss.agents.sorcar.web_stealth` provides:

1. Engine: Patchright drives the browser; the bundled Chromium (or Chrome)
   channel is chosen; on Linux the "no window" default is a headed
   Chromium on a process-wide Xvfb display, and the display is shared,
   restartable and torn down cleanly.
2. Fingerprint: no ``HeadlessChrome`` token, ``navigator.webdriver`` off,
   real window geometry, no emulated timezone / scale factor.
3. Human input: a click arrives after a curved pointer path and a held
   button; typing has an uneven cadence; scrolling wheels in uneven
   notches.  Elements without a box or with an unhittable point still
   get clicked (plain-click fallbacks).
4. Challenge pages: a Cloudflare-style ``cf-mitigated: challenge``
   interstitial that clears is waited out and the real page returned; one
   that stays is reported with a ``Note:``; Turnstile's checkbox is
   ticked; HUMAN / PerimeterX's press-and-hold bar is held for seconds
   (twice for the two-step variant), on its button when the widget's
   frame is wider than the button (fiverr), and a page without the bar is
   reported; an Anubis proof-of-work page gets its longer wait; a Google
   "unusual traffic" page is answered by re-running the query on Bing;
   AWS WAF's blank token challenge (known by its script alone) is waited
   out and its CAPTCHA puzzle is reported without pressing "Begin".

Unreachable without doubles (documented, not mocked): the ``chrome``
channel branch of ``chrome_channel`` (needs Google Chrome installed), the
``playwright`` fallback import (needs Patchright uninstalled), the
non-Linux branches of ``virtual_display`` and ``external_app_guard``, an
Xvfb that starts but never reports its display (15 s timeout),
descriptor exhaustion at the selector
of ``_read_display_number`` (``Popen`` has just released more descriptors
than it takes, so only another thread can cause it), and ``_glide_onto`` returning
``None`` for an element without a rendered box — ``scroll_into_view_if_needed``
already waits for visibility, so that guard only fires when the element
is removed between that call and ``bounding_box()``.
"""

from __future__ import annotations

import functools
import gc
import importlib.util
import json
import logging
import os
import re
import select
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import FrameType
from urllib.parse import parse_qs, quote, urlparse
from zoneinfo import ZoneInfo

import psutil
import pytest

from kiss.agents.sorcar import http_deadline, web_stealth, web_use_tool
from kiss.agents.sorcar.web_use_tool import WebUseTool
from kiss.core.config import kiss_home
from kiss.core.locked import locked_call
from kiss.core.processes import WORKSPACE_ENV_VAR, exited_unreaped
from kiss.core.tool_interrupt import (
    ToolCallInterrupted,
    inject_async_exception,
    raise_if_interrupted,
)
from kiss.server.browser_tab import BrowserTabService
from kiss.tests.agents.sorcar.test_web_devtools_tools import _find_id
from kiss.tests.agents.sorcar.test_web_use_sweep1030 import _UserChrome
from kiss.tests.agents.sorcar.test_webuse_unresponsive_page_timeout import _stop_in
from kiss.tests.conftest import source_pinned_env, wait_for
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.pause import Pause, any_call
from kiss.tests.server.test_audit1020_c12_sigterm_failsafe import kill_pinned, pinned_alive
from kiss.tests.test_standalone_app_hangs import _trickle

_REPO_ROOT = Path(__file__).resolve().parents[5]

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("Xvfb") is None,
    reason="virtual display tests need Linux with Xvfb",
)
# ``resource`` (rlimits) does not exist on Windows; the module is Linux-only
# anyway, so skip at import instead of failing collection there.
resource = pytest.importorskip("resource")

_EVENTS_PAGE = """<!doctype html><html><head><title>events</title></head>
<body style="margin:0">
<div style="height:1400px"></div>
<button id="target" style="width:180px;height:50px">Press me</button>
<input id="box" aria-label="Name">
<script>
window.ev = {moves: [], down: 0, up: 0, keys: [], wheels: [], clicked: 0};
document.addEventListener('mousemove', e => ev.moves.push([e.clientX, e.clientY]));
document.addEventListener('mousedown', e => ev.down = performance.now());
document.addEventListener('mouseup', e => ev.up = performance.now());
document.addEventListener('wheel', e => ev.wheels.push(e.deltaY));
document.getElementById('target').addEventListener('click', () => {
  ev.clicked++; document.getElementById('target').textContent = 'Pressed';
});
document.getElementById('box').addEventListener('keydown', e => ev.keys.push(performance.now()));
</script></body></html>"""


# HUMAN / PerimeterX's block page as walmart.com/blocked shows it: the
# heading and sentence the detector keys on, and the ``#px-captcha``
# element whose iframe holds the "Press & Hold" bar.  The bar counts a
# hold of at least 5 s (the real bar fills over several seconds and then
# says "completed, please wait" while still held, as this one does) and
# the page loads the content once ``NEED`` holds were counted, carrying
# the last hold's length and the pointer moves seen while held.
# ``WIDTH`` x ``HEIGHT`` is the element's size (the real bar is about
# 300 x 100).
_PRESS_HOLD_PAGE = """<!doctype html><html><head><title>Robot or human?</title></head>
<body style="margin:0;padding:40px;font:16px sans-serif">
<h1>Robot or human?</h1>
<p>Activate and hold the button to confirm that you\u2019re human.</p>
<div id="px-captcha" style="width:WIDTHpx;height:HEIGHTpx"><iframe
 style="width:100%;height:100%;border:0" srcdoc="<body style='margin:0'>
<div id=b style='width:100%;height:100px;background:#ddd;user-select:none'>Press &amp; Hold</div>
<script>
let down = 0, moves = 0, holds = 0, timer = 0;
const b = document.getElementById('b');
b.addEventListener('mousedown', () => {
  down = performance.now(); moves = 0;
  timer = setTimeout(() => { b.textContent = 'Human Challenge completed, please wait'; }, 5000);
});
b.addEventListener('mousemove', () => { if (down) moves++; });
b.addEventListener('mouseup', () => {
  const ms = performance.now() - down; down = 0;
  clearTimeout(timer); b.textContent = 'Press &amp; Hold';
  if (ms >= 5000) { holds++; parent.postMessage({holds, ms, moves}, '*'); }
});
</script></body>"></iframe></div>
<script>
addEventListener('message', e => {
  if (e.data.holds >= NEED)
    location.href = '/press-hold-done?ms=' + Math.round(e.data.ms) + '&moves=' + e.data.moves;
});
</script></body></html>"""


# fiverr.com's "It needs a human touch" page as served on 30 Oct 2026:
# ``#px-captcha`` is a block as wide as the column; its closed shadow root
# holds three ``display:none`` copies of the widget iframe (HUMAN's
# honeypots) and then the visible one, as wide as the element, whose
# "Press & Hold" button is 200 px at its left edge, so no part of it lies
# in the middle 35-65 % of the 900 px element.  Ahead of the button the
# frame carries an off-frame decoy with the same role and name.  The page
# loads the content after ``NEED`` holds of 5 s or more on the button,
# which says "completed, please wait" from then on while held;
# ``SHOWN`` 0 keeps every copy hidden (the widget still rendering), and
# ``HIDE`` is the style that hides a copy (``visibility:hidden`` copies
# keep their layout boxes, above the visible one).
_WIDE_PRESS_HOLD_PAGE = """<!doctype html><html><head><title>It needs a human touch</title></head>
<body style="margin:0;padding:40px;font:16px sans-serif">
<h1>It needs a human touch</h1>
<p>Complete the task and we\u2019ll get you right back into Fiverr.</p>
<div id="px-captcha" style="display:block;width:900px;min-height:102px"></div>
<script>
const root = document.getElementById('px-captcha').attachShadow({mode: 'closed'});
const bar = "<body style='margin:0'><div role=button aria-label='Press &amp; Hold'"
  + " style='position:absolute;left:-400px;top:0;width:200px;height:100px'>Press</div>"
  + "<div id=b role=button aria-label='Press &amp; Hold' style='width:200px;height:100px;"
  + "background:#ddd;user-select:none'>Press &amp; Hold</div></body>";
let holds = 0;
for (let i = 0; i < 4; i++) {
  const f = document.createElement('iframe');
  f.title = 'Human verification challenge';
  f.style.cssText = 'width:100%;height:102px;border:0;display:block;'
    + (i === 3 && SHOWN ? '' : 'HIDE');
  f.addEventListener('load', () => {
    const b = f.contentDocument.getElementById('b');
    let down = 0, moves = 0, timer = 0;
    b.addEventListener('mousedown', () => {
      down = performance.now(); moves = 0;
      timer = setTimeout(() => { b.textContent = 'Human Challenge completed, please wait'; }, 5000);
    });
    b.addEventListener('mousemove', () => { if (down) moves++; });
    b.addEventListener('mouseup', () => {
      if (!down) return;
      const ms = performance.now() - down;
      down = 0;
      clearTimeout(timer);
      b.textContent = 'Press & Hold';
      if (ms >= 5000 && ++holds >= NEED)
        location.href = '/press-hold-done?ms=' + Math.round(ms) + '&moves=' + moves;
    });
  });
  f.srcdoc = bar;
  root.appendChild(f);
}
</script></body></html>"""


# walmart.com/blocked as served on 22 Nov 2026, HUMAN's "Enhanced
# Accessibility Mode": the visible frame (288 x 102, after two hidden
# copies in the closed shadow root) holds a round 40 px "Accessible
# challenge" button first and the 238 px "Press & Hold" bar right of it.
# The bar fills in ``FILL`` ms while held and only then says "HUMAN
# CHALLENGE COMPLETED, PLEASE WAIT" (never with ``QUIET`` 1); let go
# earlier, the hold does not count.  A press on the icon switches the
# widget to its accessible flow ("PLEASE WAIT"), in which holds do not
# count either.  The page loads the content after ``NEED`` full holds,
# carrying the last hold's length; ``window.px`` records every release
# as ``[ms, full]`` and the presses of the icon, and every press of the
# bar is told to the server (``/px-pressed`` with the page's query).
_ACCESSIBLE_PRESS_HOLD_PAGE = """<!doctype html><html><head><title>Robot or human?</title></head>
<body style="margin:0;padding:40px;font:16px sans-serif">
<h1>Robot or human?</h1>
<p>Activate and hold the button to confirm that you\u2019re human. Thank You!</p>
<div id="px-captcha" style="display:block;width:288px;height:102px"></div>
<script>
window.px = {released: [], icon: 0};
const root = document.getElementById('px-captcha').attachShadow({mode: 'closed'});
const widget = "<body style='margin:0'><div style='display:flex;align-items:center;height:102px'>"
  + "<a id=icon role=button tabindex=0 aria-label='Accessible challenge' style='display:block;"
  + "flex:none;width:40px;height:40px;border-radius:20px;background:#424257;margin:0 8px 0 1px'>"
  + "</a><div id=b role=button tabindex=0 aria-label='Press &amp; Hold Human Challenge'"
  + " style='flex:none;width:238px;height:100px;background:#ddd;user-select:none'>"
  + "<p id=t>PRESS &amp; HOLD</p></div></div></body>";
let holds = 0;
for (let i = 0; i < 3; i++) {
  const f = document.createElement('iframe');
  f.title = 'Human verification challenge';
  f.style.cssText = 'width:100%;height:102px;border:0;display:' + (i === 2 ? 'block' : 'none');
  f.addEventListener('load', () => {
    const doc = f.contentDocument, b = doc.getElementById('b'), t = doc.getElementById('t');
    let down = 0, full = false, timer = 0;
    doc.getElementById('icon').addEventListener('mousedown', () => {
      window.px.icon++;
      t.textContent = 'PLEASE WAIT';
    });
    b.addEventListener('mousedown', () => {
      down = performance.now(); full = false;
      fetch('/px-pressed' + location.search);
      timer = setTimeout(() => {
        full = true;
        if (!QUIET && !window.px.icon) t.textContent = 'HUMAN CHALLENGE COMPLETED, PLEASE WAIT';
      }, FILL);
    });
    b.addEventListener('mouseup', () => {
      if (!down) return;
      const ms = Math.round(performance.now() - down);
      down = 0;
      clearTimeout(timer);
      window.px.released.push([ms, full]);
      if (window.px.icon) return;
      t.textContent = 'PRESS & HOLD';
      if (full && ++holds >= NEED) location.href = '/press-hold-done?ms=' + ms;
    });
  });
  f.srcdoc = widget;
  root.appendChild(f);
}
</script></body></html>"""


# The front page of a site behind HUMAN.  Its script rates the visitor two
# seconds after the page loaded (the ``_px3`` cookie) -- badly when the
# browser still carries what the check page left in its storage.
_FRONT_PAGE = """<!doctype html><html><head><title>Shop</title></head>
<body><h1>Everything store</h1>
<script>
setTimeout(() => {
  const remembered = localStorage.getItem('PXtest_px_hvd') || sessionStorage.getItem('pxsid');
  document.cookie = '_px3=' + (remembered ? 'bad' : 'ok') + '; path=/';
}, 2000);
</script></body></html>"""

# What walmart.com's check page leaves in the browser (22 Nov 2026):
# HUMAN's cookies and storage keys -- next to the site's own, a login and
# a cart here.  Appended to the check page ``/shop/blocked`` serves.
_SHOP_MARKS = """<script>
localStorage.setItem('PXtest_px_hvd', '1');
localStorage.setItem('PXtest_px_fp', 'f');
sessionStorage.setItem('pxsid', 's');
sessionStorage.setItem('_px_acp', 'a');
document.cookie = '_px3=bad; path=/';
document.cookie = '_pxvid=v1; path=/';
document.cookie = 'pxcts=c1; path=/';
localStorage.setItem('cart', '3 items');
sessionStorage.setItem('tab', 'offers');
document.cookie = 'login=user42; path=/';
</script></body></html>"""

# A sign-in page that hands its visitor to a desktop app, as Slack's does
# once the visitor is signed in: on load it opens ``slack://``.  Its
# button counts the clicks it gets.
_APP_LINK_PAGE = """<title>app link</title><body>
<button onclick="this.textContent = 'Clicked ' + ++clicks">Clicked 0</button>
<script>
let clicks = 0;
addEventListener('load', () => { location.href = 'slack://T123/magic-login/abc'; });
</script></body>"""


# A button that counts its clicks, under a cover (``_human_click_falls_back``).
_COVERED_PAGE = """<!doctype html><title>Covered</title>
<button id=b style='width:300px;height:60px'
 onclick="this.textContent = 'done ' + (this.clicks = (this.clicks || 0) + 1)">covered</button>
<div id=o style='position:absolute;left:0;top:0;width:400px;height:100px'></div>"""
# Run *release* once the server's ``/gate`` answers, and note what the answer
# was ("open" or "rescue") in ``window.released``.
_ON_GATE = (
    "() => { window.released = null;"
    " fetch('/gate').then((answer) => answer.text()).then((how) => {"
    " window.released = how; (%s)(); }); }"
)
# A document of a chain of navigations, ``/chain/N``.  It tells the server that
# it is the page now (``/here?at=/chain/N``) and, while N > 0, moves on to
# ``/chain/N-1`` once the gate of its own opens (``/gate?at=/chain/N``).
_CHAIN_PAGE = """<title>inert</title><body>a page<script>
const hops = Number(location.pathname.split('/').pop());
fetch('/here?at=' + location.pathname);
if (hops > 0) {
  fetch('/gate?at=' + location.pathname).then((answer) => answer.text()).then((how) => {
    if (how === 'open') location.replace('/chain/' + (hops - 1));
  });
}
</script></body>"""
# The gates of the probe server's ``/gate``, one per request path (query included).
_GATES: dict[str, threading.Event] = {}


def _gate(path: str = "/gate") -> threading.Event:
    """The gate a test opens to have the probe server answer its request for *path*."""
    return _GATES.setdefault(path, threading.Event())


class _Counts:
    """What the probe server was asked for since the counts were started afresh.

    The server answers requests on concurrent threads while a test reads
    the counts: every count and every read holds the lock.  Counts start
    afresh with a new object (``_Handler.counts = _Counts()``), which a
    request picks once: one that an earlier test left unanswered goes on
    counting in the object it began with.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: dict[str, int] = {}
        self._challenges: dict[str, int] = {}

    def hit(self, path: str) -> None:
        """Count one more request for *path* (with its query)."""
        with self._lock:
            self._hits[path] = self._hits.get(path, 0) + 1

    def challenge(self, key: str) -> int:
        """Count one more request for the challenge *key* and return how many that makes."""
        with self._lock:
            self._challenges[key] = self._challenges.get(key, 0) + 1
            return self._challenges[key]

    def hits(self, path: str) -> int:
        """How often *path* (with its query) was asked for."""
        with self._lock:
            return self._hits.get(path, 0)

    def challenges(self, key: str) -> int:
        """How often the challenge *key* was asked for."""
        with self._lock:
            return self._challenges.get(key, 0)


# Cloudflare's block page as medium.com and justia.com served it on 24 Dec
# 2026 (HTTP 403, markup trimmed).  SCRIPT stands for the script Cloudflare
# injects into it (Precursor), which is given a clearance cookie.
_CF_BLOCK_PAGE = """<!DOCTYPE html><html lang="en-US"><head>
<title>Attention Required! | Cloudflare</title></head><body><div id="cf-wrapper">
<div class="cf-alert cf-alert-error cf-cookie-error" id="cookie-alert"
 data-translate="enable_cookies" style="display:none">Please enable cookies.</div>
<div id="cf-error-details" class="cf-error-details-wrapper">
<h1 data-translate="block_headline">Sorry, you have been blocked</h1>
<h2 class="cf-subheadline"><span data-translate="unable_to_access">You are unable to
 access</span> medium.com</h2>
<h2 data-translate="blocked_why_headline">Why have I been blocked?</h2>
<p data-translate="blocked_why_detail">This website is using a security service to protect
 itself from online attacks. The action you just performed triggered the security
 solution.</p>
<p>Cloudflare Ray ID: <strong>a6ecba17481213f1</strong></p></div></div>SCRIPT</body></html>"""
# Google's results for a search on that page's wording, as they read on 24
# Dec 2026 (markup trimmed): the headline is quoted, below the page's own text.
_CF_BLOCK_QUOTED_PAGE = """<!DOCTYPE html><html lang="en"><head>
<title>Cloudflare "Sorry, you have been blocked" WAF default block page - Google Search</title>
</head><body><a href="#main">Skip to main content</a> <a href="/help">Accessibility help</a>
<div id="main"><h1>Search Results</h1><p>No results found for Cloudflare "Sorry, you have
 been blocked" WAF default block page.</p></div></body></html>"""
# What ``/cf-block/<flow>/<id>`` answers a browser that holds the clearance
# ``s<N>`` (none: N = 0), by flow: ``block`` is the block page whose script
# is given the next clearance 1.5 s later, ``stay`` the block page without
# a script, ``tick`` the managed challenge, whose box is given the next
# clearance once ticked and posts a form to the page's address, as
# Cloudflare's does, ``content`` the page asked for (405 to that form).
_CF_FLOWS = {
    # netflixtechblog.com: a blog that signs its visitor in at medium.com.
    "blog": ["block", "tick", "block", "tick", "block", "content"],
    # justia.com: the first page's clearance changes nothing.
    "final": ["block", "stay"],
    # medicalcollegekolkata.in: no script, no clearance.
    "bare": ["stay"],
    # A page that is given a new clearance every time and never lets in.
    "endless": ["block"] * 3,
    # ... and one that sets a challenge every time besides.
    "loop": ["block", "tick"] * 7,
}
# netcup.com's bot check of 28 Dec 2026: Anubis' proof-of-work page in its
# unbranded build (HTTP 403), under the site's own title and wording, with
# Anubis' solver script at the site's address.  The module does not run
# here (the server answers every path as HTML); the page reloads by itself.
_BRANDED_ANUBIS_PAGE = (
    "<title>Verifying that you're not a bot...</title>"
    "<script id='anubis-main' defer type='module' "
    "src='/.within.website/x/cmd/anubis/static/js/main.mjs?cacheBuster=v1.27.0'></script>"
    "<body><h1>Verifying that you're not a bot...</h1><p>Loading...</p>"
    "<footer>This site is protected by Anexia Cloud Solutions.</footer>"
    "<script>setTimeout(() => location.reload(), 1500)</script></body>"
)
# DuckDuckGo's picture puzzle, as html.duckduckgo.com answered on 29 Dec 2026.
_DDG_PUZZLE_PAGE = (
    "<title>DuckDuckGo</title><body><a href='/html/'>DuckDuckGo</a>"
    "<form id='challenge-form' action='/anomaly.js' method='post'>"
    "<div>Unfortunately, bots use DuckDuckGo too.</div><div>Please complete the following "
    "challenge to confirm this search was made by a human.</div>"
    "<div>Select all squares containing a duck:</div><button>Submit</button></form></body>"
)


class _Handler(BaseHTTPRequestHandler):
    """Serve the probe pages.

    ``/events`` records input events in ``window.ev``; ``/challenge``
    answers the first *N* requests per path with a Cloudflare-style
    interstitial (``cf-mitigated: challenge`` header, "Just a moment..."
    title, a script reloading after 1 s) and content afterwards;
    ``/blocked`` never clears; ``/press-hold?need=N&w=W&h=H`` is a
    press-and-hold page cleared by *N* holds of its *W* x *H* bar and
    ``/press-hold-bare`` the same page without the bar;
    ``/press-hold-wide?need=N&shown=S&hide=H`` is fiverr's layout of the
    widget (a narrow button in a wide frame among copies hidden with the
    style *H*, ``display:none`` unless given);
    ``/press-hold-accessible?need=N&fill=MS&quiet=Q`` is walmart's (an
    "Accessible challenge" icon ahead of a bar that is full after *MS* ms
    and, unless *Q* is 1, says so); ``/`` is the site's front page (see
    ``front``); ``/shop/item?lucky=N`` is a product page as walmart.com
    serves it -- only to a visitor HUMAN rated on the front page
    (``_px3=ok``) and does not remember as checked (the ``_pxhd`` cookie
    it sets, HttpOnly), and with *N* only from the *N*-th such request on
    -- redirecting everybody else to ``/shop/blocked``, a check page on
    which no hold counts and which leaves HUMAN's marks in the browser;
    ``/tz?zone=Z|json=Z&status=S`` is a service telling the timezone of
    the caller's address (bare or as JSON, an error page without either);
    ``/anubis``
    answers the first request per query with an Anubis page that reloads
    after 16 s (more than the ordinary 12 s wait) and ``/anubis-branded``
    with netcup.com's (:data:`_BRANDED_ANUBIS_PAGE`), which reloads after
    1.5 s; ``/ddg-puzzle`` is DuckDuckGo's picture puzzle; ``/sorry/index`` is
    Google's "unusual traffic" page; ``/aws-challenge`` answers the first
    request per query with AWS WAF's blank token interstitial (HTTP 202,
    empty title, no text, the ``*.awswaf.com`` challenge script -- which
    the test's route makes reload the page after 1.5 s) and content
    afterwards; ``/aws-captcha`` is AWS WAF's puzzle page (HTTP 405, title
    "Human Verification", the "Begin" button counting its clicks in
    ``window.begins``) and ``/aws-challenge-captcha`` the token
    interstitial first and the puzzle afterwards, as a fresh profile gets
    them; ``/malformed-script`` is content with a script ``src`` that is
    not a URL; ``/headers`` echoes the request's ``User-Agent`` and
    ``Sec-CH-UA`` headers as JSON; ``/reddit-block`` and
    ``/reddit-old-block`` are Reddit's two network-policy pages (HTTP
    403); ``/so-nocaptcha?pass=1|0`` is Stack Overflow's "Human
    verification" page with reCAPTCHA's two frames (served by the test's
    route on www.google.com), whose tick either submits the page to
    ``/so-nocaptcha-done`` or opens the puzzle, and with ``back=N`` leads
    back to the page that led there on all but the *N*-th request;
    ``/links?to=P`` is a page with a link to *P* and a search form
    submitting to *P*; ``/chain/N`` is a document that navigates to
    ``/chain/N-1`` when a test opens its gate (:data:`_CHAIN_PAGE`).
    ``/turnstile?post=1`` submits its form by POST
    once ticked, as Cloudflare's challenge does, and a POST to
    ``/turnstile-slow`` answers the content after 11.5 s, as
    worldwide.espacenet.com's origin did on 19 Dec 2026.
    ``/cf-block/<flow>/<id>`` is a site behind Cloudflare's block page
    (:data:`_CF_FLOWS`), answering by the ``cf_clearance`` cookie the
    browser holds for that path, which ``/cf-clearance/<flow>/<id>?s=N``
    sets; ``/cf-block-quoted`` is a search engine's results page that
    quotes the block page's headline.
    """

    # What the server was asked for since the counts were last started afresh.
    counts = _Counts()
    # Seconds an accepted connection may stall (an idle preconnect, a short
    # POST body) before its handler gives up and closes it.
    timeout = 30
    # What ``/`` is: ``"checked"``, HUMAN's check too (a site that checks
    # every page of a visitor it rates badly); ``"rates"``, a page whose
    # script rates the visitor (:data:`_FRONT_PAGE`); ``"down"``, no answer.
    front = "checked"

    def do_GET(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        """Answer the request according to its path."""
        path = urlparse(self.path).path
        counts = self.counts  # the request counts in one generation, whatever starts meanwhile
        counts.hit(self.path)
        headers = {}
        status = 200
        if path == "/events":
            body = _EVENTS_PAGE
        elif path == "/covered":
            body = _COVERED_PAGE
        elif path == "/gate":
            # Answered once a test opens the request's gate; the rescue keeps a test
            # whose gate never opens from waiting on its page for good.
            body = "open" if _gate(self.path).wait(25) else "rescue"
        elif path.startswith("/chain/"):
            body = _CHAIN_PAGE
        elif path.startswith("/challenge"):
            n = counts.challenge(path)
            if n <= 2:
                headers["cf-mitigated"] = "challenge"
                body = (
                    "<title>Just a moment...</title><body>Performing security "
                    "verification<script>setTimeout(()=>location.reload(),1000)</script></body>"
                )
            else:
                body = "<title>Real content</title><body><h1>Welcome</h1></body>"
        elif path == "/blocked":
            headers["cf-mitigated"] = "challenge"
            body = "<title>Just a moment...</title><body>Verifying you are human.</body>"
        elif path == "/press-hold":
            query = parse_qs(urlparse(self.path).query)
            body = (
                _PRESS_HOLD_PAGE.replace("NEED", query.get("need", ["1"])[0])
                .replace("WIDTH", query.get("w", ["300"])[0])
                .replace("HEIGHT", query.get("h", ["100"])[0])
            )
        elif path == "/press-hold-bare":
            body = _PRESS_HOLD_PAGE.split('<div id="px-captcha"')[0] + "</body></html>"
        elif path == "/press-hold-wide":
            query = parse_qs(urlparse(self.path).query)
            body = (
                _WIDE_PRESS_HOLD_PAGE.replace("NEED", query.get("need", ["1"])[0])
                .replace("SHOWN", query.get("shown", ["1"])[0])
                .replace("HIDE", query.get("hide", ["display:none"])[0])
            )
        elif path == "/press-hold-accessible":
            query = parse_qs(urlparse(self.path).query)
            body = (
                _ACCESSIBLE_PRESS_HOLD_PAGE.replace("NEED", query.get("need", ["1"])[0])
                .replace("FILL", query.get("fill", ["5000"])[0])
                .replace("QUIET", query.get("quiet", ["0"])[0])
            )
        elif path == "/press-hold-done":
            body = "<title>Real content</title><body><h1>Welcome</h1></body>"
        elif path == "/":
            if self.front == "down":
                self.close_connection = True
                return
            bare = _PRESS_HOLD_PAGE.split('<div id="px-captcha"')[0] + "</body></html>"
            body = _FRONT_PAGE if self.front == "rates" else bare
        elif path == "/shop/item":
            asked = urlparse(self.path).query
            cookies = self.headers.get("Cookie", "")
            rated = "_px3=ok" in cookies and "_pxhd=" not in cookies
            if rated:
                # HUMAN's rating has a random part: the first are unlucky.
                key = f"rated {self.path}"
                n = counts.challenge(key)
                rated = n >= int(parse_qs(asked).get("lucky", ["1"])[0])
            if rated:
                body = "<title>Real content</title><body><h1>Welcome</h1></body>"
            else:
                status = 307
                headers["Location"] = f"/shop/blocked?{asked}"
                headers["Set-Cookie"] = "_pxhd=remembered; Path=/; HttpOnly"
                body = ""
        elif path == "/shop/blocked":
            body = (
                _ACCESSIBLE_PRESS_HOLD_PAGE.replace("NEED", "99")
                .replace("FILL", "5000")
                .replace("QUIET", "0")
                .replace("</body></html>", _SHOP_MARKS)
            )
        elif path == "/tz":
            query = parse_qs(urlparse(self.path).query)
            status = int(query.get("status", ["200"])[0])
            if "json" in query:
                body = json.dumps({"ip": "203.0.113.7", "timezone": query["json"][0]})
            else:
                body = query.get("zone", ["<html>Too many requests</html>"])[0] + "\n"
        elif path == "/anubis":
            n = counts.challenge(self.path)
            if n == 1:
                body = (
                    "<title>Making sure you're not a bot!</title><body>Calculating..."
                    "<script>setTimeout(()=>location.reload(),16000)</script></body>"
                )
            else:
                body = "<title>Real content</title><body><h1>Welcome</h1></body>"
        elif path == "/anubis-branded":
            n = counts.challenge(self.path)
            if n == 1:
                status = 403
                body = _BRANDED_ANUBIS_PAGE
            else:
                body = "<title>Real content</title><body><h1>Welcome</h1></body>"
        elif path == "/ddg-puzzle":
            body = _DDG_PUZZLE_PAGE
        elif path == "/turnstile":
            # Cloudflare's interactive managed challenge: the widget iframe
            # (served by the test's route on challenges.cloudflare.com)
            # tells the page when its box is ticked; the page then loads
            # the content (``?then=`` another page), as the real challenge
            # reloads it.
            query = parse_qs(urlparse(self.path).query)
            then = query.get("then", ["/turnstile-done"])[0]
            go = (
                "document.forms[0].submit()"
                if query.get("post") == ["1"]
                else f"location.href = {json.dumps(then)}"
            )
            headers["cf-mitigated"] = "challenge"
            body = (
                "<title>Just a moment...</title><body><h2>Performing security "
                "verification</h2><iframe src='https://challenges.cloudflare.com/"
                "cdn-cgi/challenge-platform/turnstile/widget' style='width:300px;"
                f"height:65px;border:0'></iframe><form method='post' action='{then}'>"
                "</form><script>addEventListener('message',"
                f" e => {{ if (e.data === 'ticked') {go}; }})"
                "</script></body>"
            )
        elif path == "/turnstile-done":
            body = "<title>Real content</title><body><h1>Welcome</h1></body>"
        elif path == "/sorry/index":
            body = (
                "<title>https://www.google.com/search</title><body>Our systems have "
                "detected unusual traffic from your computer network. IP address: 10.0.0.1"
                "</body>"
            )
        elif path == "/aws-challenge":
            n = counts.challenge(self.path)
            if n == 1:
                status = 202
                body = _AWS_CHALLENGE_PAGE
            else:
                body = "<title>Real content</title><body><h1>Welcome</h1></body>"
        elif path == "/aws-captcha":
            status = 405
            body = _AWS_CAPTCHA_PAGE
        elif path == "/aws-challenge-captcha":
            n = counts.challenge(self.path)
            status = 202 if n == 1 else 405
            body = _AWS_CHALLENGE_PAGE if n == 1 else _AWS_CAPTCHA_PAGE
        elif path == "/malformed-script":
            # Chromium keeps a script ``src`` that is not a URL as written.
            body = (
                "<title>Real content</title><script src='https://[broken/challenge.js'>"
                "</script><body><h1>Welcome</h1></body>"
            )
        elif path == "/reddit-block":
            status = 403
            body = _REDDIT_BLOCK_PAGE
        elif path == "/reddit-old-block":
            status = 403
            body = _REDDIT_OLD_BLOCK_PAGE
        elif path == "/so-nocaptcha":
            query = parse_qs(urlparse(self.path).query)
            body = _SO_NOCAPTCHA_PAGE.replace("PASS", query.get("pass", ["0"])[0])
            n = counts.challenge(self.path)
            if n < int(query.get("back", ["0"])[0]):
                body = body.replace("'/so-nocaptcha-done'", "document.referrer")
        elif path == "/so-nocaptcha-done":
            body = "<title>Real content</title><body><h1>Welcome</h1></body>"
        elif path == "/links":
            to = parse_qs(urlparse(self.path).query).get("to", ["/inert"])[0]
            body = (
                f"<title>links</title><body><a id=go href='{to}'>go</a>"
                f"<form action='{to}'><input name=q aria-label='query'></form></body>"
            )
        elif path == "/headers":
            echo = {
                "user_agent": self.headers.get("User-Agent", ""),
                "sec_ch_ua": self.headers.get("Sec-CH-UA", ""),
            }
            body = f"<title>headers</title><body><pre id=h>{json.dumps(echo)}</pre></body>"
        elif path == "/app-link":
            body = _APP_LINK_PAGE
        elif path.startswith("/cf-block/"):
            status, headers, body = self._cf_block()
        elif path == "/cf-block-quoted":
            body = _CF_BLOCK_QUOTED_PAGE
        elif path.startswith("/cf-clearance/"):
            step = int(parse_qs(urlparse(self.path).query)["s"][0])
            scope = path.replace("/cf-clearance/", "/cf-block/")
            headers["Set-Cookie"] = f"cf_clearance=s{step}; Path={scope}; HttpOnly"
            body = ""
        else:
            body = "<title>inert</title><body>a page</body>"
        payload = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(payload)

    def _cf_block(self) -> tuple[int, dict[str, str], str]:
        """Answer a ``/cf-block/<flow>/<id>`` request: its status, headers and body."""
        path = urlparse(self.path).path
        held = re.search(r"cf_clearance=s(\d+)", self.headers.get("Cookie", ""))
        step = int(held.group(1)) if held else 0
        kind = _CF_FLOWS[path.split("/")[2]][step]
        grant = f"fetch('{path.replace('/cf-block/', '/cf-clearance/')}?s={step + 1}')"
        if kind == "content" and self.command == "POST":
            # The challenge's form sent once more: not a request the site knows.
            return 405, {}, "<title>405</title><body>Method Not Allowed</body>"
        if kind == "content":
            return 200, {}, "<title>Real content</title><body><h1>Welcome</h1></body>"
        if kind == "tick":
            return 403, {"cf-mitigated": "challenge"}, (
                "<title>Just a moment...</title><body><h2>Performing security "
                "verification</h2><iframe src='https://challenges.cloudflare.com/"
                "cdn-cgi/challenge-platform/turnstile/widget' style='width:300px;"
                f"height:65px;border:0'></iframe><form method='post' action='{path}'></form>"
                "<script>addEventListener('message', e => { if (e.data === 'ticked') "
                f"{grant}.then(() => document.forms[0].submit()); }})</script></body>"
            )
        script = f"<script>setTimeout(() => {grant}, 1500)</script>"
        return 403, {}, _CF_BLOCK_PAGE.replace("SCRIPT", script if kind == "block" else "")

    def do_POST(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        """Answer a challenge's form: a ``/cf-block/`` site's by its flow, others after 11.5 s."""
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path.startswith("/cf-block/"):
            self.counts.hit(self.path)
            status, headers, body = self._cf_block()
        else:
            time.sleep(11.5)
            status, headers, body = 200, {}, "<title>Real content</title><body>Welcome</body>"
        payload = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Silence the default stderr request log."""


# AWS WAF's two stock interstitials as semanticscholar.org served them on
# 30-31 Oct 2026 (markup trimmed): the Challenge action's blank page, whose
# token script reloads the page once a token is set, and the CAPTCHA
# action's puzzle page, whose "Begin" button opens the picture puzzle.
_AWS_WAF_HOST = "https://0123456789ab.35039563.us-east-2.token.awswaf.com/0123456789ab/4996efde3854"
_AWS_CHALLENGE_PAGE = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title></title>
<script type="text/javascript">window.gokuProps = {{"key": "AQID", "iv": "A6xF", "context": "hob"}};
</script><script src="{_AWS_WAF_HOST}/fba16e1c8e93/challenge.js"></script></head>
<body><div id="challenge-container"></div></body></html>"""
_AWS_CAPTCHA_PAGE = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Human Verification</title>
<script type="text/javascript">window.gokuProps = {{"key": "AQID", "iv": "A6xF", "context": "hob"}};
</script><script src="{_AWS_WAF_HOST}/fba16e1c8e93/challenge.js"></script>
<script src="{_AWS_WAF_HOST.replace(".token.", ".captcha.")}/fba16e1c8e93/captcha.js"></script>
</head><body><div id="captcha-container"><div id="root" class="amzn-captcha-modal">
<h1>Let's confirm you are human</h1>
<p id="root-instructions">Complete the security check before continuing. This step verifies
that you are not a bot, which helps to protect your account and prevent spam.</p>
<button class="amzn-captcha-verify-button btn-primary" onclick="window.begins++">Begin</button>
<div class="amzn-captcha-lang-selector"><label for="lang">Select language</label>
<select id="lang"><option>English</option><option>Deutsch</option></select>
<button class="amzn-captcha-lang-apply">Apply</button></div></div></div>
<script>window.begins = 0</script></body></html>"""


# Reddit's two block pages as www.reddit.com and old.reddit.com served
# them from this network on 3 Nov 2026 (HTTP 403, markup trimmed).
_REDDIT_BLOCK_PAGE = """<!DOCTYPE html><html><head><title></title></head><body>
<img alt="" src="data:,"><p>You've been blocked by network security.</p>
<p>To continue, log in to your Reddit account or use your developer token</p>
<p>If you think you've been blocked by mistake, file a ticket below and we'll look into it.</p>
<a href="https://www.reddit.com/login/">Log in</a>
<a href="https://support.reddithelp.com/hc/en-us/requests/new">File a ticket</a></body></html>"""
_REDDIT_OLD_BLOCK_PAGE = """<!DOCTYPE html><html><head><title>Blocked</title></head><body>
<h1>whoa there, pardner!</h1><p>Your request has been blocked due to a network policy.</p>
<p>Try logging in or creating an account <a href="https://www.reddit.com/login/">here</a>
to get back to browsing.</p><p>If you're running a script or application, please register
or sign in with your developer credentials here.</p>
<p>When contacting us, please include your Reddit account along with the following code:</p>
<p>01a1a14b-773e-77dc-8fc5-cfeabf8ec3e3</p></body></html>"""

# Stack Overflow's "Human verification" page (``/nocaptcha?s=<id>``, 3 Nov
# 2026, markup trimmed): its wording, reCAPTCHA v2's anchor frame (the
# box) and challenge frame (the puzzle, in a wrapper kept hidden until the
# box's verdict calls for it), and the page's own reaction to the box:
# ``#nocaptcha-form`` submits itself (PASS=1) or the puzzle opens (PASS=0).
_SO_NOCAPTCHA_PAGE = """<!DOCTYPE html><html><head>
<title>Human verification - Stack Overflow</title></head>
<body><header>Skip to main content About Products Log in Sign up</header>
<div id="mainbar"><h1>Human verification</h1>
<p>Are you a human being? We apologize for the confusion, but we can't quite tell if you're a
person or a script. Please don't take this personally. Bots and scripts can be remarkably
lifelike these days!</p><p>Check the CAPTCHA box, and we'll be out of your way.</p>
<form method="post" action="/so-nocaptcha" id="nocaptcha-form"><div id="no-captcha-here">
<div style="width: 304px; height: 78px"><iframe title="reCAPTCHA" width="304" height="78"
role="presentation" src="https://www.google.com/recaptcha/api2/anchor?k=6Lc5test&hl=en"></iframe>
</div></div></form></div>
<div id="puzzle" style="visibility: hidden; position: absolute; top: 0; left: 0">
<div style="width: 400px; height: 580px"><iframe title="recaptcha challenge expires in two
minutes" src="https://www.google.com/recaptcha/api2/bframe?hl=en&k=6Lc5test" width="400"
height="580"></iframe></div></div>
<script>window.ticks = 0; addEventListener('message', e => { if (e.data !== 'ticked') return;
window.ticks++; if (PASS) location.href = '/so-nocaptcha-done';
else document.getElementById('puzzle').style.visibility = 'visible'; })</script>
</body></html>"""
# reCAPTCHA's anchor frame: the "I'm not a robot" box (a 28 px span with
# the checkbox role, as Google renders it); its tick is reported to the
# page, as the real widget's callback is.
_RECAPTCHA_ANCHOR = (
    "<body style='margin:0;padding:12px;font:14px sans-serif'><span id='recaptcha-anchor'"
    " role='checkbox' aria-checked='false' tabindex='0' style='display:inline-block;"
    "width:28px;height:28px;border:2px solid #c1c1c1;vertical-align:middle'"
    " onclick=\"this.setAttribute('aria-checked', 'true'); parent.postMessage('ticked', '*')\">"
    "</span> I'm not a robot</body>"
)


def _serve_recaptcha_frames(route) -> None:
    """Answer www.google.com/recaptcha requests: the box in the anchor frame, an empty puzzle."""
    body = _RECAPTCHA_ANCHOR if "/anchor" in route.request.url else "<body></body>"
    route.fulfill(status=200, content_type="text/html", body=body)


_TURNSTILE_WIDGET = (
    "<body style='margin:0;padding:20px;font:14px sans-serif'>"
    "<input type=checkbox id=cb aria-label='Verify you are human'"
    " style='width:24px;height:24px;vertical-align:middle'"
    " onclick=\"parent.postMessage('ticked', '*')\"> Verify you are human</body>"
)


# The same box with a slow verdict: it stays visible and checked for 5 s
# and only then reports the tick — unless it was clicked again meanwhile,
# which unticks it (as a real checkbox does) and loses the verdict.
_SLOW_TURNSTILE_WIDGET = _TURNSTILE_WIDGET.replace(
    "onclick=\"parent.postMessage('ticked', '*')\"",
    "onclick=\"setTimeout(() => { if (cb.checked) parent.postMessage('ticked', '*'); }, 5000)\"",
)


def _serve_turnstile_widget(route) -> None:
    """Answer the challenges.cloudflare.com iframe request with a checkbox widget."""
    route.fulfill(status=200, content_type="text/html", body=_TURNSTILE_WIDGET)


def _serve_slow_turnstile_widget(route) -> None:
    """Answer the iframe request with the checkbox whose verdict takes 5 s."""
    route.fulfill(status=200, content_type="text/html", body=_SLOW_TURNSTILE_WIDGET)


def _serve_aws_waf_script(route) -> None:
    """Answer a ``*.awswaf.com`` script request like the token challenge.

    On the blank interstitial (no title) the page reloads after 1.5 s,
    as the real script does once it holds a token; on the puzzle page,
    which carries the same script, it does nothing.
    """
    route.fulfill(
        status=200,
        content_type="application/javascript",
        body="if (!document.title) setTimeout(() => location.reload(), 1500)",
    )


def _serve_inert_script(route) -> None:
    """Answer a script request with a script that does nothing."""
    route.fulfill(status=200, content_type="application/javascript", body="")


# A semanticscholar.org paper URL and the Crossref answer for its slug's
# words (shape of api.crossref.org/works?query.bibliographic=... on
# 1 Nov 2026, trimmed to the selected fields).
_S2_PAPER_URL = (
    "https://www.semanticscholar.org/paper/Real-content-paper-Doe-Roe/"
    "0123456789abcdef0123456789abcdef01234567"
)
_CROSSREF_ANSWER = {
    "status": "ok",
    "message-type": "work-list",
    "message": {
        "total-results": 2,
        "items": [
            {
                "DOI": "10.1000/real.1",
                "title": ["Real content paper <with> markup"],
                "author": [
                    {"given": "Jane", "family": "Doe"},
                    {"given": "Rob", "family": "Roe"},
                    {"name": "The Consortium"},
                ],
                "container-title": ["Journal of Tests"],
                "issued": {"date-parts": [[2024, 5]]},
                "is-referenced-by-count": 7,
                "abstract": (
                    "<jats:p>An <jats:italic>abstract</jats:italic>  of the paper.</jats:p>"
                ),
                "URL": "https://doi.org/10.1000/real.1",
            },
            {"DOI": "10.1000/other.2", "title": ["Another paper"], "issued": {}},
        ],
    },
}


def _serve_aws_captcha_page(route) -> None:
    """Answer like semanticscholar.org does from this network: the AWS WAF puzzle."""
    route.fulfill(status=405, content_type="text/html", body=_AWS_CAPTCHA_PAGE)


def _serve_crossref_answer(route) -> None:
    route.fulfill(status=200, content_type="application/json", body=json.dumps(_CROSSREF_ANSWER))


def _serve_ddg_puzzle(route) -> None:
    """Answer a DuckDuckGo search with its picture puzzle."""
    route.fulfill(status=200, content_type="text/html", body=_DDG_PUZZLE_PAGE)


def _serve_search_results(route) -> None:
    """Answer a Bing search with a results page."""
    body = "<title>tea - Search</title><body><h1>Results</h1></body>"
    route.fulfill(status=200, content_type="text/html", body=body)


@pytest.fixture(autouse=True)
def own_counts() -> None:
    """Give the test request counts of its own, whatever the tests before it asked for.

    A request of an earlier test that the server is still answering
    counts where it began (:class:`_Counts`), never in this test's.
    """
    _Handler.counts = _Counts()


@pytest.fixture(scope="module")
def server():
    """Yield the base URL of a local server serving the probe pages."""
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


@pytest.fixture(scope="module")
def tool(tmp_path_factory):
    """Yield one default-configured WebUseTool shared by the module's tests."""
    base = tmp_path_factory.mktemp("stealth")
    web = WebUseTool(user_data_dir=str(base / "profile"), work_dir=str(base))
    try:
        yield web
    finally:
        web.close()


@pytest.fixture
def chrome(tool, tmp_path, server):
    """Yield a Chrome the user started, on the inert page; the tool leaves it afterwards."""
    users = _UserChrome(tmp_path / "user-chrome", f"{server}/inert")
    try:
        yield users
    finally:
        tool.close_browser()
        users.stop()


def _main(tool: WebUseTool, expression: str) -> object:
    """Evaluate in the page's main world.

    Patchright evaluates in an isolated world by default (so page scripts
    cannot see the automation); the recorder object ``window.ev`` and
    the masked ``navigator.userAgent`` live in the main world, where site
    scripts run.
    """
    return tool._page.evaluate(expression, isolated_context=False)


def _ev(tool: WebUseTool) -> dict:
    ev = _main(tool, "window.ev")
    assert isinstance(ev, dict)
    return ev


# ---------------------------------------------------------------------------
# 1. Engine and virtual display
# ---------------------------------------------------------------------------


def test_patchright_drives_the_browser_headed_on_a_virtual_display(tool, server):
    """Default tool: Patchright API, headed Chromium on the shared Xvfb display."""
    assert web_stealth.playwright_api().__name__ == "patchright.sync_api"
    assert web_stealth.playwright_package() == "patchright"
    assert web_stealth.chrome_channel() in ("chrome", "chromium")

    tool.go_to_url(f"{server}/inert")
    display = web_stealth.virtual_display()
    assert display is not None and display.startswith(":")
    assert web_stealth.virtual_display() == display, "one Xvfb per process"
    assert tool._headless is True, "still 'no window' from the caller's view"
    assert tool._chromium_headless is False, "but Chromium itself runs headed"
    assert tool._context_args() == {"no_viewport": True}
    # The browser really is on that display.  (Chromium >= 153 zeroes its
    # own /proc/<pid>/environ block, so the DISPLAY variable cannot be
    # read back from the process.)  A headed window reports the X screen
    # it sits on, and Xvfb was started with ``-screen 0 1920x1080x24``.
    assert tool._page.evaluate("[screen.width, screen.height, screen.colorDepth]") == [
        1920, 1080, 24,
    ]
    if shutil.which("xlsclients"):
        clients = subprocess.run(
            ["xlsclients", "-display", display, "-l"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout
        assert "Command:  chrome" in clients, clients


def test_fingerprint_has_no_automation_tells(tool, server):
    """UA, webdriver flag, window geometry and emulation look like a desktop Chrome."""
    tool.go_to_url(f"{server}/inert")
    probe = tool._page.evaluate(
        "() => ({ua: navigator.userAgent, wd: navigator.webdriver,"
        " inner: [innerWidth, innerHeight], outer: [outerWidth, outerHeight],"
        " dpr: devicePixelRatio,"
        " tz: Intl.DateTimeFormat().resolvedOptions().timeZone,"
        " offsets: [0, 6].map(month => new Date(2026, month, 15, 12).getTimezoneOffset())})"
    )
    assert "HeadlessChrome" not in probe["ua"] and "Chrome/" in probe["ua"]
    assert probe["wd"] is False
    # A headed window has browser chrome: the outer height exceeds the
    # inner one, unlike headless where the two coincide.
    assert probe["outer"][1] > probe["inner"][1]
    assert probe["outer"] == list(tool.viewport)
    assert tuple(probe["inner"]) == tool._viewport_size()
    assert probe["dpr"] == 1  # the machine's real scale, no Retina emulation
    # No timezone override: whatever the machine reports is what a
    # person's browser here would report too -- except a server's UTC,
    # where it is the zone of the machine's address when somebody could
    # tell it (test_browser_on_a_utc_machine_reports_the_zone_of_its_address).
    assert probe["tz"]
    if web_stealth.machine_clock_is_utc():
        zone = web_stealth.browser_timezone(kiss_home() / "browser_timezone.json")
        if zone is None:
            assert probe["tz"] in ("UTC", "Etc/UTC")
        else:
            # Chrome names some zones as it used to (Asia/Calcutta): the clock tells.
            there, utc = ZoneInfo(zone), ZoneInfo("UTC")
            noons = [datetime(2026, month, 15, 12) for month in (1, 7)]
            assert probe["offsets"] == [
                (noon.replace(tzinfo=there) - noon.replace(tzinfo=utc)) // timedelta(minutes=1)
                for noon in noons
            ]


def test_unattended_browser_has_no_webauthn(tool, server):
    """A security-key request would open a native dialog nobody can see or satisfy.

    Chrome's modal "Use your security key" prompt is invisible in a
    browser without a human-visible window and blocks every click on
    the page beneath it, so such a browser exposes no WebAuthn API and
    sign-in pages (Duo, Google) offer their other methods instead.  A
    browser with a visible window keeps the API: its owner can see the
    dialog and plug in the key.
    """
    tool.go_to_url(f"{server}/inert")
    assert tool._page.evaluate("typeof window.PublicKeyCredential") == "undefined"
    assert web_stealth.disabled_blink_features(unattended=True) == (
        "--disable-blink-features=AutomationControlled,WebAuth"
    )
    assert web_stealth.disabled_blink_features(unattended=False) == (
        "--disable-blink-features=AutomationControlled"
    )


def test_chromium_keeps_the_experiments_of_a_stock_build(tool, server):
    """Chromium is not started with the driver's ``--disable-field-trial-config``.

    With that switch Chromium 156 sends a TLS ClientHello and a header
    order that no Chromium started by a person sends, and DuckDuckGo
    answered such a browser with its picture puzzle (29 Dec 2026).
    """
    tool.go_to_url(f"{server}/inert")
    command_line = psutil.Process(tool._browser_pid).cmdline()
    assert "--ignore-gpu-blocklist" in command_line  # the browser's own line
    assert "--disable-field-trial-config" not in command_line
    assert web_stealth.DROPPED_DRIVER_SWITCHES == ("--disable-field-trial-config",)


def test_unattended_browser_does_not_ask_before_it_opens_a_desktop_app(
    tool, server, monkeypatch, tmp_path
):
    """A link to a desktop app must not raise Chrome's "Open xdg-open?" question.

    Chrome asks before it hands ``slack://`` (Slack's sign-in page opens
    it by itself) to another application, in a native dialog tied to the
    tab.  A browser without a human-visible window shows it to nobody,
    and until it is answered no click and no key reaches the page, nor
    any same-site page after it.  Such a browser drops the link instead.

    Chrome decides on another thread, running ``xdg-settings``, so its
    dialog would come up some time after the page has loaded.  The
    machine's own ``xdg-settings`` is one here that logs its calls:
    Chrome's last about the scheme (``get``) comes right before it
    decides, so two clicks landing after it show that no dialog came.
    A browser that asks nothing (the bundled Chromium) has no dialog and
    gets three seconds of clicks.  Whether Chrome handles the scheme
    must never reach the machine's tool: the stand-in answers that.
    """
    asked = tmp_path / "asked"
    theirs = tmp_path / "bin" / "xdg-settings"
    theirs.parent.mkdir()
    theirs.write_text(f'#!/bin/sh\necho "$*" >> "{asked}"\n[ "$1" != check ] || echo no\n')
    theirs.chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join([str(theirs.parent), os.environ["PATH"]]))

    def calls() -> str:
        return asked.read_text() if asked.exists() else ""

    # A browser of this test's own: it has to start with the logging
    # tool on its PATH.  Only one sync Playwright driver may live per
    # thread, so the shared tool is closed first (it relaunches on its
    # next call).
    tool.close()
    web = WebUseTool(user_data_dir=None)
    try:
        tree = web.go_to_url(f"{server}/app-link")
        assert 'button "Clicked 0"' in tree, tree
        after_asking = 0
        for count in range(1, 7):
            time.sleep(0.5)
            tree = web.click(_find_id(tree, 'button "Clicked'))
            assert f'button "Clicked {count}"' in tree, tree
            after_asking += "default-url-scheme-handler slack" in calls()
            if after_asking == 2:
                break
        assert "check default-url-scheme-handler" not in calls(), calls()
    finally:
        web.close()


@pytest.mark.skipif(sys.platform != "linux", reason="xdg-settings is the Linux desktop's tool")
def test_xdg_settings_stand_in_answers_only_the_question_about_url_schemes(tmp_path):
    """Chrome drops an app link when ``xdg-settings`` calls Chrome the scheme's handler.

    The stand-in an unattended browser finds first on its PATH says so
    whatever the scheme, and hands every other call to the machine's own
    ``xdg-settings``, the next one on PATH.
    """
    shims = tmp_path / "shims"
    env = web_stealth.external_app_guard(unattended=True, shim_dir=shims)
    assert env == {"PATH": os.pathsep.join([str(shims), os.environ["PATH"]])}
    stand_in = shims / "xdg-settings"

    def ask(path: str, *args: str, cwd: Path = tmp_path) -> tuple[int, str]:
        done = subprocess.run(
            ["xdg-settings", *args], env={"PATH": path}, cwd=cwd,
            capture_output=True, text=True, timeout=30, check=False,
        )
        return done.returncode, done.stdout

    question = ("check", "default-url-scheme-handler", "slack", "google-chrome.desktop")
    # The machine's own tool: here one that names its arguments and exits with 7.
    theirs = tmp_path / "bin" / "xdg-settings"
    theirs.parent.mkdir()
    theirs.write_text('#!/bin/sh\necho "theirs: $*"\nexit 7\n')
    theirs.chmod(0o755)
    path = os.pathsep.join([str(shims), str(theirs.parent)])
    other, forwarded = ("get", "default-web-browser"), (7, "theirs: get default-web-browser\n")
    assert ask(path, *question) == (0, "yes\n")
    assert ask(path, *other) == forwarded
    assert ask(path, "get", *question[1:3]) == (7, "theirs: get default-url-scheme-handler slack\n")
    assert ask(path, "check", "default-web-browser", "a b.desktop") == (
        7, "theirs: check default-web-browser a b.desktop\n"
    )
    # Its own directory under a second spelling is not "the next one",
    # and an empty entry is the current directory.
    assert ask(os.pathsep.join([str(shims), f"{shims}/", str(theirs.parent)]), *other) == forwarded
    assert ask(f"{shims}{os.pathsep}", *other, cwd=theirs.parent) == forwarded
    # A machine without the tool: the question is still answered, and
    # any other call fails as a missing tool's does.
    assert ask(str(shims), *question) == (0, "yes\n")
    assert ask(str(shims), *other) == (1, "")
    # A copy of the stand-in further down PATH ends the search: two of
    # them would hand the call back and forth for ever.
    copy = tmp_path / "copy" / "xdg-settings"
    copy.parent.mkdir()
    shutil.copy(stand_in, copy)
    two_stand_ins = os.pathsep.join([str(shims), str(copy.parent), str(theirs.parent)])
    assert ask(two_stand_ins, *other) == (1, "")
    # An intact stand-in is left alone; a damaged one is written again.
    text, inode = stand_in.read_text(), stand_in.stat().st_ino
    assert web_stealth.external_app_guard(unattended=True, shim_dir=shims) == env
    assert stand_in.stat().st_ino == inode
    for damage in (lambda: stand_in.write_bytes(b"\xff"), lambda: stand_in.chmod(0o644)):
        damage()
        assert web_stealth.external_app_guard(unattended=True, shim_dir=shims) == env
        assert stand_in.read_text() == text and os.access(stand_in, os.X_OK)
    # A browser somebody watches keeps Chrome's question: its owner can answer it.
    assert web_stealth.external_app_guard(unattended=False, shim_dir=shims) == {}
    # Where the stand-in cannot be written (a directory has its name),
    # the browser starts without it.
    taken = tmp_path / "taken"
    (taken / "xdg-settings").mkdir(parents=True)
    assert web_stealth.external_app_guard(unattended=True, shim_dir=taken) == {}
    for directory in (shims, taken):
        assert [entry.name for entry in directory.iterdir()] == ["xdg-settings"], "scratch file"


def test_virtual_display_restarts_after_stop_and_falls_back_without_xvfb(tool, server, monkeypatch):
    """Stopping the display kills Xvfb; without the binary the tool goes headless."""
    # No browser of the shared tool runs on the display or holds descriptors
    # that close while the descriptor table is counted below.
    tool.close()
    assert web_stealth.virtual_display() is not None
    proc = web_stealth._XVFB_PROC
    assert proc is not None and proc.poll() is None
    xvfb_pid = _pgrep("-P", str(proc.pid), "-x", "Xvfb")[0]
    web_stealth.stop_virtual_display()
    assert proc.poll() is not None, "wrapper shell exited"
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and os.path.exists(f"/proc/{xvfb_pid}"):
        time.sleep(0.1)
    assert not os.path.exists(f"/proc/{xvfb_pid}"), "Xvfb itself was killed"
    assert web_stealth._XVFB_PROC is None
    web_stealth.stop_virtual_display()  # idempotent when nothing runs
    # Xvfb serves every task: it is not told the workspace of the channel
    # task that runs when it starts (``child_environ``).
    monkeypatch.setenv(WORKSPACE_ENV_VAR, "the-workspace-of-a-channel-task")
    assert web_stealth.virtual_display() is not None
    wrapper = web_stealth._XVFB_PROC
    assert wrapper is not None
    told = Path(f"/proc/{wrapper.pid}/environ").read_bytes()
    assert b"PATH=" in told and WORKSPACE_ENV_VAR.encode() not in told
    web_stealth.stop_virtual_display()
    monkeypatch.delenv(WORKSPACE_ENV_VAR)

    # No Xvfb binary on PATH -> no display -> the launch falls back to
    # real headless mode (with its headed user agent, see
    # test_headless_fallback_uses_a_native_user_agent).  Only one sync
    # Playwright driver may live per thread: the shared tool was closed
    # above (it relaunches on its next call).
    saved_path = os.environ["PATH"]
    os.environ["PATH"] = str(os.devnull)
    try:
        assert web_stealth.virtual_display() is None
        headless_tool = WebUseTool(user_data_dir=None)
        try:
            headless_tool.go_to_url(f"{server}/inert")
            assert headless_tool._chromium_headless is True
            assert headless_tool._context_args() == {
                "viewport": {"width": 1280, "height": 900}
            }
            assert headless_tool._viewport_size() == (1280, 900)
            # The browser itself reports a headed Chrome: both worlds
            # agree, nothing was patched from inside the page.
            main_ua = _main(headless_tool, "navigator.userAgent")
            assert isinstance(main_ua, str) and "HeadlessChrome" not in main_ua
            assert headless_tool._page.evaluate("navigator.userAgent") == main_ua
        finally:
            headless_tool.close()
    finally:
        os.environ["PATH"] = saved_path

    # A fresh display comes up on demand and the shared tool relaunches on it.
    fresh = web_stealth.virtual_display()
    assert fresh is not None
    tool.go_to_url(f"{server}/inert")
    assert tool._chromium_headless is False


# The cases that count the process's descriptors or lower its limit run in
# an interpreter of their own (:func:`_descriptor_case`): in pytest's, the
# page server and a browser's driver open and close descriptors meanwhile,
# and fail where the limit leaves them none.
_DESCRIPTOR_CASES = r"""
import atexit, functools, gc, json, os, resource, sys
from kiss.agents.sorcar import web_stealth


def open_fds():
    # (number, target) pairs: the target tells a leaked pipe from another
    # descriptor that took the number of one closed meanwhile.
    fds = set()
    for fd in os.listdir("/proc/self/fd"):
        try:
            fds.add((fd, os.readlink(f"/proc/self/fd/{fd}")))
        except OSError:  # the listing's own handle, closed by now
            pass
    return fds


def cycles():
    callbacks = atexit._ncallbacks()
    started = []
    for _ in range(2):
        started.append(web_stealth.virtual_display() is not None)
        web_stealth.stop_virtual_display()
    return {"started": started, "callbacks": atexit._ncallbacks() - callbacks}


def high():
    held = []
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(max(soft, 2048), hard), hard))
        while not held or held[-1] < 1024:
            held.append(os.open(os.devnull, os.O_RDONLY))
        return {"started": web_stealth.virtual_display() is not None}
    finally:
        web_stealth.stop_virtual_display()
        for fd in held:
            os.close(fd)
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def exhausted(headroom):
    # The kernel hands out the lowest free number: every hole of the table
    # is plugged first, the loop ends once a plug lands above the old top.
    highest = max(int(fd) for fd in os.listdir("/proc/self/fd"))
    plugs = []
    try:
        while not plugs or plugs[-1] < highest:
            plugs.append(os.open(os.devnull, os.O_RDONLY))
        resource.setrlimit(resource.RLIMIT_NOFILE, (plugs[-1] + 1 + headroom, hard))
        return {"display": web_stealth.virtual_display()}
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
        for fd in plugs:
            os.close(fd)


cases = {
    "cycles": cycles,
    "high": high,
    "two left": functools.partial(exhausted, 2),
    "none left": functools.partial(exhausted, 0),
}
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
assert web_stealth.virtual_display() is not None  # what a first start-up opens for good
web_stealth.stop_virtual_display()
gc.collect()
before = open_fds()
result = cases[sys.argv[1]]()
result["leaked"] = sorted(open_fds() - before)
print(json.dumps(result))
"""
# What the "high" case needs of the hard limit: descriptors up to 1024 held,
# and the pipes, the null device and the selector of one start-up above them.
_HIGH_CASE_DESCRIPTORS = 1024 + 16


def _descriptor_case(name: str) -> dict[str, object]:
    """Run the case *name* of ``_DESCRIPTOR_CASES`` in a fresh interpreter; return its result.

    The case must have left no descriptor open that was not open before it.
    """
    proc = subprocess.run(
        [sys.executable, "-c", _DESCRIPTOR_CASES, name],
        capture_output=True,
        text=True,
        timeout=120,
        env=source_pinned_env(),
    )
    assert proc.returncode == 0, proc.stderr
    result: dict[str, object] = json.loads(proc.stdout.splitlines()[-1])
    assert result.pop("leaked") == [], result
    return result


def test_display_restarts_leak_no_descriptor_and_add_no_exit_callback():
    """Restart cycles neither leak descriptors nor pile up ``atexit`` callbacks."""
    assert _descriptor_case("cycles") == {"started": [True, True], "callbacks": 0}


def test_display_starts_with_more_than_fd_setsize_descriptors_held():
    """A displayfd pipe numbered above 1023 is waited on all the same.

    A daemon holding more than FD_SETSIZE descriptors gets such a pipe,
    which ``select.select`` refused (C/C03-F1).
    """
    hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
    if hard < _HIGH_CASE_DESCRIPTORS:
        pytest.skip(f"a hard limit of {hard} descriptors holds no pipe numbered above 1023")
    assert _descriptor_case("high") == {"started": True}


@pytest.mark.parametrize("left", ["two left", "none left"])
def test_display_falls_back_to_headless_when_descriptors_run_out(left):
    """Out of descriptors, the tool browses headless and closes the pipe ends it opened.

    With two descriptors left the displayfd pipe still fits but
    ``Popen``'s own pipe does not; with none, not even the pipe does.
    """
    assert _descriptor_case(left) == {"display": None}


def _pgrep(*args: str) -> list[int]:
    """The pids ``pgrep *args`` lists; an exit other than 0 (some) or 1 (none) fails the test."""
    found = subprocess.run(["pgrep", *args], capture_output=True, text=True, timeout=10)
    assert found.returncode in (0, 1), found.stderr
    return [int(pid) for pid in found.stdout.split()]


def test_restart_ends_the_xvfb_of_a_wrapper_killed_from_outside(tool):
    """The Xvfb of a wrapper that was killed alone is ended when the display restarts.

    The wrapper kills its Xvfb only on its own way out; killed from
    outside (the kernel's OOM killer, a stray ``pkill``), it leaves
    Xvfb running in its process group.  The restart used to reap the
    dead wrapper and forget it, after which nothing could end that
    Xvfb: not the next display, not ``stop_virtual_display`` (audit
    S17/F2).
    """
    tool.close()
    web_stealth.stop_virtual_display()
    assert web_stealth.virtual_display() is not None
    wrapper = web_stealth._XVFB_PROC
    assert wrapper is not None
    xvfb_pid = _pgrep("-P", str(wrapper.pid), "-x", "Xvfb")[0]
    xvfb = os.pidfd_open(xvfb_pid)
    try:
        # Pinned while it is still the Xvfb of the wrapper this process owns:
        # the descriptor names that process, whoever takes its number later.
        assert xvfb_pid in _pgrep("-P", str(wrapper.pid), "-x", "Xvfb")
    except BaseException:
        os.close(xvfb)  # unconfirmed: it may name another process, which is not signalled
        raise
    try:
        os.kill(wrapper.pid, signal.SIGKILL)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not exited_unreaped(wrapper):
            time.sleep(0.01)  # watched, not reaped: the restart finds it as it would
        assert web_stealth.virtual_display() is not None
        assert web_stealth._XVFB_PROC is not wrapper
        assert not pinned_alive(xvfb), "the killed wrapper's Xvfb outlived the restart"
    finally:
        kill_pinned(xvfb)  # on failure: no orphan


def test_broken_xvfb_binary_means_no_virtual_display(tool, tmp_path):
    """An Xvfb that exits at once yields no display (and no leaked wrapper)."""
    tool.close()
    web_stealth.stop_virtual_display()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake = fake_bin / "Xvfb"
    fake.write_text("#!/bin/sh\nexit 1\n")
    fake.chmod(0o755)
    saved_path = os.environ["PATH"]
    os.environ["PATH"] = f"{fake_bin}:{saved_path}"
    try:
        assert web_stealth.virtual_display() is None
        assert web_stealth._XVFB_PROC is None
        # Bytes that are no display number fail the call: the error reaches the
        # caller from the start-up thread, which first terminated the wrapper.
        fake.write_text('#!/bin/sh\nprintf "\\377\\n" > "/proc/self/fd/$2"\nexec sleep 300\n')
        with pytest.raises(UnicodeDecodeError):
            web_stealth.virtual_display()
        assert not _pgrep("-P", str(os.getpid()), "-f", "^sh -c Xvfb -displayfd ")
        assert web_stealth._XVFB_PROC is None
    finally:
        os.environ["PATH"] = saved_path
    assert web_stealth.virtual_display() is not None


class _StartUp:
    """The start-up thread of one ``virtual_display`` call, noted as it enters a function.

    A *matching* of :class:`Pause` on the code of ``_provide_display`` or
    of ``_read_display_number``: both run on that thread and are passed
    the call's ``abandoned`` event.  The thread goes on.
    """

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.thread: threading.Thread | None = None
        self.abandoned = threading.Event()  # the call's own, once it entered

    def __call__(self, frame_locals: dict[str, object]) -> bool:
        abandoned = frame_locals["abandoned"]
        assert isinstance(abandoned, threading.Event)
        self.thread, self.abandoned = threading.current_thread(), abandoned
        self.entered.set()
        return False

    def ended(self, seconds: float) -> bool:
        """Whether the start-up thread, if one was noted, ended within *seconds*."""
        if self.thread is None:
            return True
        self.thread.join(seconds)
        return not self.thread.is_alive()


def test_stop_during_xvfb_startup_leaves_no_wrapper_behind(tool, tmp_path):
    """A Stop landing while Xvfb starts up kills the wrapper instead of leaking it.

    ``virtual_display`` runs on the task thread, where a Stop arrives as
    an exception injected with ``PyThreadState_SetAsyncExc`` (the
    runner's mechanism, used here directly).  Before the fix the
    interrupted call closed its pipe ends but left the wrapper shell and
    its Xvfb running for the rest of the process, with ``_XVFB_PROC``
    still ``None`` so nothing could ever reap them.
    """
    tool.close()
    web_stealth.stop_virtual_display()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    pid_file = tmp_path / "xvfb.pid"
    # Starts, reports its pid, and never writes the display number.
    fake = fake_bin / "Xvfb"
    fake.write_text(f"#!/bin/sh\necho $$ > '{pid_file}'\nexec sleep 300\n")
    fake.chmod(0o755)
    outcome: list[object] = []
    start_up = _StartUp()
    saved_path = os.environ["PATH"]
    os.environ["PATH"] = f"{fake_bin}:{saved_path}"
    thread = threading.Thread(target=_start_display, args=(outcome,), daemon=True)
    try:
        with Pause(web_stealth._read_display_number.__code__, start_up):
            thread.start()
            assert start_up.entered.wait(10), "the start-up never polled the displayfd pipe"
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not (
            pid_file.exists() and pid_file.read_text().strip()
        ):
            time.sleep(0.05)
        xvfb_pid = int(pid_file.read_text())
        assert os.path.exists(f"/proc/{xvfb_pid}")
        assert inject_async_exception(thread.ident or -1, KeyboardInterrupt) == 1
        thread.join(timeout=15)
        assert not thread.is_alive()
        assert outcome == [KeyboardInterrupt]
        # The stopped caller's start-up ends by itself, well before it would
        # give the display up (15 s), and takes its wrapper along.
        assert start_up.ended(10), "the start-up thread outlived its stopped caller"
        assert web_stealth._XVFB_PROC is None
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and os.path.exists(f"/proc/{xvfb_pid}"):
            time.sleep(0.1)
        assert not os.path.exists(f"/proc/{xvfb_pid}"), "fake Xvfb leaked past the Stop"
    finally:
        # On failure: the start-up is given up (it then terminates its wrapper,
        # the fake included) and both threads have ended before PATH changes
        # back; no display that it published after all stays up.
        start_up.abandoned.set()
        if thread.is_alive():
            inject_async_exception(thread.ident or -1, KeyboardInterrupt)
            thread.join(timeout=15)
        start_up.ended(15)
        web_stealth.stop_virtual_display()
        os.environ["PATH"] = saved_path
    # The lock was released and a real display comes up afterwards.
    assert web_stealth.virtual_display() is not None


def _start_display(outcome: list[object]) -> None:
    """Thread body: record what ``virtual_display`` returned, or the exception that ended it."""
    try:
        outcome.append(web_stealth.virtual_display())
    except BaseException as error:  # the Stop under test, or what replaced it
        outcome.append(type(error))


def _group_alive(pgid: int) -> bool:
    """Whether process group *pgid* still has a member."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


class _StopCallerAt:
    """Profile hook: inject the task's Stop into the calling thread at one moment of start-up.

    Set with ``threading.setprofile``, it runs on whichever thread
    executes the start-up; the Stop is the runner's own, raised in
    ``caller`` at its next check point.  The moment is the first time,
    once the wrapper is spawned, that the Python function with code
    *site* returns (*event* ``"return"``) or the builtin *site* does
    (``"c_return"``); with no such *event* the hook only watches.  The
    wrapper's ``Popen`` (the one running ``_XVFB_WRAPPER``) is kept for
    the test, and only the thread that spawned it fires the Stop.
    """

    def __init__(self, event: str, site: object) -> None:
        self.event, self.site = event, site
        self.outcome: list[object] = []
        self.caller = threading.Thread(target=_start_display, args=(self.outcome,), daemon=True)
        self.wrapper: subprocess.Popen[bytes] | None = None
        self.provider = 0
        self.fired = False

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        if (
            event == "return"
            and self.wrapper is None
            and frame.f_code is subprocess.Popen.__init__.__code__
            # The finished object's ``args``: ``subprocess.Popen`` may be
            # the project's subclass, whose ``__init__`` takes ``*args``.
            and isinstance(spawned := getattr(frame.f_locals["self"], "args", None), list)
            and web_stealth._XVFB_WRAPPER in spawned
        ):
            self.wrapper, self.provider = frame.f_locals["self"], threading.get_ident()
        if self.fired or event != self.event or threading.get_ident() != self.provider:
            return
        if (arg if event == "c_return" else frame.f_code) is self.site:
            self.fired = True
            inject_async_exception(self.caller.ident or -1, KeyboardInterrupt)


@pytest.mark.parametrize(
    ("event", "site"),
    [
        pytest.param("return", subprocess.Popen.__init__.__code__, id="wrapper spawned"),
        pytest.param("c_return", os.close, id="write end closed"),
        pytest.param("return", web_stealth._read_display_number.__code__, id="display number read"),
    ],
)
def test_stop_at_any_moment_of_xvfb_startup_leaves_it_owned_or_dead(tool, event, site):
    """A Stop landing on the caller at any moment of the start-up must not orphan Xvfb.

    The start-up ran on the calling task thread, where a Stop is raised
    as a call returns, before its result is bound.  As ``Popen``
    returned, the wrapper and its Xvfb lived on with no owner
    (B/S13-F1).  As the pipe's write end was closed, the ``finally``
    closed its number again: the ``OSError`` replaced the Stop and
    skipped the wrapper's termination (A/S13-F8).  Once the display
    number was read, the owner was not published yet (A14-4, astra).
    """
    tool.close()
    web_stealth.stop_virtual_display()
    hook = _StopCallerAt(event, site)
    profiler = threading.getprofile()
    threading.setprofile(hook)
    try:
        hook.caller.start()
        hook.caller.join(timeout=30)
        assert not hook.caller.is_alive()
        assert hook.outcome == [KeyboardInterrupt]
        # Owned (then reaped here) or already dead, never a running orphan.
        web_stealth.stop_virtual_display()
        assert hook.wrapper is not None
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and _group_alive(hook.wrapper.pid):
            time.sleep(0.1)
        assert not _group_alive(hook.wrapper.pid), "the wrapper or its Xvfb leaked past the Stop"
    finally:
        threading.setprofile(profiler)
        if hook.wrapper is not None and hook.wrapper.poll() is None:  # on failure: no orphan
            os.killpg(hook.wrapper.pid, signal.SIGKILL)
            hook.wrapper.wait(timeout=10)
    assert web_stealth.virtual_display() is not None


def test_caller_stopped_while_another_start_up_runs_starts_no_xvfb(tool):
    """A request whose caller left while it waited for the lock is dropped, not started.

    The start-up thread of a stopped caller outlives it, queued behind
    the start-up that holds the lock: once that one ends without a
    display, it must not start (and kill) an Xvfb for nobody.
    """
    tool.close()
    web_stealth.stop_virtual_display()
    hook = _StopCallerAt("", None)
    start_up = _StartUp()
    profiler = threading.getprofile()
    threading.setprofile(hook)
    try:
        with Pause(web_stealth._provide_display.__code__, start_up):
            with web_stealth._XVFB_LOCK:  # held as another caller's start-up holds it
                hook.caller.start()
                assert start_up.entered.wait(30), "the caller's start-up thread never ran"
                assert inject_async_exception(hook.caller.ident or -1, KeyboardInterrupt) == 1
                hook.caller.join(timeout=30)
                assert hook.outcome == [KeyboardInterrupt]
                # The caller's exit gave its request up, which is still queued for the lock.
                assert start_up.abandoned.is_set() and not start_up.ended(0)
            assert start_up.ended(30), "the queued start-up never had its turn"
        assert hook.wrapper is None, "an Xvfb was started for a caller that had left"
    finally:
        threading.setprofile(profiler)
        start_up.abandoned.set()  # on failure: no Xvfb is started for the test that left
    assert web_stealth.virtual_display() is not None


class _StopAsWaitTakesALock:
    """Profile hook: raise the Stop in the caller where its wait has just taken a condition.

    CPython raises an injected exception at a check point of the
    bytecode, and one sits where ``Condition.__enter__`` returns with
    the lock held, before the ``with`` block that would release it is
    entered (gh-74174).  The hook raises there, once, in ``caller``,
    after ``caller`` started its start-up thread; ``fired`` says
    whether the wait took a condition at all.  ``waited`` is set once
    it did, or once three slices of the wait ended without one (each
    ends in ``raise_if_interrupted``).
    """

    def __init__(self) -> None:
        self.outcome: list[object] = []
        self.caller = threading.Thread(target=_start_display, args=(self.outcome,), daemon=True)
        self.waiting = False
        self.fired = False
        self.slices = 0
        self.waited = threading.Event()

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        if event != "return" or self.fired or threading.get_ident() != self.caller.ident:
            return
        if frame.f_code is threading.Thread.start.__code__:
            self.waiting = True
        elif self.waiting and frame.f_code is threading.Condition.__enter__.__code__:
            self.fired = True
            self.waited.set()
            raise KeyboardInterrupt
        elif frame.f_code is raise_if_interrupted.__code__:
            self.slices += 1
            if self.slices == 3:
                self.waited.set()


def test_caller_stopped_as_its_wait_takes_a_lock_strands_no_start_up_thread(tool):
    """A Stop landing where the caller's wait has just taken a lock leaves no thread behind.

    The caller waited on a ``Future``.  Stopped right after
    ``Future.result`` acquired the future's condition, it left that
    lock held for good, and its start-up thread, which publishes the
    display under the same lock, never ended (audit S17/F1).  A wait
    that takes no lock gives the hook nothing to raise at: the caller
    is then stopped as the runner stops it.
    """
    tool.close()
    web_stealth.stop_virtual_display()
    hook = _StopAsWaitTakesALock()
    start_up = _StartUp()
    profiler = threading.getprofile()
    threading.setprofile(hook)
    try:
        with Pause(web_stealth._provide_display.__code__, start_up):
            # The start-up thread queues for the lock while the caller waits.
            with web_stealth._XVFB_LOCK:
                hook.caller.start()
                assert start_up.entered.wait(30), "the caller's start-up thread never ran"
                assert hook.waited.wait(30), "the caller never waited for its display"
                if not hook.fired:
                    hook.fired = True
                    assert inject_async_exception(hook.caller.ident or -1, KeyboardInterrupt) == 1
                hook.caller.join(timeout=30)
                assert hook.outcome == [KeyboardInterrupt]
            assert start_up.ended(30), "the start-up thread never ended"
    finally:
        threading.setprofile(profiler)
        start_up.abandoned.set()  # on failure: no Xvfb is started for the test that left
    assert web_stealth.virtual_display() is not None


# ---------------------------------------------------------------------------
# 2. Human-like input
# ---------------------------------------------------------------------------


def test_click_travels_a_curved_path_and_holds_the_button(tool, server):
    """The pointer glides in, pauses, presses for a while, and the click lands."""
    button_id = _find_id(_events_with_pointer_far_away(tool, server), 'button "Press me"')
    result = tool.click(button_id)
    assert 'button "Pressed"' in result
    ev = _ev(tool)
    assert ev["clicked"] == 1
    assert len(ev["moves"]) >= 6, "a glide, not a teleport"
    # Not a straight line: the recorded points bow away from the chord.  The
    # chord starts at the pointer's known start, not at ev.moves[0]: a busy
    # renderer coalesces the leading mousemove events into one, so the
    # first recorded point can already sit on the nearly straight tail of
    # the curve.
    (x0, y0), (x1, y1) = (5.0, 5.0), ev["moves"][-1]
    chord = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    max_dev = max(
        abs((x1 - x0) * (y0 - y) - (x0 - x) * (y1 - y0)) / chord for x, y in ev["moves"][:-1]
    )
    assert max_dev > 2.0, ev["moves"]
    assert 40 <= ev["up"] - ev["down"] <= 400, "button held like a finger press"
    assert tool._mouse_xy is not None


def _events_with_pointer_far_away(tool: WebUseTool, server: str) -> str:
    """Load ``/events`` with the pointer far from its (scrolled-away) button; return the tree."""
    tree = tool.go_to_url(f"{server}/events")
    tool._page.mouse.move(5, 5)
    tool._mouse_xy = (5.0, 5.0)
    _main(tool, "ev.moves = []")
    return tree


def test_hover_glides_without_pressing(tool, server):
    """action="hover" moves onto the element and presses nothing."""
    button_id = _find_id(_events_with_pointer_far_away(tool, server), 'button "Press me"')
    tool.click(button_id, action="hover")
    ev = _ev(tool)
    assert ev["clicked"] == 0 and ev["down"] == 0
    assert len(ev["moves"]) >= 6


def test_typing_has_uneven_cadence_and_correct_text(tool, server):
    """Keystroke intervals vary and pause at spaces; the value is exact."""
    box_id = _find_id(tool.go_to_url(f"{server}/events"), 'textbox "Name"')
    text = "hello human world"
    tool.type_text(box_id, text)
    assert tool._page.evaluate("document.getElementById('box').value") == text
    keys = _ev(tool)["keys"]
    # Control+a and Backspace precede the text.
    typed = keys[-len(text):]
    gaps = [b - a for a, b in zip(typed, typed[1:])]
    assert statistics.pstdev(gaps) > 5, "not a metronome"
    # Playwright waits *after* each key, so the inter-word pause is the
    # gap following the space: 90-260 ms versus 35-115 ms per letter.
    after_space = [gaps[i] for i, ch in enumerate(text[:-1]) if ch == " "]
    after_letter = [gaps[i] for i, ch in enumerate(text[:-1]) if ch != " "]
    assert min(after_space) >= 80
    # The median, not the max: on a busy host a single keystroke's CDP
    # round trip can add 80 ms (195 ms seen once under a full parallel
    # test run) without changing the cadence being checked.
    assert statistics.median(after_letter) <= 150


def test_type_text_with_enter_submits_after_a_pause(tool, server):
    """press_enter waits a moment, then submits."""
    box_id = _find_id(tool.go_to_url(f"{server}/events"), 'textbox "Name"')
    _main(
        tool,
        "document.getElementById('box').addEventListener('keydown',"
        " e => { if (e.key === 'Enter') ev.enter = performance.now(); })",
    )
    tool.type_text(box_id, "go", press_enter=True)
    ev = _ev(tool)
    # keys[-1] is the Enter keydown itself; keys[-2] is the last letter.
    assert abs(ev["enter"] - ev["keys"][-1]) < 5
    assert ev["enter"] - ev["keys"][-2] >= 150


def test_scroll_wheels_in_uneven_notches(tool, server):
    """Wheel deltas vary around the nominal step and the page really scrolls."""
    tool.go_to_url(f"{server}/events")
    tool.scroll("down", 4)
    ev = _ev(tool)
    assert len(ev["wheels"]) == 4
    assert all(240 <= d <= 360 for d in ev["wheels"])
    assert len(set(ev["wheels"])) > 1
    assert tool._page.evaluate("scrollY") > 0
    tool.scroll("up", 2)
    assert _ev(tool)["wheels"][-1] < 0


def _plain_action_noted(
    calls: list[dict[str, object]], gate: threading.Event, frame_locals: dict[str, object]
) -> bool:
    """Log a ``_driver_call`` and open *gate* as the plain click or hover is issued.

    A *matching* of :class:`Pause`, bound with ``partial``; the call goes on.
    """
    calls.append(frame_locals)
    call = frame_locals["call"]
    if (
        isinstance(call, functools.partial)
        and call.func.__name__ in ("click", "hover")
        and call.keywords.get("position") is None
    ):
        gate.set()
    return False


def _human_click_falls_back(
    tool: WebUseTool, locator: object, release: str, hover_only: bool = False
) -> None:
    """Run ``_human_click`` on *locator* of the covered page: it must end in the plain action.

    *release* (JavaScript) takes away what keeps the element from the
    positioned action.  The page runs it once the server's gate opens,
    which is when the plain, unpositioned action is issued: whatever
    the machine's load, the cover is there for everything before it.
    """
    calls: list[dict[str, object]] = []
    gate = _gate()
    gate.clear()
    tool._page.evaluate(_ON_GATE % release)
    noted_plain = functools.partial(_plain_action_noted, calls, gate)
    with Pause(WebUseTool._driver_call.__code__, noted_plain):
        tool._human_click(locator, hover_only=hover_only)
    last = calls[-1]["call"]
    assert isinstance(last, functools.partial) and last.keywords.get("position") is None, calls
    assert tool._page.evaluate("window.released") == "open", "released before the plain action"


def test_click_falls_back_when_the_glided_point_is_covered(tool, server):
    """A point that receives no events within 5 s yields to the plain click.

    An overlay covers the button until the plain click is issued: the
    hover onto the glided point times out (5 s, started once the
    renderer probe and the glide are done), the plain click's own
    actionability wait then sees the overlay go away and lands.

    The point was tried with a ``trial`` click, which the driver carries
    out as a real press that its listener keeps from the page.  Where the
    overlay went as the trial's 5 s ended, the timeout withdrew that
    listener in the middle of the press and the rest of it reached the
    page: the button was clicked, took its new name, and the plain click
    then looked 30 s for the old one.  A hover ended in its middle is a
    move of the pointer.  (The race is the browser's own, between the
    press on its way to the page and the withdrawal: seen once in a full
    parallel run and once in 40 runs of this page at a time, it cannot
    be staged, so the button counts its clicks.)
    """
    tool.go_to_url(f"{server}/covered")
    locator = tool._page.get_by_role("button", name="covered")
    start = time.monotonic()
    _human_click_falls_back(tool, locator, "() => document.getElementById('o').remove()")
    assert tool._page.evaluate("document.getElementById('b').textContent") == "done 1"
    assert 5 <= time.monotonic() - start < 30
    # Same for a hover: cover the button again, the positioned hover
    # times out and the plain hover lands once the overlay is gone.
    # The button is looked for by its id here.  The pointer rests on it
    # since the glide, so the browser tells it that it is hovered the
    # moment the overlay goes, and it has its new name by then: a plain
    # hover that had not found the button yet looked 30 s for the name
    # "covered" (2 of 3 runs on a machine at rest).
    tool._page.evaluate(
        "() => { const o = document.createElement('div'); o.id = 'o2';"
        " o.style.cssText = 'position:absolute;left:0;top:0;width:400px;height:100px';"
        " document.body.append(o);"
        " document.getElementById('b').textContent = 'covered';"
        " document.getElementById('b').onmouseover = () =>"
        " document.getElementById('b').textContent = 'hovered'; }"
    )
    start = time.monotonic()
    _human_click_falls_back(
        tool,
        tool._page.locator("#b"),
        "() => document.getElementById('o2').remove()",
        hover_only=True,
    )
    assert tool._page.evaluate("document.getElementById('b').textContent") == "hovered"
    assert 5 <= time.monotonic() - start < 30


def test_glide_failure_falls_back_to_plain_click(tool, server):
    """A Playwright error while gliding still ends in a click.

    The button is hidden until the plain click is issued:
    ``scroll_into_view_if_needed`` gives up after the 10 s page-read
    timeout (a Playwright error), and the plain click's 30 s wait then
    catches the button becoming visible.
    """
    tool.go_to_url(f"{server}/covered")
    tool._page.evaluate(
        "() => { document.getElementById('o').remove();"
        " document.getElementById('b').hidden = true; }"
    )
    locator = tool._page.get_by_role("button", name="covered", include_hidden=True)
    start = time.monotonic()
    _human_click_falls_back(tool, locator, "() => { document.getElementById('b').hidden = false; }")
    assert tool._page.evaluate("document.getElementById('b').textContent") == "done 1"
    assert 10 <= time.monotonic() - start < 40


def test_mouse_path_shape_and_typing_chunks():
    """Pure helpers: Bezier waypoints end on target; chunks rebuild the text."""
    path = web_stealth.mouse_path((0.0, 0.0), (400.0, 100.0))
    assert path[-1] == (400.0, 100.0)
    assert 6 <= len(path) <= 24
    assert web_stealth.mouse_path((10.0, 10.0), (10.4, 10.2)) == [(10.4, 10.2)]
    chunks = web_stealth.typing_chunks("a  b c")
    assert "".join(c for c, _ in chunks) == "a  b c"
    assert all(90 <= d <= 260 for c, d in chunks if c == " ")
    assert all(35 <= d <= 115 for c, d in chunks if c != " ")
    assert web_stealth.typing_chunks("") == []
    assert web_stealth.typing_duration_secs([("ab", 100), (" ", 200)]) == 0.4
    assert all(
        8 <= web_stealth.press_hold_secs(web_stealth.PERIMETERX_CHECK) <= 10 for _ in range(20)
    )
    assert all(
        0.06 <= web_stealth.press_hold_secs(web_stealth.CLOUDFLARE_CHALLENGE) <= 0.14
        for _ in range(20)
    )
    tx, ty = web_stealth.hold_tremor(100.0, 50.0)
    assert abs(tx - 100.0) <= 1.5 and abs(ty - 50.0) <= 1.5


@pytest.mark.timeout(120)
def test_sync_api_fails_fast_once_the_driver_has_exited(caplog):
    """Every sync API call after the driver process exits raises at once.

    Unguarded, only the first call after the exit fails (its request dies
    with the closed pipe) and every later one busy-spins forever on the
    finished dispatcher greenlet (``BrowserContext.close`` hung 900 s in
    the 2026-10-25 full-suite run).  Its own thread: a sync Playwright is
    one per thread and the module's tool already owns this one.

    The call given up when the dispatcher finishes under it leaves asyncio
    nothing to report: its task had failed with the closed pipe, and the
    collection of that task logged ``Task exception was never retrieved``
    in whichever test was running by then.
    """
    api = web_stealth.playwright_api()
    errors: list[BaseException] = []
    elapsed: list[float] = []

    def body() -> None:
        pw = api.sync_playwright().start()
        try:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto("data:text/html,<h1>x</h1>")
            assert page.evaluate("1 + 1") == 2
            os.kill(pw._impl_obj._connection._transport._proc.pid, signal.SIGKILL)
            time.sleep(0.3)
            with pytest.raises(Exception, match="closed|exited"):
                page.evaluate("1")
            started = time.monotonic()
            for call in (browser.close, page.title, page.context.close):
                with pytest.raises(api.Error, match=web_stealth.DRIVER_EXITED_MESSAGE):
                    call()
            elapsed.append(time.monotonic() - started)
        finally:
            pw.stop()

    def run() -> None:
        try:
            body()
        except BaseException as exc:  # noqa: BLE001 - reported in the test thread
            errors.append(exc)

    gc.collect()  # what earlier tests left is not this one's to report
    with caplog.at_level(logging.ERROR, logger="asyncio"):
        thread = threading.Thread(target=run, name="dead-driver-sync-api", daemon=True)
        thread.start()
        thread.join(60)
        assert not thread.is_alive(), "a sync API call hung on the dead driver"
        gc.collect()
    if errors:
        raise errors[0]
    assert elapsed and elapsed[0] < 5
    assert [record.getMessage() for record in caplog.records] == []


# ---------------------------------------------------------------------------
# 3. Challenge pages
# ---------------------------------------------------------------------------


def test_cloudflare_style_challenge_is_waited_out(tool, server):
    """An interstitial that clears on its own yields the real page, no note."""
    # Launches the browser when this test is the module's first in its
    # process: the clock is for the challenge, and a launch alone took
    # most of the 12 s on a machine busy with other tests.
    tool.go_to_url(f"{server}/inert")
    start = time.monotonic()
    tree = tool.go_to_url(f"{server}/challenge/{time.time_ns()}")
    assert tree.startswith("Page: Real content")
    assert "Note:" not in tree
    assert time.monotonic() - start < 12


def test_persistent_block_is_reported_with_a_note(tool, server):
    """An interstitial that never clears is described plainly to the agent."""
    tool.go_to_url(f"{server}/inert")  # launches the browser when this test runs alone
    start = time.monotonic()
    tree = tool.go_to_url(f"{server}/blocked")
    elapsed = time.monotonic() - start
    first = tree.splitlines()[0]
    assert first.startswith("Note: 127.0.0.1:") and "(Cloudflare challenge)" in first
    assert "show_browser()" in first
    assert "Page: Just a moment..." in tree
    assert 12 <= elapsed < 40


def _asked_for(path: str) -> bool:
    """Whether the probe server was asked for *path* (with its query) by now."""
    return _Handler.counts.hits(path) > 0


def _next_hop_lands(landed: list[bool], hops: int, frame_locals: dict[str, object]) -> bool:
    """Have the page's next navigation land as a read is about to fetch its result.

    A *matching* of :class:`Pause` on ``_cdp_call``, bound with ``partial``;
    the call goes on.  The call that carries ``JSHandle.json_value`` is the
    one ``_read_page`` makes right after ``_wait_for_function`` resolved on
    a document.  That document's gate opens here, and the call goes on once
    the server was asked for what the next document fetches as it starts
    (``/here``): the next document is committed, and the context of the
    handle is gone.  *landed* gets one entry per such call, whether a
    navigation landed under it.  The last document, ``/chain/0``, has no gate.
    """
    if not any(getattr(value, "__name__", "") == "json_value" for value in frame_locals.values()):
        return False
    left = hops - len(landed)
    if left > 0:
        _gate(f"/gate?at=/chain/{left}").set()
    here = functools.partial(_asked_for, f"/here?at=/chain/{left - 1}")
    landed.append(left > 0 and wait_for(here, 20))
    return False


def _read_while_navigating(tool: WebUseTool, server: str, hops: int) -> None:
    """Read ``/chain/<hops>`` in one ``_read_page`` call, a navigation landing under each attempt.

    The read resolves a handle on every document of the chain, and answers
    from the last: the others were gone before their value was fetched.
    It reads an array: a string travels with its handle, and is not fetched.
    """
    for hop in range(1, hops + 1):
        _gate(f"/gate?at=/chain/{hop}").clear()
    tool.go_to_url(f"{server}/chain/{hops}")
    landed: list[bool] = []
    staged = functools.partial(_next_hop_lands, landed, hops)
    with Pause(web_use_tool._cdp_call.__code__, staged):
        read = tool._read_page(tool._page, "() => [location.pathname]")
    assert landed == [True] * hops + [False], landed
    assert read == ["/chain/0"]


def test_page_read_survives_a_navigation_landing_under_it(tool, server):
    """A page that navigates itself during a read is read again on the new document.

    Cloudflare's challenge reloads the real page on its own once its checks
    pass.  When that landed between ``wait_for_function`` resolving and
    ``json_value`` fetching the result, ``go_to_url`` answered ``Error
    navigating to https://journals.sagepub.com/: JSHandle.json_value:
    Execution context was destroyed``.  The navigation of ``/chain/1`` to
    ``/chain/0`` is staged in that gap (:func:`_next_hop_lands`).
    """
    _read_while_navigating(tool, server, hops=1)


def test_page_read_survives_a_chain_of_navigations(tool, server):
    """A page that navigates twice in a row under a read is still read.

    The live journals.sagepub.com run of 2026-09-30 destroyed the context
    of the re-read too (the challenge reloaded into the real page, which
    redirected once more), so a single repeat was not enough: ``go_to_url``
    answered the same ``Execution context was destroyed`` error.  Each hop
    of ``/chain/2`` -> ``/chain/1`` -> ``/chain/0`` lands in the gap before
    the ``json_value`` of one attempt of the same read; with a single
    repeat the read fails.
    """
    _read_while_navigating(tool, server, hops=2)


def test_turnstile_checkbox_is_ticked_like_a_person(tool, server):
    """The interactive "Verify you are human" box is found in the widget frame and pressed.

    The widget origin is Cloudflare's, so the test answers that request
    itself with a checkbox page; everything else — frame discovery, the
    curved approach, the held press, the page's reaction — is real.
    """
    tool.go_to_url(f"{server}/inert")
    tool._context.route("https://challenges.cloudflare.com/**", _serve_turnstile_widget)
    try:
        start = time.monotonic()
        tree = tool.go_to_url(f"{server}/turnstile")
    finally:
        tool._context.unroute("https://challenges.cloudflare.com/**")
    assert tree.startswith("Page: Real content"), tree[:300]
    assert "Note:" not in tree
    assert time.monotonic() - start < 2 * 12 + 10


def test_turnstile_checkbox_is_ticked_once(tool, server):
    """A box whose verdict takes 5 s is not ticked again while it waits.

    A second click on a checked box unticks it and throws the verdict
    away; the tool ticks Turnstile once and waits.
    """
    tool.go_to_url(f"{server}/inert")  # launches the browser: ``_context`` is None before
    tool._context.route("https://challenges.cloudflare.com/**", _serve_slow_turnstile_widget)
    start = time.monotonic()
    try:
        tree = tool.go_to_url(f"{server}/turnstile")
    finally:
        tool._context.unroute("https://challenges.cloudflare.com/**")
    elapsed = time.monotonic() - start
    assert tree.startswith("Page: Real content"), tree[:300]
    assert 5 <= elapsed < 2 * 12 + 10, elapsed


def test_turnstile_verdict_posted_to_a_slow_origin_is_waited_for(tool, server):
    """The content answering the challenge's POST more than 10 s later still loads.

    Once its box is ticked, Cloudflare's challenge POSTs its form back to
    the site.  worldwide.espacenet.com took 10-11 s to answer that POST on
    19 Dec 2026, and the check for the challenge, a page read bounded at
    10 s, waited on the document still to come: ``go_to_url`` answered
    ``Error navigating to ...: Timeout 10000ms exceeded`` in 2 of 3 fresh
    sessions instead of the page.
    """
    tool.go_to_url(f"{server}/inert")
    tool._context.route("https://challenges.cloudflare.com/**", _serve_turnstile_widget)
    try:
        tree = tool.go_to_url(f"{server}/turnstile?post=1&then=/turnstile-slow")
    finally:
        tool._context.unroute("https://challenges.cloudflare.com/**")
    assert tree.startswith("Page: Real content"), tree[:300]
    assert "Note:" not in tree


def test_turnstile_is_not_ticked_when_the_widget_shows_no_box(tool, server):
    """Without a checkbox in the widget frame nothing is pressed and the block is reported."""
    tool.go_to_url(f"{server}/inert")

    def spinner(route) -> None:
        route.fulfill(status=200, content_type="text/html", body="<body>Verifying...</body>")

    tool._context.route("https://challenges.cloudflare.com/**", spinner)
    try:
        tree = tool.go_to_url(f"{server}/turnstile")
    finally:
        tool._context.unroute("https://challenges.cloudflare.com/**")
    assert tree.splitlines()[0].startswith("Note:") and "(Cloudflare challenge)" in tree
    assert tool._frame_checkbox("challenges.cloudflare.com") is None


def test_press_and_hold_bar_is_held_like_a_person(tool, server):
    """HUMAN's "Press & Hold" bar is pressed in its iframe and held for seconds.

    The page is the walmart.com/blocked layout; its bar counts a hold of
    5 s or more and the page then loads the content, reporting how long
    the button was down and how often the pointer moved meanwhile (a
    resting hand drifts; a pointer frozen on one pixel is a script).
    """
    tool.go_to_url(f"{server}/inert")  # launches the browser when this test runs alone
    start = time.monotonic()
    tree = tool.go_to_url(f"{server}/press-hold?need=1")
    assert tree.startswith("Page: Real content"), tree[:300]
    assert "Note:" not in tree
    result = parse_qs(urlparse(tool._page.url).query)
    held_ms = int(result["ms"][0])
    assert 8000 <= held_ms < 11000, held_ms
    assert int(result["moves"][0]) >= 10, result
    assert time.monotonic() - start < 12 + 10 + 10


def test_stop_during_a_held_press_releases_the_button(tool, server):
    """A Stop landing while the challenge widget is held lets the button go.

    The release was reached only when the hold ran to its end: the page
    kept the button down for whatever tool call came next.
    """
    tool.go_to_url(f"{server}/events")
    stopping = functools.partial(_stop_in, threading.get_ident())
    with Pause(web_stealth.hold_tremor.__code__, stopping), pytest.raises(ToolCallInterrupted):
        tool._press_at({"x": 300.0, "y": 300.0, "width": 40.0, "height": 40.0}, 5.0)
    ev = _ev(tool)
    assert ev["down"] > 0, "the press never went down"
    assert ev["up"] >= ev["down"], "the mouse button was left pressed"


def _close(page, _entry) -> bool:
    """A :class:`Pause` hook: close *page* at the entry of the hooked function."""
    page.close()
    return False


def test_a_press_on_a_page_that_closes_raises_what_cut_it_short(tool, server):
    """The release of a press whose page closed fails quietly: the hold's own error is raised."""
    tool.go_to_url(f"{server}/events")
    page = tool._page
    tool._page = closing = tool._context.new_page()
    error = web_stealth.playwright_api().Error
    try:
        with Pause(web_stealth.hold_tremor.__code__, functools.partial(_close, closing)):
            with pytest.raises(error, match=r"^Mouse\.move: "):
                tool._press_at({"x": 300.0, "y": 300.0, "width": 40.0, "height": 40.0}, 5.0)
    finally:
        tool._page = page
        if not closing.is_closed():  # the press failed before the hook closed it
            closing.close()


def test_press_and_hold_two_step_variant_is_pressed_again(tool, server):
    """A bar that asks to "press again when prompted" gets a second hold, not a note.

    The second hold comes only after the bar has stayed showing for 5 s
    after the first (a cleared bar reloads the page within ~2 s; pressing
    inside that window threw away a real pass).
    """
    tool.go_to_url(f"{server}/inert")  # launches the browser when this test runs alone
    start = time.monotonic()
    tree = tool.go_to_url(f"{server}/press-hold?need=2")
    assert tree.startswith("Page: Real content"), tree[:300]
    elapsed = time.monotonic() - start
    assert 2 * 8 + 5 <= elapsed < 2 * 12 + 2 * 10 + 10, elapsed


def test_press_and_hold_gives_up_after_two_holds(tool, server):
    """A bar that keeps asking is held twice at most, then the page is reported."""
    tool.go_to_url(f"{server}/inert")  # launches the browser when this test runs alone
    start = time.monotonic()
    tree = tool.go_to_url(f"{server}/press-hold?need=3")
    elapsed = time.monotonic() - start
    first = tree.splitlines()[0]
    assert first.startswith("Note:") and "(PerimeterX press-and-hold check)" in first, first
    assert "show_browser()" in first
    # Two holds of 8-10 s, 5 s apart, then the 12 s verdict wait; the note
    # states the time actually spent, not the nominal 12 s.
    assert 2 * 8 + 5 + 12 <= elapsed < 2 * 10 + 5 + 12 + 2 * 12, elapsed
    match = re.search(r"did not clear within (\d+)s", first)
    assert match is not None, first
    assert elapsed - 6 <= int(match.group(1)) <= elapsed, (first, elapsed)
    assert "Page: Robot or human?" in tree


def test_press_and_hold_page_without_a_bar_is_reported(tool, server):
    """The block page without its widget (nothing to press) is waited out and reported."""
    tool.go_to_url(f"{server}/inert")  # launches the browser when this test runs alone
    start = time.monotonic()
    tree = tool.go_to_url(f"{server}/press-hold-bare")
    elapsed = time.monotonic() - start
    first = tree.splitlines()[0]
    assert first.startswith("Note:") and "(PerimeterX press-and-hold check)" in first, first
    assert tool._challenge_widget(web_stealth.PERIMETERX_CHECK) is None
    assert 12 <= elapsed < 40, elapsed
    # The empty ``#px-captcha`` placeholder that content pages carry (too
    # narrow or too short to be the bar) is not a widget either; other
    # vendors' pages have nothing to press at all.
    for size in ("w=30&h=100", "w=300&h=10"):
        tool._page.goto(f"{server}/press-hold?{size}", wait_until="domcontentloaded")
        assert tool._challenge_widget(web_stealth.PERIMETERX_CHECK) is None, size
    tool._page.goto(f"{server}/press-hold", wait_until="domcontentloaded")
    box = _widget_box(tool)
    assert box is not None and box["width"] == 300 and box["height"] == 100, box
    assert tool._challenge_widget("Akamai block") is None
    assert web_stealth.widget_presses(web_stealth.PERIMETERX_CHECK) == 2
    assert web_stealth.widget_presses(web_stealth.CLOUDFLARE_CHALLENGE) == 1
    assert web_stealth.widget_presses(web_stealth.ANUBIS_CHECK) == 0


def _widget_box(tool: WebUseTool) -> dict[str, float] | None:
    """Poll the press-and-hold target for up to 10 s (its frame renders late)."""
    deadline = time.monotonic() + 10
    while True:
        box = tool._challenge_widget(web_stealth.PERIMETERX_CHECK)
        if box is not None or time.monotonic() >= deadline:
            return box
        time.sleep(0.2)


def test_press_and_hold_button_narrower_than_its_widget_is_held(tool, server):
    """fiverr's layout: the hold lands on the button, not the middle of ``#px-captcha``.

    The widget's visible frame (in a closed shadow root, after hidden
    honeypot copies) is 900 px wide and its button 200 px at the left
    edge.  Holding the middle of the element, as the tool did until
    30 Oct 2026, lands on empty frame and the page never clears.
    """
    tool.go_to_url(f"{server}/inert")  # launches the browser when this test runs alone
    start = time.monotonic()
    tree = tool.go_to_url(f"{server}/press-hold-wide?need=1")
    assert tree.startswith("Page: Real content"), tree[:300]
    assert "Note:" not in tree
    result = parse_qs(urlparse(tool._page.url).query)
    assert 8000 <= int(result["ms"][0]) < 11000, result
    assert int(result["moves"][0]) >= 10, result
    assert time.monotonic() - start < 12 + 10 + 10


def _live_frame_handles(tool: WebUseTool) -> int:
    """Count the element handles the driver keeps alive for the tool's browser."""
    objects = tool._page._impl_obj._connection._objects.values()
    return sum(getattr(obj, "_type", None) == "ElementHandle" for obj in objects)


def test_press_and_hold_target_is_the_visible_frames_button(tool, server):
    """The target is the visible copy's button: not the element, a decoy or a hidden copy."""
    tool.go_to_url(f"{server}/inert")  # launches the browser when this test runs alone
    tool._page.goto(f"{server}/press-hold-wide", wait_until="domcontentloaded")
    widget = tool._read_page(tool._page, web_stealth.PRESS_AND_HOLD_BOX_JS)[0]
    assert widget["width"] == 900, widget
    box = _widget_box(tool)
    assert box is not None, widget
    # A poll keeps none of the frame handles it read the boxes through
    # (five frames a poll here, the widget polled for as long as it shows).
    handles = _live_frame_handles(tool)
    assert tool._challenge_widget(web_stealth.PERIMETERX_CHECK) == box
    assert _live_frame_handles(tool) == handles
    assert abs(box["x"] - widget["x"]) < 1 and abs(box["y"] - widget["y"]) < 1, (box, widget)
    assert (box["width"], box["height"]) == (200, 100), box
    # Every point the old press drew from (35-65 % of the element) misses it.
    assert box["x"] + box["width"] < widget["x"] + 0.35 * widget["width"]
    # While every copy is hidden nothing is pressed, though the element
    # itself is bar-sized: whether the copies have no box
    # (``display:none``) or keep theirs (``visibility:hidden``, S17/F3).
    for hide in ("display:none", "visibility:hidden"):
        tool._page.goto(f"{server}/press-hold-wide?shown=0&hide={hide}", wait_until="load")
        assert tool._read_page(tool._page, web_stealth.PRESS_AND_HOLD_BOX_JS)
        copies: list = []
        deadline = time.monotonic() + 10
        while len(copies) < 4 and time.monotonic() < deadline:
            # A sync-API call, not a sleep: ``frames`` changes only as the
            # driver's events are dispatched, which happens inside calls.
            tool._page.wait_for_timeout(100)
            copies = [f for f in tool._page.frames if f.parent_frame is not None]
        assert len(copies) == 4, copies
        assert tool._challenge_widget(web_stealth.PERIMETERX_CHECK) is None, hide
    # Among copies hidden with ``visibility:hidden`` the target is still the
    # visible copy's button, below the three boxes those keep.
    tool._page.goto(f"{server}/press-hold-wide?hide=visibility:hidden", wait_until="load")
    widget = tool._read_page(tool._page, web_stealth.PRESS_AND_HOLD_BOX_JS)[0]
    box = _widget_box(tool)
    assert box is not None, widget
    assert abs(box["x"] - widget["x"]) < 1, (box, widget)
    assert abs(box["y"] - widget["y"] - 3 * 102) < 1, (box, widget)
    assert (box["width"], box["height"]) == (200, 100), box


def _widget_frame(tool: WebUseTool):
    """The visible frame of the accessible press-and-hold page (the last copy)."""
    return [f for f in tool._page.frames if f.parent_frame is not None][-1]


def test_press_and_hold_bar_is_held_not_the_accessibility_icon(tool, server):
    """walmart's layout of 22 Nov 2026: the bar is held, not the "Accessible challenge" icon.

    The icon is the first button of the widget's frame and exactly as
    wide as the smallest box taken for a bar, so the first usable button
    was the icon: it was held for 8-10 s, the widget went into its
    accessible flow and walmart.com stayed blocked.  The target is the
    largest button of the frame.
    """
    tool.go_to_url(f"{server}/inert")  # launches the browser when this test runs alone
    tool._page.goto(f"{server}/press-hold-accessible", wait_until="load")
    widget = tool._read_page(tool._page, web_stealth.PRESS_AND_HOLD_BOX_JS)[0]
    assert (widget["width"], widget["height"]) == (288, 102), widget
    box = _widget_box(tool)
    assert box is not None, widget
    assert (box["width"], box["height"]) == (238, 100), box
    assert abs(box["x"] - widget["x"] - 49) < 1, (box, widget)
    assert abs(box["y"] - widget["y"] - 1) < 1, (box, widget)
    # The icon comes first in the frame and passes for a bar by its size alone.
    icon = _widget_frame(tool).get_by_role("button").first.bounding_box()
    assert icon is not None and (icon["width"], icon["height"]) == (40, 40), icon
    assert web_stealth._usable_box(icon, widget)
    tree = tool.go_to_url(f"{server}/press-hold-accessible?need=1")
    # The page clears only when the icon was never pressed.
    assert tree.startswith("Page: Real content"), tree[:300]
    assert "Note:" not in tree
    # The bar was full after 5 s and said so: the hold was its drawn 8-10 s.
    held_ms = int(parse_qs(urlparse(tool._page.url).query)["ms"][0])
    assert 8000 <= held_ms < 11000, held_ms


def test_press_and_hold_bar_is_held_until_it_is_full(tool, server):
    """A bar that fills more slowly than the drawn hold is held until it says it is full.

    walmart's bar took 8.5 s and 9.2 s to fill on 22 Nov 2026 and the
    hold is drawn from 8-10 s: let go before it is full, the hold is a
    failed attempt.  Here the bar needs 11.5 s; the hold lasts that long
    and a moment more (a person sees the bar say so first), and that one
    hold clears the page.
    """
    tool.go_to_url(f"{server}/inert")  # launches the browser when this test runs alone
    start = time.monotonic()
    tree = tool.go_to_url(f"{server}/press-hold-accessible?need=1&fill=11500")
    elapsed = time.monotonic() - start
    assert tree.startswith("Page: Real content"), tree[:300]
    assert "Note:" not in tree
    held_ms = int(parse_qs(urlparse(tool._page.url).query)["ms"][0])
    assert 11500 + 200 <= held_ms < 11500 + 3000, held_ms
    # One hold: a second one starts 5 s after the first and takes 8 s more.
    assert elapsed < 26, elapsed


def test_press_and_hold_bar_that_never_says_full_is_let_go(tool, server):
    """A bar that shows nothing new while held is let go 6 s after the drawn hold."""
    extra_ms = web_stealth.BAR_FILL_EXTRA_SECS * 1000
    assert extra_ms == 6000
    tree = tool.go_to_url(f"{server}/press-hold-accessible?need=1&quiet=1")
    assert tree.startswith("Page: Real content"), tree[:300]
    held_ms = int(parse_qs(urlparse(tool._page.url).query)["ms"][0])
    assert 8000 + extra_ms <= held_ms < 10000 + extra_ms + 1500, held_ms


def test_bar_full_check_follows_the_text_of_the_bars_frame(tool, server):
    """The check says "still filling" only while the frame shows what it showed at first."""
    tool.go_to_url(f"{server}/inert")  # launches the browser when this test runs alone
    # A Turnstile box is a click: nothing fills.
    assert tool._bar_full(web_stealth.CLOUDFLARE_CHALLENGE) is None
    # No widget, nothing to watch: the hold is its drawn length.
    tool._page.goto(f"{server}/press-hold-bare", wait_until="load")
    assert tool._bar_full(web_stealth.PERIMETERX_CHECK) is None
    tool._page.goto(f"{server}/press-hold-accessible", wait_until="load")
    assert _widget_box(tool) is not None
    full = tool._bar_full(web_stealth.PERIMETERX_CHECK)
    assert full is not None and full() is False
    said = "() => { document.getElementById('t').textContent = 'COMPLETED, PLEASE WAIT'; }"
    _widget_frame(tool).evaluate(said)
    assert full() is True
    # A frame that is gone is not known to be filling either.
    full = tool._bar_full(web_stealth.PERIMETERX_CHECK)
    assert full is not None and full() is False
    tool._page.goto(f"{server}/inert", wait_until="load")
    assert full() is True


def _hits(path: str) -> int:
    """How often the probe server was asked for *path* (with its query) so far."""
    return _Handler.counts.hits(path)


def _site_cookies(tool: WebUseTool, server: str) -> dict[str, str]:
    """The cookies the browser holds for the probe site, by name."""
    return {c["name"]: c["value"] for c in tool._context.cookies(server)}


@pytest.fixture
def shop(tool, server, monkeypatch):
    """Yield the probe site as a shop behind HUMAN, to a browser that was never there.

    Its front page rates the visitor (:data:`_FRONT_PAGE`); the browser
    holds no cookie and nothing in the site's storage.
    """
    monkeypatch.setattr(_Handler, "front", "rates")
    tool.go_to_url(f"{server}/inert")
    tool._context.clear_cookies()
    _main(tool, "(localStorage.clear(), sessionStorage.clear())")
    _Handler.counts = _Counts()
    return server


def test_product_page_opened_cold_loads_from_the_front_page(tool, shop):
    """walmart.com, 22 Nov 2026: a product page opened cold is opened again from the front page.

    The site answers a visitor HUMAN has not rated with its check page,
    accepts no hold there and remembers the browser as checked (an
    HttpOnly cookie, storage keys).  The tool forgets what HUMAN keeps,
    lets the front page rate the browser (2 s here) and opens the page
    again: no hold, and what the site itself keeps (a login, a cart) is
    still there.
    """
    item = "/shop/item?t=cold"
    tree = tool.go_to_url(f"{shop}{item}")
    assert tree.startswith("Page: Real content"), tree[:300]
    assert "Note:" not in tree
    assert tool._page.url == f"{shop}{item}"
    # Asked for cold (sent to the check page) and once more after the front page.
    assert (_hits(item), _hits("/shop/blocked?t=cold"), _hits("/")) == (2, 1, 1)
    assert _hits("/px-pressed?t=cold") == 0
    assert _site_cookies(tool, shop) == {"_px3": "ok", "login": "user42"}
    assert _main(tool, "JSON.stringify([{...localStorage}, {...sessionStorage}])") == (
        '[{"cart":"3 items"},{"tab":"offers"}]'
    )
    # Rated now, the next product page comes at once.
    tree = tool.go_to_url(f"{shop}/shop/item?t=next")
    assert tree.startswith("Page: Real content"), tree[:300]
    assert (_hits("/shop/item?t=next"), _hits("/")) == (1, 1)


def test_check_that_is_back_after_the_front_page_is_started_over_once_more(tool, shop):
    """A check that comes back after the front page gets the front page once more.

    On walmart.com 4 of 31 product pages opened after the front page
    were still sent to the check page; here the first one is.
    """
    item = "/shop/item?t=again&lucky=2"
    tree = tool.go_to_url(f"{shop}{item}")
    assert tree.startswith("Page: Real content"), tree[:300]
    assert "Note:" not in tree
    assert (_hits(item), _hits("/")) == (3, 2)
    assert _hits("/px-pressed?t=again&lucky=2") == 0


def test_check_that_starting_over_does_not_clear_is_held(tool, shop):
    """A check the front page does not lift is held after two tries from there, as before."""
    page = "/press-hold-accessible?need=1&t=held"
    tree = tool.go_to_url(f"{shop}{page}")
    assert tree.startswith("Page: Real content"), tree[:300]
    assert "Note:" not in tree
    assert (_hits(page), _hits("/")) == (3, 2)
    assert _hits("/px-pressed?need=1&t=held") == 1


def test_site_that_checks_its_front_page_too_is_held_at_once(tool, server):
    """A front page showing the check as well is not read, and not opened a second time."""
    # The browser is up before the clock starts.  First of the module in its run, the test
    # timed the launch as well: 3.3-4.4 s of 17-20 s beside 200 busy loops, and 21.1 s once.
    tool.go_to_url(f"{server}/inert")
    _Handler.counts = _Counts()
    assert _Handler.front == "checked"
    page = "/press-hold-accessible?need=1&t=front"
    start = time.monotonic()
    tree = tool.go_to_url(f"{server}{page}")
    elapsed = time.monotonic() - start
    assert tree.startswith("Page: Real content"), tree[:300]
    assert (_hits(page), _hits("/")) == (2, 1)
    assert _hits("/px-pressed?need=1&t=front") == 1
    # The hold (8-10 s after 1.2 s of reading the bar) and two page loads.
    assert elapsed < 8 + 10 + 3, elapsed


def test_front_page_that_does_not_answer_leaves_the_check_to_be_held(tool, server, monkeypatch):
    """A front page that fails to load costs nothing more: the page is opened again and held."""
    monkeypatch.setattr(_Handler, "front", "down")
    _Handler.counts = _Counts()
    page = "/press-hold-accessible?need=1&t=down"
    tree = tool.go_to_url(f"{server}{page}")
    assert tree.startswith("Page: Real content"), tree[:300]
    # Chromium's error page for the front page can cut the reopening short, tried once more then.
    assert _hits(page) in (2, 3) and _hits("/") >= 1
    assert _hits("/px-pressed?need=1&t=down") == 1


def test_check_is_not_started_over_in_the_users_chrome_or_after_a_click(
    tool, shop, chrome, monkeypatch
):
    """Only ``go_to_url`` in the tool's own browser starts over.

    An attached Chrome's cookies are the user's, and a click's target is
    not known to be a page that can be asked for again: the check page
    is held, waited on and reported where it is, and HUMAN's marks stay.
    """
    # The check is given 2 s between its holds: what is measured is where it is met.
    monkeypatch.setattr(web_stealth, "_CHALLENGE_WAIT_SECS", 2.0)
    tree = tool.go_to_url(f"{shop}/links?to=/shop/item?t=click")
    link = re.search(r"\[(\d+)\] link \"go\"", tree)
    assert link, tree[:300]
    tree = tool.click(int(link.group(1)))
    assert tree.startswith("Note:") and "(PerimeterX press-and-hold check)" in tree, tree[:300]
    assert (_hits("/shop/item?t=click"), _hits("/")) == (1, 0)
    assert _site_cookies(tool, shop)["_pxhd"] == "remembered"
    assert tool.attach_to_chrome(chrome.url).startswith("Page:")
    tree = tool.go_to_url(f"{shop}/shop/item?t=theirs")
    assert tree.startswith("Note:") and "(PerimeterX press-and-hold check)" in tree, tree[:300]
    assert (_hits("/shop/item?t=theirs"), _hits("/")) == (1, 0)
    assert _main(tool, "localStorage.getItem('PXtest_px_hvd')") == "1"
    assert _site_cookies(tool, shop)["_pxhd"] == "remembered"


def test_front_page_and_the_cookies_forgotten_are_the_check_pages_sites():
    """The front page is the check page's site's; only HUMAN's cookies on that site go."""
    front = web_stealth.front_page_url
    blocked = "https://www.walmart.com/blocked?url=L2lwLzU2ODk5MTkxMjE=&uuid=41349a70"
    assert front(blocked, "https://www.walmart.com/ip/5689919121") == "https://www.walmart.com/"
    # A redirect to another host: that host's front page, where the check's marks are.
    assert front(blocked, "https://walmart.com/ip/5689919121") == "https://www.walmart.com/"
    assert front("http://127.0.0.1:8080/item?x=1", "http://127.0.0.1:8080/item?x=1") == (
        "http://127.0.0.1:8080/"
    )
    # Nowhere to start over from: the front page itself was asked for, or no web page shows.
    assert front("https://www.walmart.com/blocked?url=Lw==", "https://www.walmart.com/") is None
    assert front("https://www.walmart.com/", "https://WWW.walmart.com") is None
    assert front("https://www.walmart.com/?q=tv", "https://www.walmart.com/?q=tv") == (
        "https://www.walmart.com/"
    )
    assert front("chrome-error://chromewebdata/", "https://www.walmart.com/ip/1") is None
    assert front("about:blank", "https://www.walmart.com/ip/1") is None
    chosen = web_stealth.perimeterx_cookies("www.walmart.com")
    assert sorted(chosen) == ["domain", "name"]
    for name in ("_px3", "_pxvid", "_pxhd", "_pxde", "pxcts", "_pxttld", "PXu6b0qd2S_px_hvd"):
        assert chosen["name"].search(name), name
    for name in ("login", "vtc", "ak_bmsc", "apex", "expx", "cart_px"):
        assert not chosen["name"].search(name), name
    for domain in (".walmart.com", "walmart.com", "www.walmart.com", ".www.walmart.com"):
        assert chosen["domain"].search(domain), domain
    for domain in (".com", "com", "evilwalmart.com", "walmart.com.evil.org", "www.fiverr.com"):
        assert not chosen["domain"].search(domain), domain
    assert web_stealth.perimeterx_cookies("localhost")["domain"].search("localhost")
    local = web_stealth.perimeterx_cookies("127.0.0.1")["domain"]
    assert local.search("127.0.0.1") and not local.search("10.0.0.1")


@pytest.fixture
def utc_machine(monkeypatch):
    """Make this process a machine that keeps UTC and knows nothing of its address.

    Yields the file the tool remembers the address's zone in, absent.
    """
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    monkeypatch.setattr(web_stealth, "_TIMEZONE", None)
    cache = kiss_home() / "browser_timezone.json"
    saved = cache.read_bytes() if cache.exists() else None
    cache.unlink(missing_ok=True)
    try:
        yield cache
    finally:
        monkeypatch.undo()
        time.tzset()
        cache.unlink(missing_ok=True)
        if saved is not None:
            cache.write_bytes(saved)


def _browser_zone(tool: WebUseTool, server: str) -> tuple[object, object]:
    """The timezone and UTC offset (minutes) the tool's browser reports when launched now.

    The shared tool is relaunched for it (one sync Playwright driver may
    live per thread) and closed again: its next launch is the next test's.
    """
    tool.close()
    try:
        tool.go_to_url(f"{server}/inert")
        return (
            _main(tool, "Intl.DateTimeFormat().resolvedOptions().timeZone"),
            _main(tool, "new Date(2026, 0, 15).getTimezoneOffset()"),
        )
    finally:
        tool.close()


def test_browser_on_a_utc_machine_reports_the_zone_of_its_address(
    tool, server, utc_machine, monkeypatch
):
    """A cloud VM keeps UTC; its Chromium reports the zone its address is in.

    walmart.com (HUMAN) sent every product page of a browser reporting
    UTC from an address in Iowa to its check page, and served them once
    the browser reported America/Chicago (22 Nov 2026).  The zone comes
    from a lookup service -- the second one here, the first being
    rate-limited as ipapi.co was that day -- and is remembered for a day.
    """
    limited, told = "/tz?status=429&t=a", "/tz?json=Australia/Darwin&t=a"
    monkeypatch.setattr(web_stealth, "TIMEZONE_SOURCES", (server + limited, server + told))
    assert web_stealth.machine_clock_is_utc()
    assert _browser_zone(tool, server) == ("Australia/Darwin", -570)
    assert (_hits(limited), _hits(told)) == (1, 1)
    assert json.loads(utc_machine.read_text())["zone"] == "Australia/Darwin"
    # The next process asks nobody: the file knows, for a day.
    other = "/tz?zone=Europe/Paris&t=b"
    monkeypatch.setattr(web_stealth, "TIMEZONE_SOURCES", (server + other,))
    monkeypatch.setattr(web_stealth, "_TIMEZONE", None)
    assert web_stealth.browser_timezone(utc_machine) == "Australia/Darwin"
    assert _hits(other) == 0
    stale = json.loads(utc_machine.read_text())
    utc_machine.write_text(json.dumps({**stale, "at": stale["at"] - 25 * 3600}))
    assert web_stealth.browser_timezone(utc_machine) == "Australia/Darwin"  # this process knows
    monkeypatch.setattr(web_stealth, "_TIMEZONE", None)
    assert web_stealth.browser_timezone(utc_machine) == "Europe/Paris"
    assert _hits(other) == 1
    assert json.loads(utc_machine.read_text())["zone"] == "Europe/Paris"
    # A file that is not the tool's is no answer either.
    utc_machine.write_text('{"zone": "../../etc/passwd", "at": "now"}')
    monkeypatch.setattr(web_stealth, "_TIMEZONE", None)
    assert web_stealth.browser_timezone(utc_machine) == "Europe/Paris"
    assert _hits(other) == 2


def test_browser_keeps_the_zone_of_a_machine_that_has_one(tool, server, utc_machine, monkeypatch):
    """A machine with a zone of its own is somebody's: nobody is asked, the browser reports it."""
    source = "/tz?zone=Europe/Paris&t=own"
    monkeypatch.setattr(web_stealth, "TIMEZONE_SOURCES", (server + source,))
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    time.tzset()
    assert not web_stealth.machine_clock_is_utc()
    assert _browser_zone(tool, server) == ("Asia/Tokyo", -540)
    assert _hits(source) == 0 and not utc_machine.exists()
    # GMT is where people live (London in winter, Abidjan all year), not a server's default.
    for zone, is_utc in (
        ("Europe/London", False),
        ("Africa/Abidjan", False),
        ("America/Chicago", False),
        ("Etc/UTC", True),
        ("UTC", True),
    ):
        monkeypatch.setenv("TZ", zone)
        time.tzset()
        assert web_stealth.machine_clock_is_utc() is is_utc, zone


def test_utc_machine_nobody_can_place_keeps_utc(
    tool, server, utc_machine, monkeypatch, refusing_port
):
    """Without a usable answer the machine's zone stays, and nobody is asked again for a while."""
    dead = f"http://127.0.0.1:{refusing_port}/timezone"
    page, unknown, bare = "/tz?t=page", "/tz?zone=Mars/Olympus_Mons&t=x", "/tz?json=UTC&t=y"
    sources = (dead, server + page, server + unknown, server + bare)
    monkeypatch.setattr(web_stealth, "TIMEZONE_SOURCES", sources)
    assert web_stealth.browser_timezone(utc_machine) is None
    assert (_hits(page), _hits(unknown), _hits(bare)) == (1, 1, 1)
    assert not utc_machine.exists()
    assert web_stealth.browser_timezone(utc_machine) is None
    assert (_hits(page), _hits(unknown), _hits(bare)) == (1, 1, 1)
    assert _browser_zone(tool, server) == ("UTC", 0)
    # Ten minutes later the services are asked again.
    known = web_stealth._TIMEZONE
    assert known is not None and known[0] is None and 0 < known[1] - time.monotonic() <= 600
    told = "/tz?zone=America/Argentina/Buenos_Aires&t=z"
    monkeypatch.setattr(web_stealth, "TIMEZONE_SOURCES", (server + told,))
    monkeypatch.setattr(web_stealth, "_TIMEZONE", (None, time.monotonic() - 1))
    assert web_stealth.browser_timezone(utc_machine) == "America/Argentina/Buenos_Aires"
    assert web_stealth.browser_timezone() == "America/Argentina/Buenos_Aires"
    assert _hits(told) == 1


def test_a_source_that_trickles_its_answer_holds_no_launch(utc_machine, monkeypatch):
    """A zone lookup ends at its deadline however slowly a source answers.

    The timeout bounded each read, not the answer: a source that sent
    a byte every 10 ms, of its headers or of its body, held the launch
    of the browser, and of every other browser of the process behind
    it, for as long as it went on.
    """
    monkeypatch.setattr(web_stealth, "_TIMEZONE_LOOKUP_TIMEOUT_SECS", 0.5)
    for head in (b"HTTP/1.1 200 OK\r\nX-Trickle: ", b"HTTP/1.1 200 OK\r\n\r\nEurope/Paris"):
        source = socket.create_server(("127.0.0.1", 0))
        source.settimeout(30)  # the accept, should the lookup never connect
        hung_up = threading.Event()
        peer = threading.Thread(target=_trickle, args=(source, head, b" ", hung_up), daemon=True)
        peer.start()
        url = f"http://127.0.0.1:{source.getsockname()[1]}/tz"
        monkeypatch.setattr(web_stealth, "TIMEZONE_SOURCES", (url,))
        monkeypatch.setattr(web_stealth, "_TIMEZONE", None)
        started = time.monotonic()
        assert web_stealth.browser_timezone() is None
        elapsed = time.monotonic() - started
        peer.join(60)
        assert elapsed < 3.0, f"waited {elapsed:.2f}s for a 0.5s lookup"
        assert hung_up.is_set() and not peer.is_alive(), "the lookup left its connection open"


def _zone_for_a_launch(outcome: list[object]) -> None:
    """Thread body: note the zone a browser launched now gets, or the Stop that ended the call."""
    try:
        outcome.append(web_stealth.browser_timezone())
    except KeyboardInterrupt:
        outcome.append(KeyboardInterrupt)


def _innermost_is(thread: threading.Thread, code: object) -> bool:
    """Wait up to 10 s for *thread*'s innermost Python frame to run *code*."""
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        frame = sys._current_frames().get(thread.ident or -1)
        if frame is not None and frame.f_code is code:
            return True
        time.sleep(0.01)
    return False


def test_stop_reaches_a_launch_waiting_for_another_launch_to_look_the_zone_up(
    server, utc_machine, monkeypatch
):
    """A Stop ends a launch that waits for another task's zone lookup, without waiting it out.

    Two tasks launch browsers on a machine whose zone nobody has looked
    up yet: one asks the sources, the other waits for its answer.  It
    waited in the untimed acquire of a plain lock, where an injected
    Stop cannot land (the runner's mechanism, used here directly): the
    Stop was raised only once the lookup had ended, up to 3 s per source
    later.
    """
    told = "/tz?zone=Europe/Paris&t=stop"
    monkeypatch.setattr(web_stealth, "TIMEZONE_SOURCES", (server + told,))
    asked: list[object] = []
    waited: list[object] = []
    asking = threading.Thread(target=_zone_for_a_launch, args=(asked,), daemon=True)
    waiting = threading.Thread(target=_zone_for_a_launch, args=(waited,), daemon=True)
    try:
        with Pause(web_stealth._lookup_timezone.__code__, any_call) as lookup:
            asking.start()
            assert lookup.paused.wait(30), "the first launch never asked the sources"
            waiting.start()
            # The Stop lands once the second launch waits in the zone lock's
            # acquire (one that found it before that wait would end it on any
            # code, and prove nothing).
            assert _innermost_is(waiting, locked_call.__code__), "never waited for the lock"
            assert inject_async_exception(waiting.ident or -1, KeyboardInterrupt) == 1
            waiting.join(20)
            # Judged while the lookup is still held: the Stop did not wait for it.
            stopped_meanwhile = waited == [KeyboardInterrupt] and not asked and not lookup.expired
    finally:
        # Only started threads can be joined; an early failure keeps its own error.
        for started in (t for t in (asking, waiting) if t.ident is not None):
            started.join(30)
    assert not asking.is_alive() and not waiting.is_alive()
    assert stopped_meanwhile, "the Stop waited for the other launch's lookup to end"
    assert asked == ["Europe/Paris"] and _hits(told) == 1
    # The stopped launch held nothing: the next one is told at once, and asks nobody.
    assert web_stealth.browser_timezone() == "Europe/Paris" and _hits(told) == 1


def test_zone_is_known_where_it_cannot_be_remembered_in_a_file(
    server, utc_machine, monkeypatch, tmp_path
):
    """A home directory that cannot be written costs the cache, not the browser's launch.

    Neither the cache nor the file staged for it can be created there,
    and removing what was staged fails too: with a file where the
    directory should be, and in a directory this user may not enter.
    """
    told = "/tz?zone=America/Chicago&t=ro"
    monkeypatch.setattr(web_stealth, "TIMEZONE_SOURCES", (server + told,))
    (tmp_path / "file").write_text("not a directory")
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0)
    try:
        for n, parent in enumerate((tmp_path / "file", locked), start=1):
            monkeypatch.setattr(web_stealth, "_TIMEZONE", None)
            cache = parent / "browser_timezone.json"
            assert web_stealth.browser_timezone(cache) == "America/Chicago"
            assert _hits(told) == n
            # This process knows it all the same: nobody is asked again.
            assert web_stealth.browser_timezone(cache) == "America/Chicago"
            assert _hits(told) == n
    finally:
        locked.chmod(0o700)
    assert (tmp_path / "file").read_text() == "not a directory"
    if os.geteuid() != 0:  # root may write anywhere
        assert not list(locked.iterdir())


def test_anubis_proof_of_work_gets_its_longer_wait(tool, server):
    """An Anubis page that takes 16 s (more than the 12 s most vendors get) still clears."""
    tool.go_to_url(f"{server}/inert")  # launches the browser when this test runs alone
    start = time.monotonic()
    tree = tool.go_to_url(f"{server}/anubis?t={int(start)}")
    elapsed = time.monotonic() - start
    assert tree.startswith("Page: Real content"), tree[:300]
    assert "Note:" not in tree
    assert 16 <= elapsed < 45 + 10, elapsed
    assert web_stealth.challenge_wait_secs(web_stealth.ANUBIS_CHECK) == 45
    assert web_stealth.challenge_wait_secs(web_stealth.CLOUDFLARE_CHALLENGE) == 12


def test_anubis_under_a_sites_own_name_is_known_by_its_solver_script(tool, server):
    """netcup.com's check, Anubis with the site's title and wording, is waited out."""
    tool.go_to_url(f"{server}/inert")  # launches the browser when this test runs alone
    tree = tool.go_to_url(f"{server}/anubis-branded?t={time.monotonic_ns()}")
    assert tree.startswith("Page: Real content"), tree[:300]
    assert "Note:" not in tree
    vendor = web_stealth.challenge_vendor
    title, text = "Verifying that you're not a bot...", "Loading... protected by Anexia"
    folder = "/.within.website/x/cmd/anubis/static/js"
    # At the site's address or under a prefix of it, among the page's other scripts.
    netcup = f"https://www.netcup.com{folder}/main.mjs?cacheBuster=v1.27.0"
    assert vendor(title, text, netcup) == web_stealth.ANUBIS_CHECK
    forge = f"https://cdn.example/app.js https://git.example/forge{folder}/main.mjs"
    assert vendor("Dein Browser wird gepr\u00fcft!", "", forge) == web_stealth.ANUBIS_CHECK
    # Not the wording alone, Anubis' benchmark script, a mention in a query,
    # or a source that is not a URL.
    for scripts in (
        "",
        f"https://a.example{folder}/bench.mjs",
        f"https://a.example/app.js?from={folder}/main.mjs",
        f"https://[broken{folder}/main.mjs",
        f"https://a.example:bad{folder}/main.mjs",
        f"https://a.example:65536{folder}/main.mjs",
    ):
        assert vendor(title, text, scripts) is None, scripts


def test_duckduckgo_puzzle_is_answered_on_bing(tool, server):
    """DuckDuckGo's picture puzzle sends the query to Bing; with no query it is reported at once."""
    tool.go_to_url(f"{server}/inert")  # launches the browser when this test runs alone
    tool._context.route("https://html.duckduckgo.com/**", _serve_ddg_puzzle)
    tool._context.route("https://www.bing.com/**", _serve_search_results)
    try:
        tree = tool.go_to_url("https://html.duckduckgo.com/html/?q=tea+%22green%22")
    finally:
        tool._context.unroute("https://html.duckduckgo.com/**")
        tool._context.unroute("https://www.bing.com/**")
    first = tree.splitlines()[0]
    assert first.startswith("Note: DuckDuckGo answered with its picture puzzle"), first
    assert "opened on Bing instead" in first
    assert "URL: https://www.bing.com/search?q=tea+%22green%22" in tree
    # The puzzle where no query can be read from the address (a search that was POSTed).
    start = time.monotonic()
    tree = tool.go_to_url(f"{server}/ddg-puzzle")
    first = tree.splitlines()[0]
    assert first.startswith("Note: 127.0.0.1:") and "(DuckDuckGo picture puzzle)" in first, first
    assert "did not clear" not in first
    assert time.monotonic() - start < 8


def test_aws_waf_token_challenge_is_waited_out(tool, server):
    """AWS WAF's blank Challenge interstitial yields the real page, not "(empty page)".

    The 202 page has an empty title and no text at all, only the
    ``*.awswaf.com`` token script (answered here by the test's route),
    which reloads the page once its token is set; semanticscholar.org
    came back as an empty page three times in the task history when it
    was read before that.
    """
    tool.go_to_url(f"{server}/inert")  # launches the browser: ``_context`` is None before
    tool._context.route("https://*.awswaf.com/**", _serve_aws_waf_script)
    path = f"/aws-challenge?t={time.time_ns()}"
    try:
        start = time.monotonic()
        tree = tool.go_to_url(server + path)
        elapsed = time.monotonic() - start
    finally:
        tool._context.unroute("https://*.awswaf.com/**")
    assert tree.startswith("Page: Real content"), tree[:300]
    assert "Note:" not in tree and "(empty page)" not in tree
    # The interstitial was served and the content only after its 1.5 s
    # reload: the tool waited through the blank page rather than
    # returning it.
    assert _Handler.counts.challenges(path) == 2
    assert 1.5 <= elapsed < 12, elapsed
    assert web_stealth.widget_presses(web_stealth.AWS_WAF_CHALLENGE) == 0
    assert web_stealth.challenge_wait_secs(web_stealth.AWS_WAF_CHALLENGE) == 12


def test_aws_waf_captcha_puzzle_is_reported_without_pressing_begin(tool, server):
    """The puzzle page is reported after its short wait; its "Begin" button is never pressed.

    "Begin" opens a picture puzzle only a person solves, so pressing it
    would help nobody; the note tells the agent to show the browser or
    use another source, and the page's own tree follows it.
    """
    tool.go_to_url(f"{server}/inert")
    tool._context.route("https://*.awswaf.com/**", _serve_inert_script)
    try:
        start = time.monotonic()
        tree = tool.go_to_url(f"{server}/aws-captcha")
        elapsed = time.monotonic() - start
        begins = _main(tool, "window.begins")  # the page's own world, as its script sees it
    finally:
        tool._context.unroute("https://*.awswaf.com/**")
    first = tree.splitlines()[0]
    assert first.startswith("Note: 127.0.0.1:") and "(AWS WAF CAPTCHA puzzle)" in first, first
    assert "show_browser()" in first
    assert "Page: Human Verification" in tree and "Begin" in tree
    assert begins == 0
    assert 3 <= elapsed < 12, elapsed
    assert tool._challenge_widget(web_stealth.AWS_WAF_CAPTCHA) is None
    assert web_stealth.widget_presses(web_stealth.AWS_WAF_CAPTCHA) == 0
    assert web_stealth.challenge_wait_secs(web_stealth.AWS_WAF_CAPTCHA) == 3


def test_aws_waf_puzzle_after_token_challenge_gets_the_puzzles_short_wait(tool, server):
    """The token challenge handing over to the puzzle is reported ~3 s after the puzzle shows.

    A fresh profile gets the blank 202 page first (a 12 s wait), then the
    405 puzzle; the wait is re-derived from the page now showing rather
    than running the token challenge's 12 s down on a puzzle no wait
    clears.
    """
    tool.go_to_url(f"{server}/inert")
    tool._context.route("https://*.awswaf.com/**", _serve_aws_waf_script)
    path = f"/aws-challenge-captcha?t={time.time_ns()}"
    try:
        start = time.monotonic()
        tree = tool.go_to_url(server + path)
        elapsed = time.monotonic() - start
    finally:
        tool._context.unroute("https://*.awswaf.com/**")
    first = tree.splitlines()[0]
    assert first.startswith("Note:") and "(AWS WAF CAPTCHA puzzle)" in first, first
    assert "Page: Human Verification" in tree
    assert _Handler.counts.challenges(path) == 2
    # 1.5 s on the blank page, 3 s on the puzzle, some overhead -- not 12 s.
    assert 4.5 <= elapsed < 10, elapsed


def test_stack_overflow_captcha_box_is_ticked_and_the_page_passes(tool, server):
    """Stack Overflow's "Human verification" page: its reCAPTCHA box is ticked once, like Turnstile.

    The search endpoint redirected a research task to this page on
    3 Nov 2026 and the tool handed its tree over as content.  On a
    network Google rates well the tick is the whole check: the page
    submits itself and the content follows, with no note.
    """
    tool.go_to_url(f"{server}/inert")
    tool._context.route("https://www.google.com/recaptcha/**", _serve_recaptcha_frames)
    try:
        start = time.monotonic()
        tree = tool.go_to_url(f"{server}/so-nocaptcha?pass=1&t={time.time_ns()}")
        elapsed = time.monotonic() - start
    finally:
        tool._context.unroute("https://www.google.com/recaptcha/**")
    assert tree.startswith("Page: Real content"), tree[:300]
    assert "Note:" not in tree
    assert elapsed < 12, elapsed
    assert web_stealth.widget_presses(web_stealth.STACK_OVERFLOW_CAPTCHA) == 1


def test_recaptcha_box_is_ticked_after_a_turnstile_box_cleared_into_it(tool, server):
    """Each page's widget gets its own tick: Turnstile's press is not charged to reCAPTCHA's.

    Stack Overflow sits behind Cloudflare, so a search can meet the
    managed challenge first and its "Human verification" page next.
    Both boxes allow one press; the count restarts when the page gives
    way to another vendor's, or the second box would never be ticked.
    """
    tool.go_to_url(f"{server}/inert")
    tool._context.route("https://challenges.cloudflare.com/**", _serve_turnstile_widget)
    tool._context.route("https://www.google.com/recaptcha/**", _serve_recaptcha_frames)
    then = quote(f"/so-nocaptcha?pass=1&t={time.time_ns()}", safe="")
    try:
        start = time.monotonic()
        tree = tool.go_to_url(f"{server}/turnstile?then={then}")
        elapsed = time.monotonic() - start
    finally:
        tool._context.unroute("https://www.google.com/recaptcha/**")
        tool._context.unroute("https://challenges.cloudflare.com/**")
    assert tree.startswith("Page: Real content"), tree[:300]
    assert "Note:" not in tree
    assert elapsed < 2 * 12 + 10, elapsed


def test_pages_handing_over_to_each_other_run_out_of_presses(tool, server):
    """Each vendor's box is pressed once in one wait, however often the pages alternate.

    The count restarted at every hand-over and each press renewed the
    wait: a Turnstile box clearing into a reCAPTCHA box that leads back
    to it was ticked for as long as the two alternated (four rounds
    here, then content).  Turnstile's second showing is now waited out
    and reported.
    """
    tool.go_to_url(f"{server}/inert")
    tool._context.route("https://challenges.cloudflare.com/**", _serve_turnstile_widget)
    tool._context.route("https://www.google.com/recaptcha/**", _serve_recaptcha_frames)
    then = quote(f"/so-nocaptcha?pass=1&back=4&t={time.time_ns()}", safe="")
    try:
        start = time.monotonic()
        tree = tool.go_to_url(f"{server}/turnstile?then={then}")
        elapsed = time.monotonic() - start
    finally:
        tool._context.unroute("https://www.google.com/recaptcha/**")
        tool._context.unroute("https://challenges.cloudflare.com/**")
    assert tree.startswith("Note: 127.0.0.1:") and "/turnstile" in tool._page.url, tree[:300]
    assert elapsed < 3 * 12 + 10, elapsed


def test_stack_overflow_captcha_puzzle_ends_the_wait(tool, server):
    """A tick answered with the picture puzzle is reported at once, with the way out.

    From this machine's address the real box opens the puzzle within
    2 s of the tick and nothing clears it (checked 3 Nov 2026), so the
    wait ends when the puzzle shows rather than running the 12 s down;
    the box is not ticked again and the note names the puzzle and the
    ``site:stackoverflow.com`` search that finds the same questions.
    """
    tool.go_to_url(f"{server}/inert")
    tool._context.route("https://www.google.com/recaptcha/**", _serve_recaptcha_frames)
    try:
        start = time.monotonic()
        tree = tool.go_to_url(f"{server}/so-nocaptcha?pass=0&t={time.time_ns()}")
        elapsed = time.monotonic() - start
        ticks = _main(tool, "window.ticks")
        puzzle = tool._puzzle_open(web_stealth.STACK_OVERFLOW_CAPTCHA)
    finally:
        tool._context.unroute("https://www.google.com/recaptcha/**")
    first = tree.splitlines()[0]
    assert first.startswith("Note: 127.0.0.1:"), first
    assert "(Stack Overflow 'Human verification' CAPTCHA) that did not clear within" in first
    assert "picture puzzle" in first and "site:stackoverflow.com" in first
    assert "show_browser()" in first
    assert "Page: Human verification - Stack Overflow" in tree
    assert ticks == 1 and puzzle is True
    # The 1.2 s a person takes to read the box, the tick, one poll -- not 12 s.
    assert 1 <= elapsed < 8, elapsed
    assert tool._puzzle_open(web_stealth.CLOUDFLARE_CHALLENGE) is False


@pytest.mark.parametrize(
    ("path", "wording"),
    [
        ("/reddit-block", "You've been blocked by network security"),
        ("/reddit-old-block", "pardner"),
    ],
)
def test_reddit_block_page_is_reported_without_a_wait(tool, server, path, wording):
    """Reddit's 403 pages (www and old.reddit.com) are reported at once: no wait clears them.

    Reddit refuses this network's address for visitors who are not
    logged in, on every host (checked 3 Nov 2026: www, old, the
    ``.json`` API); the note says so, names the login way out, and the
    page's own tree follows -- not "did not clear within 0s".
    """
    tool.go_to_url(f"{server}/inert")  # launches the browser when this test runs alone
    start = time.monotonic()
    tree = tool.go_to_url(f"{server}{path}")
    elapsed = time.monotonic() - start
    first = tree.splitlines()[0]
    assert first.startswith("Note: 127.0.0.1:") and "(Reddit network-policy block)" in first, first
    assert "did not clear" not in first
    assert "log in to Reddit" in first and "old.reddit.com" in first and "show_browser()" in first
    assert wording in tree
    # The wait this page must not get is the 12 s of an interstitial that
    # may clear.  The page itself is read in a second, and in five on a
    # machine busy with other tests, where a bound of 4 s failed.
    assert elapsed < 10, elapsed
    assert web_stealth.challenge_wait_secs(web_stealth.REDDIT_BLOCK) == 0
    assert web_stealth.widget_presses(web_stealth.REDDIT_BLOCK) == 0


def test_cloudflare_block_page_is_asked_for_again_with_each_new_clearance(tool, server):
    """A block that Cloudflare's own script lifts is passed by opening the page again.

    medium.com and the blogs it hosts answered every fresh browser with
    the block page on 24 Dec 2026, and the tool reported it after 12 s.
    The page's script is given a clearance with which the same address
    answers the challenge; the form the ticked challenge posts gets the
    block page again, and so on to the content: three requests on new
    clearances and two boxes, as netflixtechblog.com took.  The site
    answers that form sent once more with 405, so the page is asked for
    by its address, whose fragment must not turn the request into a
    scroll.
    """
    tool.go_to_url(f"{server}/inert")  # launches the browser: ``_context`` is None before
    path = f"/cf-block/blog/{time.time_ns()}"
    tool._context.route("https://challenges.cloudflare.com/**", _serve_turnstile_widget)
    try:
        tree = tool.go_to_url(f"{server}{path}#latest")
    finally:
        tool._context.unroute("https://challenges.cloudflare.com/**")
    assert tree.startswith("Page: Real content"), tree[:300]
    assert "Note:" not in tree
    # The flow's six requests, and one more for each block page that was
    # asked for again before its script had been given a clearance.
    assert 6 <= _hits(path) <= 8


@pytest.mark.parametrize(
    ("flow", "fewest", "most"),
    [("final", 2, 2), ("bare", 1, 1), ("endless", 3, 3), ("loop", 10, 13)],
)
def test_cloudflare_block_that_stays_is_reported(tool, server, flow, fewest, most):
    """A block that stays is reported once asking again has changed nothing.

    The page is asked for again only with a clearance it was not asked
    for with yet: once when the first page's clearance changes nothing
    (justia.com), never when no clearance comes (the 5 s it is given, not
    the 12 s of a challenge), twice when the block page answers each
    time with a new clearance, six times when a challenge comes in
    between (its three to six forms are requests too).  The note names
    no check to complete, since the page has none.
    """
    tool.go_to_url(f"{server}/inert")  # launches the browser when this test runs alone
    path = f"/cf-block/{flow}/{time.time_ns()}"
    tool._context.route("https://challenges.cloudflare.com/**", _serve_turnstile_widget)
    start = time.monotonic()
    try:
        tree = tool.go_to_url(f"{server}{path}")
    finally:
        tool._context.unroute("https://challenges.cloudflare.com/**")
    elapsed = time.monotonic() - start
    first = tree.splitlines()[0]
    assert first.startswith("Note: 127.0.0.1:"), first
    assert "(Cloudflare block) that did not clear within" in first, first
    assert "no check a person could complete" in first and "show_browser()" not in first
    assert "Sorry, you have been blocked" in tree
    assert fewest <= _hits(path) <= most
    if flow == "bare":
        assert 5 <= elapsed < 12, elapsed


def test_page_quoting_the_cloudflare_block_headline_is_content(tool, server):
    """A page that quotes the block page's headline is returned as the content it is.

    On 24 Dec 2026 Google's results for a search on the wording came back
    after a wait as "www.google.com answered with a bot-protection page
    (Cloudflare block) ... Use another source": the headline and the
    vendor's name were looked for anywhere in the page's text.  Only the
    block page opens with the headline.
    """
    tree = tool.go_to_url(f"{server}/cf-block-quoted")
    assert tree.startswith('Page: Cloudflare "Sorry, you have been blocked" WAF'), tree[:300]
    assert "Note:" not in tree
    assert "No results found for Cloudflare" in tree


def test_click_waits_out_a_challenge_like_go_to_url(tool, server):
    """A click that lands on an interstitial waits it out instead of returning it.

    On 3 Nov 2026 a click on a search result returned Cloudflare's
    "Just a moment..." page after 3 s: only ``go_to_url`` settled
    challenges.  Here the link leads to a challenge that clears on its
    third request.
    """
    tree = tool.go_to_url(f"{server}/links?to=/challenge/{time.time_ns()}")
    match = re.search(r"\[(\d+)\] link \"go\"", tree)
    assert match, tree[:300]
    start = time.monotonic()
    tree = tool.click(int(match.group(1)))
    assert tree.startswith("Page: Real content"), tree[:300]
    assert "Note:" not in tree
    assert time.monotonic() - start < 12


def test_typed_submission_and_enter_report_a_block_like_go_to_url(tool, server):
    """A search typed with Enter, or Enter on a focused link, reports the block it lands on."""
    tree = tool.go_to_url(f"{server}/links?to=/reddit-block")
    match = re.search(r"\[(\d+)\] textbox \"query\"", tree)
    assert match, tree[:300]
    tree = tool.type_text(int(match.group(1)), "mobileconfig", press_enter=True)
    first = tree.splitlines()[0]
    assert first.startswith("Note:") and "(Reddit network-policy block)" in first, first
    assert "You've been blocked by network security" in tree

    tool.go_to_url(f"{server}/links?to=/reddit-block")
    tool._page.focus("#go")
    tree = tool.press_key("Enter")
    first = tree.splitlines()[0]
    assert first.startswith("Note:") and "(Reddit network-policy block)" in first, first
    # A key that navigates nowhere leaves the block page showing: it is
    # reported again, at once (Reddit's page gets no wait).
    start = time.monotonic()
    tree = tool.press_key("ArrowDown")
    assert time.monotonic() - start < 3
    assert tree.splitlines()[0].startswith("Note:") and "Reddit" in tree.splitlines()[0]


def test_semanticscholar_puzzle_is_answered_from_crossref(tool, server):
    """A semanticscholar page kept behind the AWS WAF puzzle is looked up on Crossref.

    The site answers paper and search pages from this network with the
    puzzle even for an un-automated Chrome, so after the puzzle's short
    wait the tool opens Crossref's works API for the slug's words and
    renders its JSON as a page: the note names the vendor, the terms and
    the count; the tree shows title, authors, year, venue, DOI link,
    citation count and the abstract without its JATS markup.
    """
    tool.go_to_url(f"{server}/inert")
    tool._context.route("https://*.awswaf.com/**", _serve_inert_script)
    tool._context.route("https://www.semanticscholar.org/**", _serve_aws_captcha_page)
    tool._context.route("https://api.crossref.org/**", _serve_crossref_answer)
    try:
        start = time.monotonic()
        tree = tool.go_to_url(_S2_PAPER_URL)
        elapsed = time.monotonic() - start
        title = _main(tool, "document.title")
    finally:
        tool._context.unroute("https://api.crossref.org/**")
        tool._context.unroute("https://www.semanticscholar.org/**")
        tool._context.unroute("https://*.awswaf.com/**")
    first = tree.splitlines()[0]
    assert first.startswith("Note: www.semanticscholar.org answered with a bot-protection"), first
    assert "(AWS WAF CAPTCHA puzzle)" in first and "show_browser()" in first
    assert "'Real content paper Doe Roe' was looked up on Crossref" in first, first
    assert "2 work(s) found" in first
    assert f"show_browser() and then go_to_url('{_S2_PAPER_URL}')" in first
    assert title == "Crossref: Real content paper Doe Roe"
    assert "Page: Crossref: Real content paper Doe Roe" in tree
    assert tool._page.url.startswith(
        "https://api.crossref.org/works?query.bibliographic=Real+content+paper+Doe+Roe&rows=5&"
    )
    assert 'heading "Real content paper <with> markup" [level=2]' in tree
    assert "Jane Doe, Rob Roe, The Consortium (2024). Journal of Tests" in tree
    assert 'link "https://doi.org/10.1000/real.1"' in tree
    assert "Cited by 7 (Crossref)" in tree
    assert "An abstract of the paper." in tree and "jats" not in tree
    assert 'heading "Another paper" [level=2]' in tree and "Cited by 0 (Crossref)" in tree
    assert "Begin" not in tree
    assert 3 <= elapsed < 15, elapsed


# Not covered: the one retry of a Crossref lookup that Chromium aborted with
# ``net::ERR_NETWORK_CHANGED`` (12 Nov 2026: other jobs' Docker veth links
# came and went on the box, and the bench's semanticscholar row fell back to
# the bare puzzle note).  Chromium fails a request with that error only when
# an interface of the host comes or goes while the request is in flight.  A
# route cannot abort with it (neither Playwright's abort codes nor CDP's
# ``Network.ErrorReason`` name it), and the suite cannot change the host's
# interfaces; an error raised from a replaced ``_goto`` showed the test's
# error, not Chromium's.  The lookup that succeeds is the test above, its
# ordinary failures the one below.
@pytest.mark.parametrize(
    "crossref",
    [
        lambda route: route.abort("failed"),
        lambda route: route.fulfill(
            status=503, content_type="text/html", body="<title>503</title><p>Service unavailable"
        ),
        lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body='{"status": "failed", "message-type": "validation-failure", "message": []}',
        ),
    ],
    ids=["aborted", "html-503", "not-a-works-list"],
)
def test_semanticscholar_puzzle_is_reported_when_crossref_fails(tool, server, crossref):
    """Without a Crossref works list the puzzle is reported as any other block, its page showing."""
    tool.go_to_url(f"{server}/inert")
    tool._context.route("https://*.awswaf.com/**", _serve_inert_script)
    tool._context.route("https://www.semanticscholar.org/**", _serve_aws_captcha_page)
    tool._context.route("https://api.crossref.org/**", crossref)
    try:
        tree = tool.go_to_url(_S2_PAPER_URL)
    finally:
        tool._context.unroute("https://api.crossref.org/**")
        tool._context.unroute("https://www.semanticscholar.org/**")
        tool._context.unroute("https://*.awswaf.com/**")
    first = tree.splitlines()[0]
    assert first.startswith("Note: www.semanticscholar.org answered with a bot-protection"), first
    assert "(AWS WAF CAPTCHA puzzle)" in first and "Crossref" not in first
    assert "use another source for the same information" in first
    assert "Page: Human Verification" in tree and "Begin" in tree
    assert tool._page.url == _S2_PAPER_URL


def test_semanticscholar_search_is_answered_from_crossref(tool, server):
    """A search page's query goes to Crossref as a bibliographic query for ten works."""
    tool.go_to_url(f"{server}/inert")
    tool._context.route("https://*.awswaf.com/**", _serve_inert_script)
    tool._context.route("https://www.semanticscholar.org/**", _serve_aws_captcha_page)
    tool._context.route("https://api.crossref.org/**", _serve_crossref_answer)
    try:
        tree = tool.go_to_url("https://www.semanticscholar.org/search?q=Real%20content&sort=x")
    finally:
        tool._context.unroute("https://api.crossref.org/**")
        tool._context.unroute("https://www.semanticscholar.org/**")
        tool._context.unroute("https://*.awswaf.com/**")
    first = tree.splitlines()[0]
    assert "'Real content' was looked up on Crossref" in first, first
    assert tool._page.url.startswith(
        "https://api.crossref.org/works?query.bibliographic=Real+content&rows=10&"
    )
    assert 'heading "Real content paper <with> markup" [level=2]' in tree


def test_semanticscholar_puzzle_stays_when_the_user_can_see_it(tool, chrome):
    """A page shown to the user is not swapped for Crossref: they may be solving the puzzle.

    The page is in the user's own Chrome, where they see it.
    """
    assert tool.attach_to_chrome(chrome.url).startswith("Page:")
    tool._context.route("https://*.awswaf.com/**", _serve_inert_script)
    tool._context.route("https://www.semanticscholar.org/**", _serve_aws_captcha_page)
    tool._context.route("https://api.crossref.org/**", _serve_crossref_answer)
    try:
        tree = tool.go_to_url(_S2_PAPER_URL)
    finally:
        tool._context.unroute("https://api.crossref.org/**")
        tool._context.unroute("https://www.semanticscholar.org/**")
        tool._context.unroute("https://*.awswaf.com/**")
    first = tree.splitlines()[0]
    assert "(AWS WAF CAPTCHA puzzle)" in first and "Crossref" not in first, first
    assert "Page: Human Verification" in tree and tool._page.url == _S2_PAPER_URL


def _see_in_the_browser_tab(base: Path, url: str, seen: list[bool]) -> None:
    """Add to *seen* whether the user sees a tool's page before, in and after the Browser tab."""
    tab = BrowserTabService(MemoryPrinter(), base / "tab-profile")
    web = WebUseTool(str(base / "in-tab"), work_dir=str(base), live_browser=tab)
    try:
        web.go_to_url(url)
        seen.append(web._user_sees_page())
        web.show_browser()
        seen.append(web._live and web._user_sees_page())
        web.show_browser(visible=False)
        seen.append(web._user_sees_page())
    finally:
        web.close()
        tab.shutdown()


def test_user_sees_page_in_the_browser_tab_a_window_or_their_own_chrome(
    tool, server, chrome, tmp_path, monkeypatch
):
    """The predicate behind the puzzle's stay: headed Chromium on Xvfb is not visible."""
    tool.go_to_url(f"{server}/inert")
    assert tool._user_sees_page() is False
    assert tool.attach_to_chrome(chrome.url).startswith("Page:")
    assert tool._user_sees_page() is True
    tool.close_browser()
    # A desktop, for the window: the shared Xvfb stands in for its display.
    display = web_stealth.virtual_display()
    assert display is not None
    monkeypatch.setenv("DISPLAY", display)
    tool.go_to_url(f"{server}/inert")
    assert tool._user_sees_page() is False
    tool.show_browser()
    try:
        assert not tool._live and tool._user_sees_page() is True
    finally:
        tool.show_browser(visible=False)
    assert tool._user_sees_page() is False
    # The Browser tab is another tool's, on a thread of its own: Playwright's
    # sync API runs one instance per thread.  A daemon thread, so that one
    # wedged in its browser fails the test instead of holding it.
    seen: list[bool] = []
    other = threading.Thread(
        target=_see_in_the_browser_tab, args=(tmp_path, f"{server}/inert", seen), daemon=True
    )
    other.start()
    other.join(300)
    assert not other.is_alive() and seen == [False, True, False], seen


@pytest.mark.parametrize(
    ("afterwards", "reason"),
    [
        (lambda route: route.abort("failed"), "Error"),
        (
            lambda route: route.fulfill(
                status=503, content_type="text/html", body="<title>503</title>Service unavailable"
            ),
            "HTTP 503",
        ),
    ],
    ids=["aborted", "http-503"],
)
def test_semanticscholar_puzzle_not_reopened_is_said_so(tool, server, afterwards, reason):
    """When Crossref fails and the puzzle page cannot be reopened, the note says both."""
    tool.go_to_url(f"{server}/inert")
    hits = {"n": 0}

    def puzzle_then_nothing(route) -> None:
        hits["n"] += 1
        if hits["n"] == 1:
            _serve_aws_captcha_page(route)
        else:
            afterwards(route)

    tool._context.route("https://*.awswaf.com/**", _serve_inert_script)
    tool._context.route("https://www.semanticscholar.org/**", puzzle_then_nothing)
    tool._context.route("https://api.crossref.org/**", lambda route: route.abort("failed"))
    try:
        tree = tool.go_to_url(_S2_PAPER_URL)
    finally:
        tool._context.unroute("https://api.crossref.org/**")
        tool._context.unroute("https://www.semanticscholar.org/**")
        tool._context.unroute("https://*.awswaf.com/**")
    first = tree.splitlines()[0]
    assert first.startswith("Note: www.semanticscholar.org answered with a bot-protection"), first
    assert "Crossref (api.crossref.org) gave no answer" in first
    assert f"could not be reopened afterwards ({reason})" in first, first
    assert f"Call go_to_url('{_S2_PAPER_URL}') again" in first
    assert "complete the check" not in first
    assert hits["n"] == 3  # the puzzle, then the two attempts to reopen it


def test_content_fallback_names_crossref_for_semanticscholar_pages():
    """Paper pages with a title slug and searches with a query map to Crossref, nothing else."""
    fallback = web_stealth.content_fallback
    fields = "DOI,title,author,container-title,issued,abstract,is-referenced-by-count,URL"
    assert fallback(_S2_PAPER_URL) == (
        "https://api.crossref.org/works?query.bibliographic=Real+content+paper+Doe+Roe"
        f"&rows=5&select={fields}",
        "Real content paper Doe Roe",
    )
    assert fallback(
        "https://semanticscholar.org/paper/Meta-Learning%3A-a-survey-Lee/"
        "0123456789ABCDEF0123456789abcdef01234567/"
    ) == (
        "https://api.crossref.org/works?query.bibliographic=Meta+Learning%3A+a+survey+Lee"
        f"&rows=5&select={fields}",
        "Meta Learning: a survey Lee",
    )
    assert fallback("https://www.semanticscholar.org/search?q=Differential%20Testing&sort=x") == (
        "https://api.crossref.org/works?query.bibliographic=Differential+Testing"
        f"&rows=10&select={fields}",
        "Differential Testing",
    )
    # The host is what counts: case, a port and userinfo do not change it.
    for authority in (
        "WWW.SemanticScholar.org",
        "www.semanticscholar.org:443",
        "u:p@semanticscholar.org",
    ):
        assert fallback(f"https://{authority}/search?q=Differential%20Testing") == (
            "https://api.crossref.org/works?query.bibliographic=Differential+Testing"
            f"&rows=10&select={fields}",
            "Differential Testing",
        ), authority
    assert fallback("https://www.semanticscholar.org@evil.example/search?q=x") is None
    # No words to look up: the id alone, an empty query, other pages, other hosts.
    paper_id = "0123456789abcdef0123456789abcdef01234567"
    assert fallback(f"https://www.semanticscholar.org/paper/{paper_id}") is None
    assert fallback("https://www.semanticscholar.org/search?q=%20") is None
    assert fallback("https://www.semanticscholar.org/search") is None
    assert fallback("https://www.semanticscholar.org/author/Jane-Doe/1234") is None
    assert fallback("https://www.semanticscholar.org/") is None
    assert fallback("https://api.semanticscholar.org/graph/v1/paper/search?query=x") is None
    assert fallback("https://www.google.com/search?q=semanticscholar") is None


def test_bench_verdict_tells_expected_puzzles_from_other_blocks(tool, server):
    """The bench passes a known puzzle only when Crossref answered for its vendor's puzzle."""
    spec = importlib.util.spec_from_file_location(
        "web_stealth_bench", _REPO_ROOT / "scripts" / "web_stealth_bench.py"
    )
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    tool.go_to_url(f"{server}/inert")
    tool._context.route("https://*.awswaf.com/**", _serve_inert_script)
    try:
        puzzle = f"{server}/aws-captcha"
        result = tool.go_to_url(puzzle)
        # A page that is not in the list is simply blocked, and so is a
        # listed page whose puzzle got no Crossref answer.
        assert bench.verdict(tool, puzzle, result).startswith("BLOCKED(AWS WAF CAPTCHA puzzle)")
        bench.KNOWN_PUZZLES[puzzle] = ((web_stealth.AWS_WAF_CAPTCHA,), "Real content")
        assert bench.verdict(tool, puzzle, result).startswith("BLOCKED(AWS WAF CAPTCHA puzzle)")
        tool._context.route("https://www.semanticscholar.org/**", _serve_aws_captcha_page)
        tool._context.route("https://api.crossref.org/**", _serve_crossref_answer)
        try:
            result = tool.go_to_url(_S2_PAPER_URL)
        finally:
            tool._context.unroute("https://api.crossref.org/**")
            tool._context.unroute("https://www.semanticscholar.org/**")
        # The Crossref page for the expected vendor's puzzle counts as loaded ...
        bench.KNOWN_PUZZLES[_S2_PAPER_URL] = ((web_stealth.AWS_WAF_CAPTCHA,), "real content paper")
        assert bench.verdict(tool, _S2_PAPER_URL, result).startswith(
            "FALLBACK(AWS WAF CAPTCHA puzzle) Note: www.semanticscholar.org"
        )
        # The report's arrow names the page behind the Note, not the Note again.
        header = (tool._page.url, tool._page_title(tool._page))
        assert header[1] and bench.page_header(result) == header
        assert bench.page_header("Error navigating: boom") == ("", "")
        # ... also when listed among several labels the site answers with ...
        bench.KNOWN_PUZZLES[_S2_PAPER_URL] = (
            (web_stealth.CLOUDFLARE_CHALLENGE, web_stealth.AWS_WAF_CAPTCHA),
            "Real content",
        )
        assert bench.verdict(tool, _S2_PAPER_URL, result).startswith(
            "FALLBACK(AWS WAF CAPTCHA puzzle) Note:"
        )
        # ... not for another vendor's, nor unlisted, nor when Crossref's
        # works (not the page title, which names the words searched for)
        # lack the paper.
        bench.KNOWN_PUZZLES[_S2_PAPER_URL] = ((web_stealth.CLOUDFLARE_CHALLENGE,), "Real content")
        assert bench.verdict(tool, _S2_PAPER_URL, result).startswith("BLOCKED(None) Note:")
        del bench.KNOWN_PUZZLES[_S2_PAPER_URL]
        assert bench.verdict(tool, _S2_PAPER_URL, result).startswith("BLOCKED(None) Note:")
        bench.KNOWN_PUZZLES[_S2_PAPER_URL] = ((web_stealth.AWS_WAF_CAPTCHA,), "Doe Roe")
        assert bench.verdict(tool, _S2_PAPER_URL, result) == (
            "BLOCKED(AWS WAF CAPTCHA puzzle) Crossref lists no work titled 'Doe Roe'"
        )
        empty = {"status": "ok", "message": {"items": []}}
        tool._context.route("https://www.semanticscholar.org/**", _serve_aws_captcha_page)
        tool._context.route(
            "https://api.crossref.org/**",
            lambda route: route.fulfill(
                status=200, content_type="application/json", body=json.dumps(empty)
            ),
        )
        try:
            result = tool.go_to_url(_S2_PAPER_URL)
        finally:
            tool._context.unroute("https://api.crossref.org/**")
            tool._context.unroute("https://www.semanticscholar.org/**")
        assert "0 work(s) found" in result.splitlines()[0]
        bench.KNOWN_PUZZLES[_S2_PAPER_URL] = ((web_stealth.AWS_WAF_CAPTCHA,), "real content paper")
        assert bench.verdict(tool, _S2_PAPER_URL, result).startswith(
            "BLOCKED(AWS WAF CAPTCHA puzzle) Crossref lists no work"
        )
    finally:
        tool._context.unroute("https://*.awswaf.com/**")
    # The content page (the site's policy relaxed) is OK; an unrecognised
    # page that is not the content either is the failure the list exists for.
    content = f"{server}/press-hold-done"
    result = tool.go_to_url(content)
    bench.KNOWN_PUZZLES[content] = ((web_stealth.AWS_WAF_CAPTCHA,), "Real content")
    assert bench.verdict(tool, content, result) == "OK"
    bench.KNOWN_PUZZLES[content] = ((web_stealth.AWS_WAF_CAPTCHA,), "Semantic Scholar")
    assert bench.verdict(tool, content, result).startswith("BLOCKED(None) unrecognised page")
    # The title is judged from the read the vendor comes from, not the tree's.
    tool._page.evaluate("document.title = 'Semantic Scholar'")
    assert bench.verdict(tool, content, result) == "OK"
    assert bench.verdict(tool, f"{server}/other", result) == "OK"
    assert bench.verdict(tool, content, "Error navigating: boom").startswith("ERROR ")
    # A recognised block that no fallback answers (Reddit's page) is a
    # block, recognised or not: no page of that kind is in the list.
    blocked = f"{server}/reddit-block"
    result = tool.go_to_url(blocked)
    assert bench.verdict(tool, blocked, result).startswith(
        "BLOCKED(Reddit network-policy block) Note: 127.0.0.1:"
    )
    assert not any("reddit.com" in url or "stackoverflow.com/search" in url for url in bench.URLS)


def test_bench_reports_every_url_when_the_browser_cannot_start(tmp_path):
    """A browser that fails to start gives an ERROR row per URL, the score and exit 1."""
    run = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "web_stealth_bench.py"), "--headless"]
        + ["about:blank", "about:blank"],
        env={**os.environ, "PLAYWRIGHT_NODEJS_PATH": str(tmp_path / "no-node")},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 1, run.stderr[-2000:]
    assert run.stdout.count("\nERROR ") == 2, run.stdout
    assert run.stdout.rstrip().endswith("0/2 loaded, 0 answered by Crossref for a known puzzle")


# What the live Cloudflare attempts give the challenge to clear.  The
# product's 12 s (``web_stealth._CHALLENGE_WAIT_SECS``) is the agent's
# budget for a page that keeps its interstitial; the test below checks
# the rating, not the budget.  Traced under the full parallel run
# (2026-11-02, 3 of 35 attempts; never alone, under CPU load alone or
# under Docker container churn alone): the challenge page's first
# request to Cloudflare stalls and the page shows no Turnstile frame at
# all until Cloudflare's own retry reloads it (``?__cf_chl_rt_tk=``)
# after 45 s; the checkbox then shows, is ticked, and the content came
# at 53-56 s.  Every other attempt cleared in 6-8 s, as alone.  One such
# retry plus the usual clear fits in 75 s.
_LIVE_CHALLENGE_WAIT_SECS = 75.0


# Exits 0 once the host named by its argument took a connection on port 443.
_PROBE_HOST = "import socket, sys; socket.create_connection((sys.argv[1], 443), timeout=5).close()"


def _skip_when_offline(host: str) -> None:
    """Skip the test unless *host*:443 is reached within 10 s, its name lookup included.

    The lookup has no timeout of its own (``getaddrinfo`` blocks for as
    long as the resolver takes) and a thread cannot be taken out of it:
    the probe is a process of its own, killed and reaped at the deadline.
    """
    try:
        probe = subprocess.run(
            [sys.executable, "-c", _PROBE_HOST, host], capture_output=True, timeout=10
        )
    except subprocess.TimeoutExpired:
        pytest.skip(f"no Internet access (no answer about {host} within 10 s)")
    if probe.returncode != 0:
        pytest.skip(f"no Internet access ({host}:443 not reached)")


# Chromium's navigation errors that say the remote site or the network is unavailable.
_SITE_UNAVAILABLE = re.compile(
    r"net::ERR_(NAME_NOT_RESOLVED|NAME_RESOLUTION_FAILED|CONNECTION_REFUSED|CONNECTION_RESET"
    r"|CONNECTION_CLOSED|CONNECTION_TIMED_OUT|INTERNET_DISCONNECTED|ADDRESS_UNREACHABLE"
    r"|TIMED_OUT)\b"
)


def test_live_cloudflare_protected_site_loads(tool, monkeypatch):
    """A real Cloudflare-protected publisher that challenged this network loads.

    journals.sagepub.com shows the Turnstile checkbox to every
    configuration from this machine; with a fresh profile (no clearance
    cookie) the box must be ticked and the page come back as content.
    Skipped offline.
    """
    _skip_when_offline("journals.sagepub.com")
    monkeypatch.setattr(web_stealth, "_CHALLENGE_WAIT_SECS", _LIVE_CHALLENGE_WAIT_SECS)
    # Two fresh browsers at most: a profile that is always challenged
    # (the browser rated a bot, its tick refused) still fails on the
    # second try.
    tree = ""
    for _attempt in range(2):
        tool.close()
        # Fresh profile: no clearance cookie from earlier tests nor from a
        # first attempt whose challenge cleared late.
        assert tool.user_data_dir
        shutil.rmtree(tool.user_data_dir, ignore_errors=True)
        tree = tool.go_to_url("https://journals.sagepub.com/")
        if tree.startswith("Page: Sage Journals"):
            break
        if tree.startswith("Error navigating to ") and "net::ERR_" in tree:
            # The site or the network went away after the probe: not the browser's
            # rating.  Any other error (``net::ERR_BLOCKED_BY_CLIENT``: a block
            # inside this browser) is the browser's doing and fails the test.
            assert _SITE_UNAVAILABLE.search(tree), tree[:200]
            pytest.skip(f"journals.sagepub.com did not answer: {tree[:200]}")
    assert tree.startswith("Page: Sage Journals"), tree[:200]


def test_challenge_vendor_recognises_each_vendor():
    """Titles/bodies seen in the task history map to their vendor labels."""
    cases = {
        ("Just a moment...", "Performing security verification"): "Cloudflare challenge",
        ("stackoverflow.com", "Verifying you are human. Ray ID: 9a"): "Cloudflare challenge",
        ("Attention Required! | Cloudflare", "Sorry, you have been blocked"): "Cloudflare block",
        ("medium.com", "Sorry, you have been blocked ... Cloudflare Ray ID"): "Cloudflare block",
        ("Access Denied", "Reference #18.x errors.edgesuite.net"): "Akamai block",
        ("", "You don't have permission to access ... Reference #18.2"): "Akamai block",
        ("Oh noes!", "Sad Anubis"): "Anubis proof-of-work check",
        ("Egyptian gods", "Anubis was the god of the dead"): None,
        ("Making sure you're not a bot!", "Loading..."): "Anubis proof-of-work check",
        ("dblp", "Oh noes! Sad Anubis: the check failed"): "Anubis proof-of-work check",
        ("", "Request unsuccessful. Incapsula incident ID: 12"): "Imperva Incapsula block",
        ("Robot or human?", "Press & Hold"): "PerimeterX press-and-hold check",
        ("Walmart", "Hold the button to confirm that you're human. Press & Hold"):
            "PerimeterX press-and-hold check",
        # walmart.com/blocked, fiverr and PerimeterX's stock page, as seen live.
        ("", "Robot or human?\n\nActivate and hold the button to confirm that you\u2019re human"):
            "PerimeterX press-and-hold check",
        ("It needs a human touch", "Complete the task and we\u2019ll get you right back"):
            "PerimeterX press-and-hold check",
        ("Access to this page has been denied.", "Please verify you are a human"):
            "PerimeterX press-and-hold check",
        ("zillow.com", "Press & Hold ... Access to this page has been denied because we believe "
                       "you are using automation tools to browse the website. Reference ID"):
            "PerimeterX press-and-hold check",
        ("Are you a robot?", "ScienceDirect"): "CAPTCHA",
        ("Security check required", ""): "CAPTCHA",
        ("https://www.google.com/search",
         "Our systems have detected unusual traffic from your computer network. IP address: 1.2"):
            "Google 'unusual traffic' page",
        ("DuckDuckGo", "\nDuckDuckGo\n\n\nUnfortunately, bots use DuckDuckGo too.\nPlease ..."):
            "DuckDuckGo picture puzzle",
        # Its results for a search on the wording, and its front page.
        ("bots use DuckDuckGo too at DuckDuckGo", "Unfortunately, bots use DuckDuckGo too."): None,
        ("DuckDuckGo", "Search privately. 'Unfortunately, bots use DuckDuckGo too.' is ..."): None,
        # Ordinary content that merely talks about these things.
        ("Newest 'python' Questions - Stack Overflow", "Ask Question"): None,
        ("CAPTCHA accessibility guide", "A captcha asks: are you a robot? Security check required"):
            None,
        ("ACL tutorial", "The message 'You don't have permission to access' means ..."): None,
        ("Blog: unusual traffic", "Google shows 'unusual traffic from your computer network'"):
            None,
        ("Docs", "Just a moment... while the demo loads; verify you are human later"): None,
        # Two articles about the widget that the old 'press and hold' + 'human'
        # pair mistook for it (docs.humansecurity.com, scrapfly.io).
        ("HUMAN Challenge | HUMAN Documentation",
         "HUMAN Challenge is a simple, no-hassle \u201cpress and hold\u201d challenge ... "
         "detect if a user is a bot or a human"): None,
        ("How to scrape Perimeter X: Please verify you are human?",
         "we might encounter messages like \"Please verify you are Human: Press & Hold\""): None,
        # AWS WAF's CAPTCHA page (semanticscholar.org, 30 Oct 2026) by its
        # wording; its title alone is too generic.
        ("Human Verification",
         "Let's confirm you are human\n\nComplete the security check before continuing. This "
         "step verifies that you are not a bot, which helps to protect your account and "
         "prevent spam.\n\nBegin\nSelect language"): "AWS WAF CAPTCHA puzzle",
        ("Human Verification", "Our identity verification product"): None,
        ("AWS WAF CAPTCHA docs", "the page says 'Let's confirm you are human' and shows"): None,
        # Stack Overflow's "Human verification" page (3 Nov 2026) by its title
        # and its instruction, on any Stack Exchange site; not a question with
        # that title, nor a meta post quoting the page.
        ("Human verification - Stack Overflow",
         "Skip to main content\nAbout\n...\nHuman verification\n\nAre you a human being? We "
         "apologize for the confusion, but we can't quite tell if you're a person or a "
         "script.\n\nCheck the CAPTCHA box, and we'll be out of your way."):
            "Stack Overflow 'Human verification' CAPTCHA",
        ("Human verification - Software Engineering Stack Exchange",
         "Check the CAPTCHA box, and we'll be out of your way."):
            "Stack Overflow 'Human verification' CAPTCHA",
        ("Human verification - Super User", "Check the CAPTCHA box"):
            "Stack Overflow 'Human verification' CAPTCHA",
        ("Human verification - Stack Overflow", "How do I verify a human in my app? Ask Question"):
            None,
        ("Why does the site show 'Human verification'? - Meta Stack Exchange",
         "The page says: Are you a human being? ... Check the CAPTCHA box, and we'll be out "
         "of your way."): None,
        # Reddit's two block pages (3 Nov 2026): the sentence opens the page,
        # which articles about the error never do.
        ("", "You've been blocked by network security.\nTo continue, log in to your Reddit "
             "account or use your developer token\n\nIf you think you've been blocked by "
             "mistake, file a ticket below and we'll look into it.\nLog in\nFile a ticket"):
            "Reddit network-policy block",
        ("", "You\u2019ve been blocked by network security. To continue, log in"):
            "Reddit network-policy block",
        ("Blocked", "whoa there, pardner!\n\nYour request has been blocked due to a network "
                    "policy.\n\nTry logging in or creating an account here"):
            "Reddit network-policy block",
        ("Blocked", "A short story about a goalkeeper"): None,
        ("Reddit blocked by network security? Here's why - VoidMob",
         "Reddit's \"You've been blocked by network security\" page means Reddit has blocked "
         "the request coming from your connection. To continue, log in to your Reddit account"):
            None,
        ("", "Menu\nYou've been blocked by network security"): None,
    }
    for (title, body), expected in cases.items():
        assert web_stealth.challenge_vendor(title, body) == expected, (title, body)


def test_block_advice_names_the_way_out():
    """The note's advice is the vendor's own for pages that rate the address, generic otherwise."""
    reddit = web_stealth.block_advice(web_stealth.REDDIT_BLOCK)
    assert "log in to Reddit" in reddit and "old.reddit.com" in reddit and ".json" in reddit
    so = web_stealth.block_advice(web_stealth.STACK_OVERFLOW_CAPTCHA)
    assert "picture puzzle" in so and "site:stackoverflow.com" in so
    for vendor in ("Akamai block", web_stealth.CLOUDFLARE_CHALLENGE, web_stealth.AWS_WAF_CAPTCHA):
        assert web_stealth.block_advice(vendor) == (
            "Call show_browser() so the user can complete the check, or use another source "
            "for the same information."
        )
    for advice in (reddit, so):
        assert "show_browser()" in advice
    # Cloudflare's block page has nothing the user could complete either.
    blocked = web_stealth.block_advice(web_stealth.CLOUDFLARE_BLOCK)
    assert "show_browser()" not in blocked and "Use another source" in blocked


def test_challenge_vendor_knows_aws_waf_pages_by_their_scripts():
    """AWS WAF's interstitials are told by their scripts: the blank one needs a blank page."""
    waf = "https://c09bc9c04079.35039563.us-east-2.token.awswaf.com/c09bc9c04079/4996efde3854"
    challenge = f"{waf}/fba16e1c8e93/challenge.js"
    captcha = f"{waf.replace('.token.', '.captcha.')}/fba16e1c8e93/captcha.js"
    vendor = web_stealth.challenge_vendor
    # The Challenge action's page: empty title, no text, the token script.
    assert vendor("", "", challenge) == "AWS WAF challenge"
    assert vendor("", "  \n", f"https://cdn.example.com/app.js {challenge}") == "AWS WAF challenge"
    # A site that embeds the same SDK script on its own pages (which have text).
    assert vendor("Semantic Scholar", "Search 200M papers", challenge) is None
    assert vendor("", "Loading...", challenge) is None
    # The CAPTCHA page in another language is known by its puzzle script.
    assert vendor("Human Verification", "Best\u00e4tigen Sie, dass Sie ein Mensch sind",
                  f"{challenge} {captcha}") == "AWS WAF CAPTCHA puzzle"
    # The puzzle script on a site's own page (AWS WAF's CAPTCHA JavaScript
    # API renders the puzzle inside a login form) is content, not a block.
    assert vendor("Store checkout", "Your shopping cart", f"{challenge} {captcha}") is None
    assert vendor("", "", captcha) is None
    # Other scripts, and unrelated hosts or paths that merely mention the names.
    assert vendor("", "", "https://cdn.example.com/challenge.js") is None
    assert vendor("", "", "https://awswaf.com.evil.example/x/captcha.js") is None
    assert vendor("", "", "https://cdn.example.com/.awswaf.com/a/challenge.js") is None
    mention = "https://cdn.example.com/sdk.js?url=https://x.awswaf.com/a/challenge.js"
    assert vendor("", "", mention) is None
    assert vendor("Human Verification", "", f"{captcha}.map") is None
    assert vendor("Human Verification", "", f"{captcha};not-js") is None
    assert vendor("", "", f"http://{challenge[8:]}") is None
    assert vendor("", "", f"{challenge}?v=2") == "AWS WAF challenge"
    assert vendor("", "", "https://x.awswaf.com:443/a/b/challenge.js") == "AWS WAF challenge"
    assert vendor("", "", "HTTPS://X.AWSWAF.COM/a/b/challenge.js") == "AWS WAF challenge"
    # Script sources that are not URLs (Chromium keeps them as written)
    # are skipped, not raised on, and do not hide a vendor script after them.
    for bad in ("https://[broken/challenge.js", "https://x.awswaf.com:bad/challenge.js",
                "https://x.awswaf.com:65536/challenge.js"):
        assert vendor("", "", bad) is None, bad
        assert vendor("", "", f"{bad} {challenge}") == "AWS WAF challenge", bad
    assert vendor("", "", "") is None
    assert vendor("inert", "a page") is None


def test_content_with_a_malformed_script_source_is_still_content(tool, server):
    """A page whose script ``src`` is not a URL is returned as content, not as an error."""
    tree = tool.go_to_url(f"{server}/malformed-script")
    assert tree.startswith("Page: Real content"), tree[:300]
    assert "Note:" not in tree
    assert tool._challenge_vendor() is None


def test_search_fallback_url_maps_google_queries_to_bing():
    """Google search / sorry URLs become the same query on Bing; others do not."""
    assert web_stealth.search_fallback_url(
        "https://www.google.com/search?q=playwright+stealth&hl=en"
    ) == "https://www.bing.com/search?q=playwright+stealth"
    sorry = (
        "https://www.google.com/sorry/index?continue=https://www.google.com/search"
        "%3Fq%3Dpatchright%2Bpython&q=EhAmAGAlD2ecTQ"
    )
    assert web_stealth.search_fallback_url(sorry) == (
        "https://www.bing.com/search?q=patchright+python"
    )
    assert web_stealth.search_fallback_url("https://www.google.com/sorry/index") is None
    assert web_stealth.search_fallback_url("https://www.google.com/maps") is None
    assert web_stealth.search_fallback_url("https://www.google.com/search") is None
    assert web_stealth.search_fallback_url("https://www.bing.com/search?q=x") is None
    assert web_stealth.search_fallback_url("https://google.co.uk/search?q=tea") == (
        "https://www.bing.com/search?q=tea"
    )
    # DuckDuckGo's three front ends; a POSTed search and its other pages name no query.
    for search in ("html.duckduckgo.com/html/", "lite.duckduckgo.com/lite", "duckduckgo.com/"):
        assert web_stealth.search_fallback_url(f"https://{search}?q=tea+%22green%22&kl=us-en") == (
            "https://www.bing.com/search?q=tea+%22green%22"
        ), search
    assert web_stealth.search_fallback_url("https://html.duckduckgo.com/html/") is None
    assert web_stealth.search_fallback_url("https://duckduckgo.com/about?q=tea") is None
    assert web_stealth.search_fallback_url("https://duckduckgo.com.evil.example/?q=tea") is None


def test_google_unusual_traffic_page_is_reported_when_no_query_is_known(tool, server):
    """A Google-style block without a recoverable query gets the generic note."""
    tree = tool.go_to_url(f"{server}/sorry/index")
    first = tree.splitlines()[0]
    assert first.startswith("Note:") and "(Google 'unusual traffic' page)" in first


def test_google_unusual_traffic_page_falls_back_to_bing(tool):
    """A real Google search from this network is answered on Bing when blocked.

    Talks to google.com and bing.com; skipped when offline.
    """
    _skip_when_offline("www.google.com")
    tree = tool.go_to_url("https://www.google.com/search?q=patchright+python")
    if "unusual traffic" not in tree.splitlines()[0]:
        pytest.skip("Google did not block this network right now")
    assert "opened on Bing instead" in tree.splitlines()[0]
    assert "URL: https://www.bing.com/search?q=patchright+python" in tree


def test_headless_fallback_still_waits_out_challenges(tool, server):
    """The challenge logic does not depend on the display mode."""
    tool.close()  # one sync driver per thread
    saved_path = os.environ["PATH"]
    web_stealth.stop_virtual_display()
    os.environ["PATH"] = str(os.devnull)
    try:
        web = WebUseTool(user_data_dir=None)
        try:
            tree = web.go_to_url(f"{server}/challenge/{time.time_ns()}")
            assert tree.startswith("Page: Real content")
            assert web._chromium_headless is True
        finally:
            web.close()
    finally:
        os.environ["PATH"] = saved_path


def test_headed_user_agent_helpers():
    """The token is rewritten natively and the headed string is remembered per channel."""
    raw = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 HeadlessChrome/154.0.0.0 Safari/537"
    headed = web_stealth.headed_user_agent(raw)
    assert headed == raw.replace("HeadlessChrome", "Chrome")
    assert headed is not None and web_stealth.headed_user_agent(headed) is None
    assert web_stealth.headed_user_agent("") is None
    channel = f"test-{time.time_ns()}"
    assert web_stealth.user_agent_switch(channel) is None
    web_stealth.remember_user_agent(channel, headed)
    assert web_stealth.user_agent_switch(channel) == f"--user-agent={headed}"
    web_stealth.forget_user_agent(channel)
    assert web_stealth.user_agent_switch(channel) is None
    web_stealth.forget_user_agent(channel)  # idempotent
    assert web_stealth.user_agent_matches_version(headed, "154.0.8037.57")
    assert web_stealth.user_agent_matches_version(f"--user-agent={headed}", "154.0.8037.57")
    assert not web_stealth.user_agent_matches_version(headed, "155.0.8100.1")
    assert not web_stealth.user_agent_matches_version("Mozilla/5.0 Firefox/154.0", "154.0.1")


def test_headless_fallback_uses_a_native_user_agent(tool, server):
    """Real headless mode reports a headed Chrome everywhere, with nothing patched.

    The blocks of Oct 2026 came from the macOS daemon, where there is no
    Xvfb: Cloudflare's challenge rejected every headless browser whose
    ``navigator.userAgent`` had been rewritten by an init script while
    ``navigator.appVersion`` still said ``HeadlessChrome``.  With Chrome's
    own ``--user-agent`` switch the header, ``userAgent`` and
    ``appVersion`` agree, the property stays on the prototype, and the
    client-hint brands are still sent.  The headed string is learnt from
    the first launch (one relaunch) and remembered for the next; one
    remembered for another Chrome build is forgotten and relearnt.
    """
    tool.close()  # one sync driver per thread
    saved_path = os.environ["PATH"]
    channel = web_stealth.chrome_channel()
    remembered = web_stealth._HEADED_USER_AGENTS.get(channel)
    launches: list[list[str]] = []
    mine: list[WebUseTool] = []  # launches of other tests' tools are not counted
    original_launch = WebUseTool._launch_browser

    def counting_launch(self, launcher, kwargs):
        if any(self is counted for counted in mine):
            launches.append(list(kwargs["args"]))
        original_launch(self, launcher, kwargs)

    try:
        web_stealth.stop_virtual_display()
        os.environ["PATH"] = str(os.devnull)
        web_stealth.forget_user_agent(channel)
        WebUseTool._launch_browser = counting_launch  # type: ignore[method-assign]
        for expected_launches in (2, 3):
            web = WebUseTool(user_data_dir=None)
            mine.append(web)
            try:
                web.go_to_url(f"{server}/headers")
                assert web._chromium_headless is True
                probe = _main(
                    web,
                    "() => ({ua: navigator.userAgent, av: navigator.appVersion,"
                    " own: Object.getOwnPropertyDescriptor(navigator, 'userAgent') !== undefined,"
                    " brands: navigator.userAgentData.brands.map(b => b.brand),"
                    " echo: JSON.parse(document.getElementById('h').textContent)})",
                )
                assert isinstance(probe, dict)
                assert "HeadlessChrome" not in probe["ua"] and "Chrome/" in probe["ua"]
                assert "HeadlessChrome" not in probe["av"] and probe["ua"].endswith(probe["av"])
                assert probe["own"] is False, "userAgent must stay on Navigator.prototype"
                assert probe["echo"]["user_agent"] == probe["ua"]
                assert "HeadlessChrome" not in probe["echo"]["sec_ch_ua"]
                assert probe["echo"]["sec_ch_ua"], "client-hint brands are still sent"
                assert any(b in ("Chromium", "Google Chrome") for b in probe["brands"])
                assert web._page.evaluate("navigator.appVersion") == probe["av"]
            finally:
                web.close()
            # First tool: a plain launch, then the relaunch with the switch.
            # Second tool: the remembered switch from the start, no relaunch.
            assert len(launches) == expected_launches, launches
            assert any(a.startswith("--user-agent=") for a in launches[-1])
            assert web_stealth.user_agent_switch(channel) == launches[-1][-1]
        good = launches[-1][-1]
        # Chrome updated under the daemon: the remembered string names
        # the old major version.  That launch is discarded, the build is
        # asked again and the relaunch carries the current string.
        stale = re.sub(r"Chrome/\d+\.", "Chrome/1.", good)
        web_stealth.remember_user_agent(channel, stale[len("--user-agent=") :])
        web = WebUseTool(user_data_dir=None)
        mine.append(web)
        try:
            web.go_to_url(f"{server}/headers")
            assert _main(web, "navigator.userAgent") == good[len("--user-agent=") :]
        finally:
            web.close()
        assert [a[-1] for a in launches[3:]] == [stale, launches[0][-1], good], launches[3:]
        assert web_stealth.user_agent_switch(channel) == good
    finally:
        WebUseTool._launch_browser = original_launch  # type: ignore[method-assign]
        os.environ["PATH"] = saved_path
        if remembered is None:
            web_stealth.forget_user_agent(channel)
        else:
            web_stealth.remember_user_agent(channel, remembered)
    assert not any(a.startswith("--user-agent=") for a in launches[0])
    assert len(launches) == 6


def test_typing_deadline_scales_with_text(tool, server):
    """A long text is typed completely: the watchdog does not fire early."""
    box_id = _find_id(tool.go_to_url(f"{server}/events"), 'textbox "Name"')
    text = "word " * 40
    tool.type_text(box_id, text.strip())
    assert tool._page.evaluate("document.getElementById('box').value") == text.strip()
    assert tool._is_alive()


_CONCURRENT_API_SCRIPT = r"""
import json, sys, threading
from importlib import import_module
from kiss.agents.sorcar import web_stealth

workers = 16
barrier = threading.Barrier(workers, timeout=30)
seen = []  # (api, its SyncBase, guarded) per thread, or the error it raised

def body():
    try:
        barrier.wait()
        api = web_stealth.playwright_api()
        base = import_module(api.__name__.split(".")[0] + "._impl._sync_base").SyncBase
        seen.append((api, base, getattr(base, "_kiss_dead_driver_guard", False)))
    except BaseException as e:
        barrier.abort()
        seen.append(e)

threads = [threading.Thread(target=body, daemon=True) for _ in range(workers)]
for t in threads:
    t.start()
for t in threads:
    t.join(60)
assert len(seen) == workers and all(isinstance(s, tuple) for s in seen), seen
assert len({id(s[0]) for s in seen}) == 1 and len({id(s[1]) for s in seen}) == 1, seen
unguarded = [s for s in seen if not s[2]]

sync_base = seen[0][1]
layers = 0
fn = sync_base._sync
while fn.__qualname__.endswith("_guard_sync_api_against_dead_driver.<locals>._sync"):
    layers += 1
    fn = next(c.cell_contents for c in fn.__closure__ if callable(c.cell_contents))
print(json.dumps({"layers": layers, "unguarded": len(unguarded)}))
"""


@pytest.mark.timeout(120)
def test_concurrent_first_callers_get_one_guarded_api():
    """Task threads racing the first ``playwright_api`` call share one guarded module.

    Unlocked, two threads could both import and both wrap
    ``SyncBase._sync`` (a guard around a guard), and a thread that saw
    the module published before its guard was installed drove an
    unguarded API.  A fresh interpreter makes every thread a first
    caller; the result must be exactly one wrapper layer and no caller
    returning before the guard is in place.
    """
    proc = subprocess.run(
        [sys.executable, "-c", _CONCURRENT_API_SCRIPT],
        capture_output=True,
        text=True,
        timeout=100,
        check=True,
    )
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result == {"layers": 1, "unguarded": 0}


class _OneAnswer:
    """A loopback server that answers one request with *parts*, gone when its block ends.

    A part is the bytes to send and what comes first: a delay in
    seconds, or an event the part waits for.  Leaving the block ends
    the server's thread wherever it is (waiting for the connection, the
    request, a delay or an event) and joins it; what the thread failed
    with is raised there unless the block is failing already.

    Attributes:
        url: The address of the server, once the block is entered.
        sent: The parts sent so far.
    """

    url: str

    def __init__(self, parts: list[tuple[float | threading.Event, bytes]]) -> None:
        self._parts = parts
        self._left = threading.Event()  # the block ended: nothing more is sent
        self._failures: list[BaseException] = []
        self.sent: list[bytes] = []

    def __enter__(self) -> _OneAnswer:
        listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{listener.getsockname()[1]}/"
        self._thread = threading.Thread(target=self._serve, args=(listener,), daemon=True)
        try:
            self._thread.start()
        except BaseException:
            listener.close()
            raise
        return self

    def __exit__(self, kind: type[BaseException] | None, *_exc: object) -> None:
        self._left.set()
        self._thread.join(30)
        assert not self._thread.is_alive(), "the one-answer server did not end"
        if self._failures and kind is None:
            raise self._failures[0]

    def _serve(self, listener: socket.socket) -> None:
        """Take one connection on *listener* and send it the parts; the thread's whole run."""
        try:
            with listener:
                # A connection that went away after it was seen must not block the
                # accept for ever: it times out and the wait starts over.
                listener.settimeout(0.02)
                while True:
                    if not self._readable(listener):
                        return
                    try:
                        accepted = listener.accept()[0]
                    except TimeoutError:
                        continue
                    break
                with accepted as connection:
                    connection.settimeout(30)
                    if not self._readable(connection) or not connection.recv(65536):
                        return  # no request: the client gave up, or the block ended
                    for first, data in self._parts:
                        if not self._waited(first):
                            return
                        connection.sendall(data)
                        self.sent.append(data)
        except BaseException as failure:  # noqa: BLE001 - raised where the block ends
            self._failures.append(failure)

    def _readable(self, waiting: socket.socket) -> bool:
        """Wait until *waiting* has a connection or bytes to take; False once the block ended."""
        while not select.select([waiting], [], [], 0.02)[0]:
            if self._left.is_set():
                return False
        return True

    def _waited(self, first: float | threading.Event) -> bool:
        """Wait the delay or for the event *first*; False when the block ended meanwhile."""
        if isinstance(first, threading.Event):
            while not first.wait(0.02):
                if self._left.is_set():
                    return False
            return True
        return not self._left.wait(first)


def _has_seconds(seconds: float, frame_locals: dict[str, object]) -> bool:
    """Match a method call of the deadline of *seconds*: a *matching* of :class:`Pause`."""
    return getattr(frame_locals.get("self"), "seconds", None) == seconds


@pytest.mark.skipif(sys.platform != "linux", reason="Linux lets a full accept queue wait")
def test_read_url_gives_a_redirect_what_is_left_of_its_time_to_connect() -> None:
    """A redirect to a server that takes no connection ends with the request's time.

    The connection of each redirect followed was given the request's
    whole time again, and no timer ends a connection still being made:
    2 s were 3.2 s here.
    """
    with socket.socket() as full:
        full.bind(("127.0.0.1", 0))
        full.listen(0)
        redirect = (
            f"HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{full.getsockname()[1]}/\r\n"
            "Content-Length: 0\r\nConnection: close\r\n\r\n"
        ).encode()
        # The queue is full with this one: the next connection waits.
        with (
            socket.create_connection(full.getsockname(), timeout=10),
            _OneAnswer([(1.2, redirect)]) as server,
        ):
            started = time.monotonic()
            with pytest.raises(OSError, match="timed out|in time"):
                web_stealth.read_url(server.url, 2.0, 100, direct=True)
            elapsed = time.monotonic() - started
    assert server.sent == [redirect]
    assert elapsed < 2.8, f"the request took {elapsed:.1f}s"


def test_read_url_refuses_an_answer_that_ends_after_its_time_though_its_timer_is_late() -> None:
    """An answer complete after the request's time is refused before the timer's thread has run.

    The timer's flag alone told a late answer: with its thread not yet
    run (held here at its entry), an answer whose every step came in
    time was returned as in time, after the 0.5 s the request had.  The
    last byte is sent once the timer's thread is held, 0.15 s or more
    into a read that may take 0.5 s: no read times out, the connection
    is never shut down, and only the clock tells that the answer is late.
    """
    head = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n"
    late = Pause(http_deadline.Deadline.expire.__code__, functools.partial(_has_seconds, 0.5))
    with late, _OneAnswer([(0.0, head), (0.35, b"{"), (late.paused, b"}")]) as server:
        with pytest.raises(TimeoutError, match=r"^no answer within 0\.5s$"):
            web_stealth.read_url(server.url, 0.5, 100, direct=True)
        assert late.paused.is_set() and not late.expired, "the timer's thread was not held"
    assert server.sent == [head, b"{", b"}"]
