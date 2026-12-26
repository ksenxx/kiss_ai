# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The speech-model load of the voice trigger, in a real Chromium.

The real ``media/voice.js`` and ``media/vosk.js`` (with its real Web
Worker) are served from a tiny HTTP server on 127.0.0.1, which also
answers the model URL.  Nothing of the load is replaced: the server
counts the model downloads the worker starts, and Playwright's ``worker``
and ``close`` events count the workers the page starts and the ones that
ended.  The microphone is never asked for, because no model ever loads.

* A model download that stalls makes voice.js give up its attempt after
  the real 30 s ``MODEL_LOAD_TIMEOUT_MS``: the mic shows the error and a
  re-enable is honoured.  That re-enable shares the download in flight
  (no second request, no second worker); when it times out too the load
  is given up and its worker terminated, so the next enable downloads
  afresh, here into a 404 the mic shows.
* A stalled download that fails after its attempt timed out (the server
  drops the connection) ends its worker without repainting the mic, and
  is not reused: the next enable downloads afresh.
* A model download answering 404 is reported by the worker as a load
  error: the mic shows the reason, the worker is terminated, and a
  re-enable downloads again with a new worker.

The vendored worker's ``async`` helper reads ``result.done`` after the
generator threw (``try{result=generator.next(v)}catch(err){reject(err);}
if(result.done)``), so a failed download also raises ``TypeError: Cannot
read properties of undefined (reading 'done')`` inside the worker, after
the load error was posted.  The page is not affected (the worker is
terminated on that error), so the tests accept that one page error and
no other.

What Chromium cannot be made to do on demand (a worker whose script never
boots, a model that loads) is driven in
``src/kiss/webapp/test/conc2026_vosk_model_lifecycle.test.js``.
"""

from __future__ import annotations

import http.server
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import pytest
from playwright.sync_api import Page, Worker, sync_playwright

from kiss.tests.conftest import goto_retrying_network_change, wait_for

MEDIA = Path(__file__).resolve().parents[2] / "webapp" / "media"
MODEL_PATH = "/model.tar.gz"
LOAD_TIMEOUT_S = 30
# The vendored worker's own error after a failed download (module docstring).
WORKER_DONE_ERROR = "Cannot read properties of undefined (reading 'done')"
PAGE = """<!DOCTYPE html><html><body>
<button id="voice-btn"></button><button id="dictate-btn"></button>
<textarea id="task-input"></textarea>
<script>window.__VOICE__ = {voskSrc: '/media/vosk.js', modelUrl: 'MODEL_URL'};</script>
<script src="/media/voice.js"></script>
</body></html>"""


class _ModelServer(http.server.ThreadingHTTPServer):
    """Serves the page, the two scripts and a model URL that stalls or answers 404."""

    daemon_threads = True

    def __init__(self, stalls: int) -> None:
        """Answer the first *stalls* model requests never, every later one with 404."""
        super().__init__(("127.0.0.1", 0), _Handler)
        self.stalls = stalls
        self.model_requests = 0
        self.lock = threading.Lock()
        # Set: a stalled request ends without an answer (the connection drops).
        self.release = threading.Event()
        # The page's workers, started and ended (Playwright's events).
        self.workers_started = 0
        self.workers_closed = 0


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802  (http.server API)
        """Serve the page, ``/media/<script>`` or the model URL."""
        server = self.server
        assert isinstance(server, _ModelServer)
        if self.path == MODEL_PATH:
            with server.lock:
                server.model_requests += 1
                stall = server.model_requests <= server.stalls
            if stall:
                # Never answered while the test runs; bounded for the server's shutdown.
                server.release.wait(timeout=180)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path.startswith("/media/"):
            body = (MEDIA / self.path.removeprefix("/media/")).read_bytes()
            content_type = "text/javascript"
        else:
            origin = f"http://127.0.0.1:{server.server_address[1]}"
            body = PAGE.replace("MODEL_URL", origin + MODEL_PATH).encode()
            content_type = "text/html"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Keep the test output free of request logs."""


@contextmanager
def _voice_page(stalls: int) -> Iterator[tuple[Page, _ModelServer, list[str]]]:
    """Yield a Chromium page running voice.js, its model server and its page errors."""
    server = _ModelServer(stalls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            try:
                page = browser.new_page()
                errors: list[str] = []
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                page.on("worker", partial(_track_worker, server))
                origin = f"http://127.0.0.1:{server.server_address[1]}"
                goto_retrying_network_change(page, origin + "/", wait_until="load")
                assert _mic(page)[0] == "voice-off", errors
                yield page, server, errors
            finally:
                browser.close()
    finally:
        server.release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=30)
    assert not thread.is_alive(), "model HTTP server failed to stop"


def _track_worker(server: _ModelServer, worker: Worker) -> None:
    """Count *worker* as started and, once it ends, as closed."""
    server.workers_started += 1
    worker.on("close", partial(_count_close, server))


def _count_close(server: _ModelServer, _worker: Worker) -> None:
    """Count one ended worker of the page."""
    server.workers_closed += 1


def _mic(page: Page) -> tuple[str, str]:
    """The voice button's class and tooltip."""
    btn = page.locator("#voice-btn")
    return str(btn.get_attribute("class")), str(btn.get_attribute("data-tooltip"))


def _counts(page: Page, server: _ModelServer) -> tuple[int, int, int]:
    """(model requests, workers started, workers ended)."""
    page.wait_for_timeout(50)  # Playwright delivers events only inside its calls.
    return server.model_requests, server.workers_started, server.workers_closed


def _wait_mic(page: Page, state: str, timeout_s: float) -> None:
    """Wait at most *timeout_s* for the voice button to show *state*."""
    page.wait_for_function(
        f"() => document.getElementById('voice-btn').classList.contains('voice-{state}')",
        timeout=timeout_s * 1000,
    )


def _wait_workers(page: Page, server: _ModelServer, started: int, closed: int) -> None:
    """Wait at most 15 s for the page to have started and ended that many workers."""
    deadline = time.monotonic() + 15
    while (server.workers_started, server.workers_closed) != (started, closed):
        assert time.monotonic() < deadline, (server.workers_started, server.workers_closed)
        page.wait_for_timeout(50)


@pytest.mark.timeout(240)
def test_a_stalled_model_download_times_out_is_shared_by_the_retry_then_given_up() -> None:
    with _voice_page(stalls=1) as (page, server, errors):
        page.click("#voice-btn")
        _wait_workers(page, server, started=1, closed=0)
        started = time.monotonic()
        _wait_mic(page, "loading", 5)
        assert wait_for(lambda: server.model_requests == 1, timeout=15)
        assert _counts(page, server) == (1, 1, 0)

        _wait_mic(page, "error", LOAD_TIMEOUT_S + 15)
        assert time.monotonic() - started >= LOAD_TIMEOUT_S - 1
        assert "speech model load timed out" in _mic(page)[1]
        assert page.evaluate("() => localStorage.getItem('kissVoiceEnabled')") == "0"
        assert _counts(page, server) == (1, 1, 0), "the download goes on for the next try"

        page.click("#voice-btn")
        _wait_mic(page, "loading", 5)
        _wait_mic(page, "error", LOAD_TIMEOUT_S + 15)
        _wait_workers(page, server, started=1, closed=1)
        assert "speech model load timed out" in _mic(page)[1]
        assert _counts(page, server) == (1, 1, 1), "shared, then given up as stalled"

        page.click("#voice-btn")
        _wait_workers(page, server, started=2, closed=2)
        _wait_mic(page, "error", 15)
        assert "HTTP error! status: 404" in _mic(page)[1]
        assert _counts(page, server) == (2, 2, 2), "the next try downloads afresh"
        assert set(errors) <= {WORKER_DONE_ERROR}, errors


@pytest.mark.timeout(180)
def test_a_stalled_download_failing_after_its_timeout_is_not_reused() -> None:
    with _voice_page(stalls=1) as (page, server, errors):
        page.click("#voice-btn")
        _wait_workers(page, server, started=1, closed=0)
        _wait_mic(page, "error", LOAD_TIMEOUT_S + 15)
        timed_out = _mic(page)
        assert "speech model load timed out" in timed_out[1]
        assert _counts(page, server) == (1, 1, 0)

        server.release.set()  # The stalled download now fails.
        _wait_workers(page, server, started=1, closed=1)
        assert _mic(page) == timed_out, "the late failure does not repaint the mic"

        page.click("#voice-btn")
        _wait_workers(page, server, started=2, closed=2)
        _wait_mic(page, "error", 15)
        assert "HTTP error! status: 404" in _mic(page)[1]
        assert _counts(page, server) == (2, 2, 2), "the failed download is not reused"
        assert set(errors) <= {WORKER_DONE_ERROR}, errors


@pytest.mark.timeout(120)
def test_a_404_model_download_shows_its_reason_and_every_retry_downloads_again() -> None:
    with _voice_page(stalls=0) as (page, server, errors):
        for attempt in (1, 2):
            page.click("#voice-btn")
            _wait_workers(page, server, started=attempt, closed=attempt)
            _wait_mic(page, "error", 15)
            tooltip = _mic(page)[1]
            assert "Failed to load the speech model from http://127.0.0.1:" in tooltip
            assert "HTTP error! status: 404" in tooltip
            assert _counts(page, server) == (attempt, attempt, attempt)
        assert set(errors) <= {WORKER_DONE_ERROR}, errors
