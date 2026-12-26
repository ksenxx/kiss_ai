# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the trajectory viewer page in a real Chromium.

The standalone Flask server serves real job directories; the CDN stalls
(every non-local request is left pending forever, the worst case of a
slow network), so the page must start and work without its Markdown and
highlighting scripts.  Job replies are held or
rewritten through Playwright routes to order responses deterministically.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
from pathlib import Path
from unittest import TestCase

import yaml
from playwright.sync_api import Browser, Page, Playwright, Route, sync_playwright
from werkzeug.serving import BaseWSGIServer, make_server

from kiss.viz_trajectory import server as viz_server

MEDIA = Path(viz_server.__file__).resolve().parents[1] / "webapp" / "media"
CDN = "https://cdn.jsdelivr.net/npm/"

JOB_A = "job_2024_02_02_00_00_00_a"
JOB_B = "job_2024_01_01_00_00_00_b"


def _write(
    jobs: Path, job: str, index: int, name: str, messages: object, command: str = "go"
) -> None:
    """Write ``trajectory_<index>.yaml`` of ``job``."""
    traj_dir = jobs / job / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    data = {"name": name, "id": index, "run_start_timestamp": index, "command": command,
            "messages": messages}
    (traj_dir / f"trajectory_{index}.yaml").write_text(yaml.safe_dump(data))


def _wait_text(page: Page, element_id: str, text: str) -> None:
    """Wait until the element ``element_id`` reads exactly ``text``."""
    page.wait_for_function(
        "([id, text]) => document.getElementById(id).textContent === text", arg=[element_id, text]
    )


class TestViewerPage(TestCase):
    """The viewer's selection, rendering and layout behaviour."""

    jobs: Path
    server: BaseWSGIServer
    url: str
    pw: Playwright
    browser: Browser
    held: list[Route]

    @classmethod
    def setUpClass(cls) -> None:
        cls.jobs = Path(tempfile.mkdtemp(prefix="kiss_viz_page_")) / "jobs"
        long = [{"role": "user", "content": f"line {i}\n\n" * 3} for i in range(80)]
        _write(cls.jobs, JOB_A, 0, "A-first", [
            {"role": "<img src=x onerror=window.pwned=1>", "content": "**hi** <b>raw</b>"},
            None,
            "bare string",
            {"role": "model", "content": "after the bad ones"},
        ] + long, command="x " * 4000)
        _write(cls.jobs, JOB_A, 1, "A-second", long)
        _write(cls.jobs, JOB_B, 0, "B-only", [{"role": "user", "content": "from B"}])
        viz_server.ARTIFACT_DIR = cls.jobs
        cls.server = make_server("127.0.0.1", 0, viz_server.app, threaded=True)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}/"
        cls.pw = sync_playwright().start()
        cls.browser = cls.pw.chromium.launch()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.browser.close()
        cls.pw.stop()
        cls.server.shutdown()
        cls.server.server_close()
        viz_server.ARTIFACT_DIR = None
        shutil.rmtree(cls.jobs.parent, True)

    def _page(self, width: int = 1400) -> Page:
        page = self.browser.new_page(viewport={"width": width, "height": 900})
        self.addCleanup(page.close)
        page.route("**/*", self._offline)
        return page

    def _offline(self, route: Route) -> None:
        """Serve local requests; leave every CDN request pending."""
        if route.request.url.startswith(self.url):
            route.continue_()

    def _open(self, page: Page) -> None:
        """Open the viewer; the pending CDN keeps the load event from firing."""
        page.goto(self.url, wait_until="domcontentloaded")

    def _hold(self, route: Route) -> None:
        self.held.append(route)

    def _never_answer(self, route: Route) -> None:
        """Leave the request pending forever."""

    def _fail(self, route: Route) -> None:
        route.fulfill(status=500, body="{}")

    def _trajectories_url(self, job: str) -> str:
        return f"{self.url}api/jobs/{job}/trajectories"

    def test_offline_page_renders_every_message_escaped(self) -> None:
        """Without the CDN the transcript still loads; malformed messages
        show as placeholders beside their siblings and nothing is injected."""
        page = self._page()
        self._open(page)
        page.wait_for_selector("#messages-container .message")
        texts = page.locator("#messages-container .message").all_inner_texts()
        self.assertIn("**hi** <b>raw</b>", texts[0])
        self.assertIn("null", texts[1])
        self.assertIn("bare string", texts[2])
        self.assertIn("after the bad ones", texts[3])
        self.assertIsNone(page.evaluate("window.pwned"))
        self.assertEqual(page.locator("#trajectory-count").inner_text(), "2 trajectories")
        # A long saved command does not push the transcript off screen.
        header = page.locator("#content-header").bounding_box()
        messages = page.locator("#messages-container").bounding_box()
        assert header is not None and messages is not None
        self.assertLessEqual(header["height"], 900 * 0.4 + 1)
        self.assertGreater(messages["height"], 300)

    def test_late_cdn_scripts_format_the_open_transcript(self) -> None:
        """Markdown and highlighting scripts that arrive after the first
        render re-render the open transcript in place, still escaped."""
        page = self._page()
        held = self.held = []
        page.route(f"{CDN}**/*.js", self._hold)
        self._open(page)
        page.wait_for_selector("#messages-container .message")
        self.assertIsNone(page.query_selector("#messages-container strong"))
        page.evaluate("document.getElementById('messages-container').scrollTop = 700")
        self.assertEqual(len(held), 2)
        for route in held:
            # The page asks the CDN for marked's UMD build, which the web app ships as
            # ``marked.min.js``.
            name = route.request.url.rsplit("/", 1)[1].replace("marked.umd.js", "marked.min.js")
            route.fulfill(status=200, content_type="text/javascript",
                          body=(MEDIA / name).read_text(encoding="utf-8"))
        page.wait_for_selector("#messages-container .message strong")
        page.wait_for_function("() => window.hljs && window.marked")
        first = page.locator("#messages-container .message").first.inner_html()
        self.assertIn("<strong>hi</strong>", first)
        self.assertNotIn("<b>raw</b>", first)
        self.assertIsNone(page.evaluate("window.pwned"))
        scroll_top = page.evaluate("document.getElementById('messages-container').scrollTop")
        self.assertEqual(scroll_top, 700)

    def test_switching_trajectory_starts_at_the_top(self) -> None:
        """A newly opened transcript is not left at the previous one's offset."""
        page = self._page()
        self._open(page)
        page.wait_for_selector("#messages-container .message")
        page.evaluate("document.getElementById('messages-container').scrollTop = 5000")
        page.locator("#trajectories-list .list-item").nth(1).click()
        _wait_text(page, "trajectory-title", "A-second")
        scroll_top = page.evaluate("document.getElementById('messages-container').scrollTop")
        self.assertEqual(scroll_top, 0)

    def test_superseded_job_replies_are_dropped(self) -> None:
        """A -> B -> A: the late replies of the first A and of B never
        replace the newest selection's list, and a failed newest request
        reports itself instead of keeping the previous job's count."""
        page = self._page()
        held = self.held = []
        page.route(self._trajectories_url(JOB_A), self._hold)
        page.route(self._trajectories_url(JOB_B), self._hold)
        self._open(page)
        page.wait_for_function("document.querySelectorAll('#jobs-list .list-item').length === 2")
        page.locator(f"[data-job='{JOB_B}']").click()
        page.locator(f"[data-job='{JOB_A}']").click()
        for _ in range(200):
            if len(held) == 3:
                break
            page.wait_for_timeout(50)
        self.assertEqual(len(held), 3)
        stale = json.dumps([{"name": "STALE", "messages": []}])
        held[2].continue_()
        _wait_text(page, "trajectory-title", "A-first")
        held[0].fulfill(status=200, content_type="application/json", body=stale)
        held[1].fulfill(status=200, content_type="application/json", body=stale)
        page.wait_for_timeout(300)
        self.assertEqual(page.locator("#trajectory-title").inner_text(), "A-first")
        self.assertNotIn("STALE", page.locator("#trajectories-list").inner_text())

        page.unroute(self._trajectories_url(JOB_B))
        page.route(self._trajectories_url(JOB_B), self._fail)
        page.locator(f"[data-job='{JOB_B}']").click()
        _wait_text(page, "trajectory-count", "Unavailable")

    def test_hung_job_request_times_out(self) -> None:
        """A reply that never comes is abandoned after the fetch deadline."""
        page = self._page()
        page.clock.install()
        page.route(self._trajectories_url(JOB_A), self._never_answer)
        self._open(page)
        _wait_text(page, "trajectory-count", "Loading...")
        page.clock.run_for(61_000)
        _wait_text(page, "trajectory-count", "Unavailable")

    def test_narrow_screen_keeps_the_transcript_visible(self) -> None:
        """On a phone-sized screen the lists stack and the transcript keeps
        a usable, on-screen area."""
        page = self._page(width=400)
        self._open(page)
        page.wait_for_selector("#messages-container .message")
        box = page.locator("#messages-container").bounding_box()
        assert box is not None
        self.assertGreaterEqual(box["x"], 0)
        self.assertGreater(box["width"], 300)
        self.assertGreater(box["height"], 100)
        self.assertLess(box["y"], 900)
