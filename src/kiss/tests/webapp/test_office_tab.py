# Author: Koushik Sen (ksen@berkeley.edu)
"""The strip's Office button on the real page of a live daemon (``kiss/server/office.py``).

Without a sign-in to a tunnel server the daemon's refusal is shown as an
error notification and no tab opens.  Signed in to a real ``kiss-relay``
that fronts a real ``kiss-office``, the button opens a tab whose sandboxed
iframe shows the office to the machine's user.  That test needs the two
binaries (``OFFICE_BIN_DIR``: a directory holding ``kiss-relay`` and
``kiss-office``, as the tests of ``singularity/office`` take it) and is
skipped without them.  Nothing is mocked.
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import threading
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest

from kiss.core.config import machine_home
from kiss.core.utils import atomic_write_text
from kiss.server.office import _pin, pins_path
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_explorer_scm_commands import (
    ExplorerHarness,
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_remote_terminal_tab import (
    _open_page,
    browser,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_sidebar_menus import _show_panel

BIN = os.environ.get("OFFICE_BIN_DIR", "")
WEB = Path(__file__).resolve().parents[4] / "singularity" / "office" / "web"
USER = "ada@example.com"
SANDBOX = "allow-scripts allow-same-origin allow-downloads allow-popups allow-forms"


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _wait_for_office(url: str) -> None:
    deadline = time.monotonic() + 20
    while True:
        try:
            urllib.request.urlopen(url + "/healthz", timeout=5).close()
            return
        except OSError:
            assert time.monotonic() < deadline, "kiss-office did not start behind kiss-relay"
            time.sleep(0.05)


@pytest.fixture
def office(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Sign this machine in to a real relay that fronts a real office; the office's URL."""
    login = machine_home() / "relay" / "credentials.json"
    # The suite's own KISS home, never the user's: a real sign-in is not written over.
    assert os.environ.get("KISS_HOME") == str(machine_home()) and not login.exists()
    relay_bin, data = str(Path(BIN) / "kiss-relay"), tmp_path / "relay"
    url, backend = f"http://127.0.0.1:{_free_port()}", f"127.0.0.1:{_free_port()}"
    added = subprocess.run(
        [relay_bin, "admin", "-data", str(data), "add", "alpha"],
        capture_output=True, text=True, check=True,
    )
    relay_args = [
        "server", "-zone", "office.test", "-api-listen", url.removeprefix("http://"),
        "-sni-listen", f"127.0.0.1:{_free_port()}", "-frps-vhost", "", "-data", str(data),
        "-allowed-users", str(data / "none"), "-office", f"http://{backend}",
    ]
    office_args = ["--listen", backend, "--relay", url, "--data", str(tmp_path / "office")]
    env = {**os.environ, "CLOUDFLARE_DNS_API_TOKEN": "none", "CLOUDFLARE_DNS_ZONE_ID": "none"}
    quiet = subprocess.DEVNULL
    procs = [
        subprocess.Popen([relay_bin, *relay_args], env=env, stdout=quiet, stderr=quiet),
        subprocess.Popen(
            [str(Path(BIN) / "kiss-office"), *office_args, "--web", str(WEB)],
            stdout=quiet, stderr=quiet,
        ),
    ]
    try:
        _wait_for_office(url + "/office")
        saved = {"relay": url, "name": "alpha", "email": USER, "token": added.stdout.strip()}
        login.parent.mkdir(parents=True, exist_ok=True)
        login.write_text(json.dumps(saved))
        monkeypatch.setenv("KISS_RELAY_URL", url)
        monkeypatch.delenv("KISS_RELAY_NAME", raising=False)
        monkeypatch.delenv("KISS_OFFICE_URL", raising=False)
        yield url + "/office"
    finally:
        login.unlink(missing_ok=True)
        pins_path().unlink(missing_ok=True)
        for proc in procs:
            proc.terminate()
            proc.wait(10)


def _saving_the_pins(held: dict[str, object]) -> bool:
    return held["target"] == pins_path()


def test_keys_of_two_offices_saved_at_once_are_both_kept() -> None:
    """An office's key saved while another worker saves the key of another office is not lost."""
    assert os.environ.get("KISS_HOME") == str(machine_home()) and not pins_path().exists()
    pins = {f"https://{name}.example/office": name * 96 for name in "ab"}
    workers = [threading.Thread(target=_pin, args=pin) for pin in pins.items()]
    try:
        with Pause(atomic_write_text.__code__, _saving_the_pins) as first_save:
            workers[0].start()
            assert first_save.paused.wait(30)
            workers[1].start()
            workers[1].join(1)  # ends at once where nothing makes it wait for the first
        for worker in workers:
            worker.join(30)
        assert json.loads(pins_path().read_text()) == pins
    finally:
        pins_path().unlink(missing_ok=True)


def test_office_button_without_a_sign_in_says_why(browser, harness: ExplorerHarness) -> None:  # noqa: F811
    context, page = _open_page(browser, harness)
    try:
        _show_panel(page)
        page.click("#office-btn")
        toast = page.locator(".kiss-notification[data-notification-id='office-open-error']")
        toast.wait_for(timeout=30000)
        assert "needs this machine to be signed in to a KISS tunnel server" in toast.inner_text()
        assert page.locator("iframe.office-frame").count() == 0
    finally:
        context.close()


@pytest.mark.skipif(not BIN, reason="needs OFFICE_BIN_DIR: the kiss-relay and kiss-office binaries")
def test_office_button_opens_the_office_in_a_sandboxed_frame(
    browser, harness: ExplorerHarness, office: str,  # noqa: F811
) -> None:
    context, page = _open_page(browser, harness)
    try:
        light = page.evaluate("document.body.classList.contains('light-theme')")
        _show_panel(page)
        page.click("#office-btn")
        frame = page.locator("#content-tab-area .office-tab-view > iframe.office-frame")
        frame.wait_for(state="visible", timeout=30000)
        assert "Office" in page.locator("#content-tab-list .active").inner_text()
        assert frame.get_attribute("sandbox") == SANDBOX
        assert frame.get_attribute("referrerpolicy") == "no-referrer"
        link = re.escape(office) + r"/#t=[\w-]+&k=[0-9a-f]{96}&theme="
        assert re.fullmatch(link + ("light" if light else "dark"), frame.get_attribute("src") or "")
        # The frame fills the tab's view.
        view = page.locator("#content-tab-area .office-tab-view").bounding_box()
        assert frame.bounding_box() == view and view["width"] > 300 and view["height"] > 300
        # The office's own page redeemed the ticket: it names the daemon's user and the machine.
        inside = page.frame_locator("iframe.office-frame")
        inside.locator("body[data-status='online']").wait_for(timeout=30000)
        assert f"ada <{USER}> on alpha" in inside.locator("#status").inner_text()
    finally:
        context.close()
