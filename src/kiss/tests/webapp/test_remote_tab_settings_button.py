# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests: the Settings row of the remote webapp, and the composer's
"..." menu it left.

The Settings control used to be a gear pill that ``renderTabBar()``
appended to ``#tab-bar`` (and once regressed into rendering as a tiny
dot there), then an item of the input footer's "..." overflow menu, then
a button of the strip under the Chats list, then the first icon button
of the strip under the task-info panel.  It is a row of the Chats panel
(``#sidebar`` / ``#settings-row`` in ``chat.html``), under the Projects
row and over the search box; the menu (``#more-btn`` / ``#more-menu``)
keeps mic, share, attach and the Home Screen item.

Static tests pin the CSS wiring (the menu surface and item rules exist
in ``remote-codex.css``); the live test boots the production
``RemoteAccessServer`` + headless Chromium and asserts the Settings
row renders in the panel at a clickable size with a visible gear icon
before its name, and that clicking it opens the settings panel and
closes an open "..." menu.
"""

from __future__ import annotations

import asyncio
import re
import threading
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.webapp.design_tokens import inline_design_tokens

MEDIA_DIR = (
    Path(__file__).resolve().parents[2] / "webapp" / "media"
)
CODEX_CSS = MEDIA_DIR / "remote-codex.css"


def _find_rule(css: str, selector: str) -> str:
    """Union of declaration bodies of every ``body.remote-chat``-scoped
    rule for *selector*, or fail."""
    pattern = (
        r"body\.remote-chat[^{,]*"
        + re.escape(selector)
        + r"\s*(?:,[^{]*)?\{([^}]*)\}"
    )
    bodies = re.findall(pattern, css)
    assert bodies, f"body.remote-chat scoped rule for {selector!r} missing"
    return "\n".join(bodies)


def test_remote_codex_defines_more_menu_surface() -> None:
    """remote-codex.css must restyle the "..." menu as a floating
    surface (rounded, elevated, on the remote palette)."""
    css = CODEX_CSS.read_text(encoding="utf-8")
    rule = _find_rule(css, "#more-menu")
    assert "border-radius" in rule, rule
    assert "background" in rule, rule
    assert "box-shadow" in rule, rule


def test_remote_codex_styles_more_menu_items() -> None:
    """remote-codex.css must give the menu items comfortable touch
    padding and a hover treatment."""
    css = inline_design_tokens(CODEX_CSS.read_text(encoding="utf-8"))
    rule = _find_rule(css, ".more-menu-item")
    m_pad = re.search(r"padding:\s*(\d+)px", rule)
    assert m_pad and int(m_pad.group(1)) >= 6, (
        ".more-menu-item needs touch-friendly padding; " f"got: {rule!r}"
    )
    hover = _find_rule(css, ".more-menu-item:hover:not(:disabled)")
    assert "background" in hover, hover


def _start_live_server(
    tmp_path: Path,
    ready: threading.Event,
    done: threading.Event,
    state: dict[str, object],
) -> None:
    """Boot the production ``RemoteAccessServer`` until *done* is set.

    Stores the bound ephemeral port in ``state['port']`` (or the
    startup exception in ``state['error']``) and sets *ready*.
    """
    from kiss.server.web_server import RemoteAccessServer
    from kiss.tests.local_ws import _generate_self_signed_cert

    certfile = tmp_path / "cert.pem"
    keyfile = tmp_path / "key.pem"
    _generate_self_signed_cert(certfile, keyfile)

    async def scenario() -> None:
        server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            work_dir=str(tmp_path),
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=tmp_path / "remote-url.json",
            local_endpoint_file=tmp_path / "sorcar-local.json",
        )
        started = False
        try:
            await server.start_async()
            started = True
            assert server._ws_server is not None
            state["port"] = next(
                iter(server._ws_server.sockets)
            ).getsockname()[1]
            ready.set()
            while not done.is_set():
                await asyncio.sleep(0.02)
        except BaseException as exc:  # pragma: no cover - defensive
            state["error"] = exc
            ready.set()
        finally:
            if started:
                await server.stop_async()


    asyncio.run(scenario())


_MEASURE_JS = r"""
(() => {
  const menu = document.getElementById('more-menu');
  const item = document.getElementById('settings-row');
  const svg = item ? item.querySelector('svg') : null;
  if (!menu || !item || !svg) {
    return {hasMenu: !!menu, hasItem: !!item, hasSvg: !!svg};
  }
  const itemRect = item.getBoundingClientRect();
  const svgRect = svg.getBoundingClientRect();
  const nameRect = item.querySelector('span').getBoundingClientRect();
  const above = item.previousElementSibling;
  const aboveRect = above.getBoundingClientRect();
  const below = item.nextElementSibling;
  const panelRect = document.getElementById('sidebar').getBoundingClientRect();
  const hit = document.elementFromPoint(
    itemRect.left + itemRect.width / 2,
    itemRect.top + itemRect.height / 2,
  );
  return {
    hasMenu: true,
    hasItem: true,
    hasSvg: true,
    menuOpen: menu.classList.contains('open'),
    tag: item.tagName,
    aboveId: above.id,
    belowClass: below.className,
    inMenu: menu.contains(item),
    reachable: !!hit && item.contains(hit),
    itemLeft: itemRect.left,
    itemTop: itemRect.top,
    itemRight: itemRect.right,
    itemWidth: itemRect.width,
    itemHeight: itemRect.height,
    aboveLeft: aboveRect.left,
    aboveBottom: aboveRect.bottom,
    aboveWidth: aboveRect.width,
    belowTop: below.getBoundingClientRect().top,
    panelLeft: panelRect.left,
    panelRight: panelRect.right,
    fontSize: parseFloat(getComputedStyle(item).fontSize),
    svgRight: svgRect.right,
    svgWidth: svgRect.width,
    svgHeight: svgRect.height,
    nameLeft: nameRect.left,
    label: item.textContent.trim(),
    expanded: item.getAttribute('aria-expanded'),
    controls: item.getAttribute('aria-controls'),
  };
})()
"""


@pytest.mark.timeout(180)
def test_live_settings_row_in_the_chats_panel(
    tmp_path: Path,
) -> None:
    """On the live remote page the Settings row of the Chats panel is a
    real clickable button as wide as the Projects row it stands under,
    with a visible gear before its name; clicking it opens the settings
    panel and closes the "..." menu left open."""
    ready = threading.Event()
    done = threading.Event()
    state: dict[str, object] = {}
    thread = threading.Thread(
        target=_start_live_server,
        args=(tmp_path, ready, done, state),
        daemon=True,
    )
    thread.start()
    try:
        assert ready.wait(30), "RemoteAccessServer failed to start"
        startup_error = state.get("error")
        if isinstance(startup_error, BaseException):
            raise AssertionError(
                "RemoteAccessServer startup failed"
            ) from startup_error
        port = state["port"]

        with sync_playwright() as p:
            browser = p.chromium.launch(
                args=["--ignore-certificate-errors"]
            )
            try:
                page = browser.new_page(
                    ignore_https_errors=True,
                    viewport={"width": 1400, "height": 900},
                )
                goto_retrying_network_change(
                    page,
                    f"https://127.0.0.1:{port}/",
                    wait_until="domcontentloaded",
                )
                page.wait_for_selector("#more-btn", state="attached")
                page.wait_for_timeout(200)
                page.click("#more-btn")
                page.wait_for_selector("#more-menu.open", state="visible")
                measured = page.evaluate(_MEASURE_JS)
                page.click("#settings-row")
                page.wait_for_selector(
                    "#settings-panel.open", state="attached"
                )
                after = page.evaluate(_MEASURE_JS)
            finally:
                browser.close()
    finally:
        done.set()
        thread.join(timeout=30)
    assert not thread.is_alive(), "RemoteAccessServer failed to stop"
    thread_error = state.get("error")
    if isinstance(thread_error, BaseException):
        raise AssertionError(
            "RemoteAccessServer thread failed"
        ) from thread_error

    assert measured["hasMenu"] and measured["hasItem"], repr(measured)
    assert measured["menuOpen"], (
        'clicking "..." must open the overflow menu; ' + repr(measured)
    )
    assert measured["hasSvg"], (
        "the Settings row must contain a gear SVG child; "
        + repr(measured)
    )
    assert measured["svgWidth"] == measured["svgHeight"] >= 12, (
        "settings gear SVG must render as a visible square; got: " + repr(measured)
    )
    assert measured["svgWidth"] == pytest.approx(measured["fontSize"], abs=0.5), (
        "the gear is as tall as the row's text; got: " + repr(measured)
    )
    assert not measured["inMenu"], (
        "Settings is no item of the overflow menu; " + repr(measured)
    )
    assert measured["aboveId"] == "projects-row", (
        "Settings stands under the Projects row; " + repr(measured)
    )
    assert "history-search-row" in measured["belowClass"].split(), (
        "Settings stands over the search box; " + repr(measured)
    )
    assert measured["itemTop"] == pytest.approx(measured["aboveBottom"], abs=0.5), (
        "the Settings row abuts the Projects row; " + repr(measured)
    )
    assert measured["itemTop"] + measured["itemHeight"] <= measured["belowTop"], (
        "the Settings row ends above the search row; " + repr(measured)
    )
    assert (measured["itemLeft"], measured["itemWidth"]) == (
        measured["aboveLeft"], measured["aboveWidth"]
    ), "the Settings row is set as the Projects row is; " + repr(measured)
    assert measured["panelLeft"] <= measured["itemLeft"], repr(measured)
    assert measured["itemRight"] <= measured["panelRight"], repr(measured)
    panel_width = measured["panelRight"] - measured["panelLeft"]
    assert measured["tag"] == "BUTTON" and measured["itemHeight"] >= 28, (
        "the Settings row must be a clickable button; got: " + repr(measured)
    )
    assert measured["itemWidth"] > panel_width / 2, (
        "the Settings row must span the Chats panel; got: " + repr(measured)
    )
    assert measured["reachable"], (
        "nothing may cover the settings row; " + repr(measured)
    )
    assert measured["label"] == "Settings", repr(measured)
    assert measured["svgRight"] <= measured["nameLeft"], (
        "the gear stands before the row's name; " + repr(measured)
    )
    assert measured["controls"] == "settings-panel", repr(measured)
    assert (measured["expanded"], after["expanded"]) == ("false", "true"), (
        "the row says whether its panel is open; " + repr(after)
    )
    assert not after["menuOpen"], (
        "a click on Settings must close the open menu; " + repr(after)
    )
