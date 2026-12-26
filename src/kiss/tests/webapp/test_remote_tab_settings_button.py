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

The live test boots the production ``RemoteAccessServer`` + headless
Chromium and asserts, on computed styles, that the "..." menu is a
rounded, elevated surface whose items have touch padding and a hover
fill, that the Settings row renders in the panel at a clickable size
with a visible gear icon before its name, and that clicking it opens
the settings panel and closes the open "..." menu.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from playwright.sync_api import expect, sync_playwright

from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.webapp.test_codex_task_panel_style import live_remote_server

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
    menuRadius: parseFloat(getComputedStyle(menu).borderTopLeftRadius),
    menuBackground: getComputedStyle(menu).backgroundColor,
    menuShadow: getComputedStyle(menu).boxShadow,
    menuItemPadding: parseFloat(
      getComputedStyle(menu.querySelector('.more-menu-item')).paddingTop),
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
    with live_remote_server(tmp_path) as port:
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
                item = page.locator(
                    "#more-menu .more-menu-item:not(:disabled):visible"
                ).first
                rest_background = item.evaluate(
                    "e => getComputedStyle(e).backgroundColor"
                )
                item.hover()
                expect(item).not_to_have_css(
                    "background-color", rest_background
                )
                page.click("#settings-row")
                page.wait_for_selector(
                    "#settings-panel.open", state="attached"
                )
                after = page.evaluate(_MEASURE_JS)
            finally:
                browser.close()

    assert measured["hasMenu"] and measured["hasItem"], repr(measured)
    assert measured["menuOpen"], (
        'clicking "..." must open the overflow menu; ' + repr(measured)
    )
    # The menu is a floating surface on the remote palette, its items
    # have touch padding and a hover fill.
    assert measured["menuRadius"] > 0, repr(measured)
    assert measured["menuBackground"] != "rgba(0, 0, 0, 0)", repr(measured)
    assert measured["menuShadow"] != "none", repr(measured)
    assert measured["menuItemPadding"] >= 6, repr(measured)
    assert rest_background == "rgba(0, 0, 0, 0)", rest_background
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
