# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""What Chromium shows of the card of a sign-in that waits for its user.

The card (``media/signInCard.js``) has the page to open and the one-time
code of a sign-in with Google or Okta.  A host of the card is tested where
its daemon is (the Settings sheet's "Access my machine from the Internet"
in ``test_tunnel_backends``): the test opens the daemon's real page here,
presses a sign-in button and has the browser measure what it then renders.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from typing import Any

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Locator, Page, async_playwright

_FACTS_JS = """
([host, buttons]) => {
  const box = el => {
    const r = el.getBoundingClientRect();
    return {x: r.x, y: r.y, w: r.width, h: r.height};
  };
  const card = document.querySelector(host + ' .sign-in-card');
  const url = card.querySelector('.sign-in-card-url');
  const code = card.querySelector('.sign-in-card-code');
  const expiry = card.querySelector('.sign-in-card-expiry');
  const cardStyle = getComputedStyle(card);
  return {
    viewport: {w: innerWidth, h: innerHeight},
    card: box(card),
    cardBorderPx: parseFloat(cardStyle.borderTopWidth),
    cardBackground: cardStyle.backgroundColor,
    url: box(url),
    urlText: url.textContent,
    urlHref: url.getAttribute('href') || '',
    urlFontPx: parseFloat(getComputedStyle(url).fontSize),
    code: box(code),
    codeText: code.textContent,
    codeFontPx: parseFloat(getComputedStyle(code).fontSize),
    codeFontFamily: getComputedStyle(code).fontFamily,
    copyButtons: Array.from(card.querySelectorAll('.sign-in-card-copy'), box),
    waiting: card.querySelector('.sign-in-card-wait').textContent,
    expiry: expiry ? expiry.textContent : '',
    buttons: Array.from(document.querySelectorAll(buttons), b => ({
      id: b.id,
      bottom: b.getBoundingClientRect().bottom,
      disabled: b.disabled,
      ariaDisabled: b.getAttribute('aria-disabled'),
      opacity: parseFloat(getComputedStyle(b).opacity),
    })),
  };
}
"""


async def _goto(page: Page, url: str) -> None:
    """Load *url*, up to three times while Chromium aborts it with ``ERR_NETWORK_CHANGED``.

    A network interface that appears or disappears on the host aborts every
    request in flight (``conftest.goto_retrying_network_change`` is the same
    rule for the sync API).  Any other failure, or a third one, is raised.
    """
    for attempt in range(3):
        try:
            await page.goto(url)
            return
        except PlaywrightError as exc:
            if "net::ERR_NETWORK_CHANGED" not in str(exc) or attempt == 2:
                raise
            await asyncio.sleep(1.0)


@contextlib.asynccontextmanager
async def open_page(url: str, visitor: str = "") -> AsyncIterator[Page]:
    """Open the daemon's page at *url* in headless Chromium, closed when the block ends.

    The page may read and write the clipboard, as a page its user clicks in.

    Args:
        url: The address of the daemon's page.
        visitor: The address a visitor from the Internet comes from
            (``X-Forwarded-For``, as a tunnel's client hands one over); empty
            for a browser on the daemon's machine.
    """
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()
        try:
            context = await browser.new_context(
                viewport={"width": 1280, "height": 800},
                service_workers="block",
                extra_http_headers={"X-Forwarded-For": visitor} if visitor else None,
            )
            await context.grant_permissions(["clipboard-read", "clipboard-write"])
            page = await context.new_page()
            await _goto(page, url)
            yield page
        finally:
            await browser.close()


async def card_facts(page: Page, host: str, buttons: str) -> dict[str, Any]:
    """Measure the card that *page* shows in *host*, once it is visible.

    Args:
        page: The daemon's page, a sign-in button of which was pressed.
        host: Selector of the element the card is put in.
        buttons: Selector of the sign-in buttons the card belongs to.

    Returns:
        The window's size (``viewport``); the boxes (``x``, ``y``, ``w``,
        ``h``) of the ``card``, of the page's address (``url``), of the
        ``code`` and of the ``copyButtons``; the card's ``cardBorderPx`` and
        ``cardBackground``; ``urlText``, ``urlHref`` (empty: no link),
        ``urlFontPx``, ``codeText``, ``codeFontPx``, ``codeFontFamily``; the
        ``waiting`` notice and the ``expiry`` countdown (empty: none); and of
        each of the ``buttons`` its ``id``, the ``bottom`` of its box,
        ``disabled``, ``ariaDisabled`` and ``opacity``.
    """
    await page.wait_for_selector(f"{host} .sign-in-card", state="visible")
    facts: dict[str, Any] = await page.evaluate(_FACTS_JS, [host, buttons])
    return facts


async def copied(page: Page, button: Locator) -> str:
    """Press the copy *button* of the card on *page*; return what the clipboard then holds.

    The clipboard is emptied first and read until it holds something.  The
    button itself says that it copied for a moment only, which a browser
    on a busy host shows and takes back before anybody has looked.
    """
    await page.evaluate("navigator.clipboard.writeText('')")
    await button.click()
    async with asyncio.timeout(30):
        while not (text := str(await page.evaluate("navigator.clipboard.readText()"))):
            await asyncio.sleep(0.05)
    return text


def _inside(inner: dict[str, float], outer: dict[str, float]) -> bool:
    """Whether the box *inner*, which is not empty, lies within the box *outer*."""
    return (
        inner["w"] > 0
        and inner["h"] > 0
        and inner["x"] >= outer["x"] - 0.5
        and inner["y"] >= outer["y"] - 0.5
        and inner["x"] + inner["w"] <= outer["x"] + outer["w"] + 0.5
        and inner["y"] + inner["h"] <= outer["y"] + outer["h"] + 0.5
    )


def check_prominent(facts: dict[str, Any]) -> None:
    """Fail unless *facts* (:func:`card_facts`) are those of a card nobody misses.

    The card lies whole inside the window, a bordered and tinted box within
    32 px under the sign-in buttons.  The page's address and the code lie
    inside it, each with a copy button of at least 20 px; the code is set
    in a monospace font of 18 px or more, at least 1.4 times the address's.
    Every sign-in button is disabled, for assistive technology as well, and
    dimmed to half its opacity or less.
    """
    card = facts["card"]
    window = {"x": 0, "y": 0, **facts["viewport"]}
    assert _inside(card, window), f"the card is not whole inside the window: {facts}"
    assert facts["cardBorderPx"] >= 1, facts
    assert facts["cardBackground"] != "rgba(0, 0, 0, 0)", facts
    gap = card["y"] - max(button["bottom"] for button in facts["buttons"])
    assert 0 <= gap <= 32, f"the card is {gap} px under the sign-in buttons: {facts}"
    for part in (facts["url"], facts["code"], *facts["copyButtons"]):
        assert _inside(part, card), f"{part} is not inside the card: {facts}"
    assert len(facts["copyButtons"]) == 2, facts
    assert all(min(copy["w"], copy["h"]) >= 20 for copy in facts["copyButtons"]), facts
    assert "monospace" in facts["codeFontFamily"], facts
    assert facts["codeFontPx"] >= max(18, 1.4 * facts["urlFontPx"]), facts
    for button in facts["buttons"]:
        assert button["disabled"] and button["ariaDisabled"] == "true", facts
        assert button["opacity"] <= 0.5, facts
