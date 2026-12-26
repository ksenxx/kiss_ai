# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""In Chromium, over a real WebSocket: a tab opened around a reconnect keeps its place.

After a reconnect the transport sends what was queued during the outage
and a ``ping``; until the daemon's ``pong`` confirms that batch, whatever
the page posts is held back behind it, through as many reconnects as it
takes.  A tab the user opens meanwhile was therefore never announced: a
snapshot of the daemon's tabs that omits it is no verdict on it, and the
tab, with the draft typed into it, stays until the daemon answers the
open itself.  A batch whose connection died before its ``pong`` is sent
again with the same tokens, and the page's ``ready`` goes out once per
connection.

The page is the one the daemon serves, in Chromium.  Its socket ends at
:class:`LoopbackPeer`, which answers nothing by itself: the test holds
each handshake where the scenario needs it (before the ``pong``, with
the server unreachable) and reads the frames that arrived.  The tab is
opened and picked through the page's own ``_testApi`` (the "New chat"
button would first retire the idle chat it leaves, another scenario);
the draft is typed into the composer.

The registry rules that need no socket stay in the jsdom suite
``src/kiss/webapp/test/tabsMirrorReview.test.js``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from playwright.sync_api import Page

from kiss.tests.webapp.loopback_ws_peer import (
    RECORD_MESSAGES_JS,
    LoopbackPeer,
    PeerConnection,
    admit,
    deliver,
    lose,
)

_ROOT = {"tabId": "t1", "chatId": "", "title": "one", "workDir": ""}
# A snapshot another surface caused: it lists the daemon's one tab.
_UNRELATED = {"type": "tabs_state", "tabs": [_ROOT], "acks": ["other-surface"]}
_TAB_IDS_JS = "() => Array.from(window._testApi.openTabs(), tab => tab.id)"
_QUEUE_A_COMMAND_JS = "() => window.acquireTransport().postMessage({type: 'getSettings'})"


@pytest.fixture
def peer() -> Iterator[LoopbackPeer]:
    """A loopback daemon the test answers for."""
    with LoopbackPeer() as serving:
        yield serving


@pytest.fixture
def page(_browser) -> Iterator[Page]:
    """A fresh page of the module's Chromium that records what its transport hands the app."""
    context = _browser.new_context(viewport={"width": 1100, "height": 700})
    try:
        opened = context.new_page()
        opened.add_init_script(RECORD_MESSAGES_JS)
        yield opened
    finally:
        context.close()


def _first_session(page: Page, peer: LoopbackPeer) -> PeerConnection:
    """Open the page: its first session is up, its first batch confirmed, and it has one tab."""
    page.goto(peer.url)
    first = admit(page, peer.accept(0))
    first.frame("ping")
    first.send({"type": "pong"})
    deliver(page, first, {"type": "tabs_state", "tabs": [_ROOT], "acks": []})
    assert page.evaluate(_TAB_IDS_JS) == ["t1"]
    return first


def _reconnect(page: Page, peer: LoopbackPeer, index: int) -> PeerConnection:
    """Bring *peer* back; the page's *index*-th connection is admitted and its batch sent."""
    peer.refusing = False
    return admit(page, peer.reconnect(page, index))


def _open_a_tab(page: Page) -> str:
    """Open a second chat tab beside ``t1``; return its id."""
    page.evaluate("() => { window._testApi.createNewTab(); }")
    ids: list[str] = page.evaluate(_TAB_IDS_JS)
    assert len(ids) == 2 and ids[0] == "t1", ids
    return ids[1]


def _opens(peer: LoopbackPeer, live: PeerConnection | None) -> list[dict[str, Any]]:
    """Every ``openTab`` the page has sent, once what it sent on *live* has arrived."""
    if live is not None:
        live.settle()
    return peer.sent("openTab")


@pytest.mark.parametrize("opened_offline", [False, True], ids=["online", "offline"])
def test_a_tab_opened_behind_an_unconfirmed_batch_survives_the_reconnects(
    page: Page, peer: LoopbackPeer, opened_offline: bool,
) -> None:
    """The open waits behind a batch whose ``pong`` is outstanding: unrelated snapshots leave
    the tab and its draft alone, and the open goes out once, after the ``pong``."""
    lose(page, peer, _first_session(page, peer))
    page.evaluate(_QUEUE_A_COMMAND_JS)
    second = _reconnect(page, peer, 1)
    second.frame("getSettings")
    if opened_offline:
        lose(page, peer, second)

    new_id = _open_a_tab(page)
    page.fill("#task-input", "unsent draft")
    assert _opens(peer, None if opened_offline else second) == [], "the open is held back"
    if not opened_offline:
        lose(page, peer, second)

    connection = _reconnect(page, peer, 2)
    deliver(page, connection, _UNRELATED)
    assert page.evaluate(_TAB_IDS_JS) == ["t1", new_id], "an unrelated snapshot dropped the tab"
    if opened_offline:
        lose(page, peer, connection)
        connection = _reconnect(page, peer, 3)
        deliver(page, connection, _UNRELATED)
        assert page.evaluate(_TAB_IDS_JS) == ["t1", new_id], "the second reconnect dropped it"
    assert _opens(peer, connection) == [], "the open went out before the batch was confirmed"

    connection.send({"type": "pong"})
    announced = connection.frame("openTab")
    assert announced["tabId"] == new_id
    listed = {"tabId": new_id, "chatId": "", "title": announced["title"], "workDir": ""}
    deliver(
        page,
        connection,
        {"type": "tabs_state", "tabs": [_ROOT, listed], "acks": [announced["ack"]]},
    )
    assert page.evaluate(_TAB_IDS_JS) == ["t1", new_id]
    assert _opens(peer, connection) == [announced], "the open goes out once"
    page.evaluate("id => { window._testApi.switchToTab(id); }", new_id)
    assert page.input_value("#task-input") == "unsent draft"


def test_an_open_sent_again_is_settled_by_the_answer_that_names_it(
    page: Page, peer: LoopbackPeer,
) -> None:
    """The connection dies between the open and its ``pong``: the open is sent again with the
    same token, an unrelated snapshot leaves the tab, and the daemon's answer to the token,
    which no longer lists the tab (it was closed elsewhere), removes it."""
    lose(page, peer, _first_session(page, peer))
    new_id = _open_a_tab(page)
    second = _reconnect(page, peer, 1)
    announced = second.frame("openTab")
    assert announced["tabId"] == new_id
    lose(page, peer, second)

    third = _reconnect(page, peer, 2)
    third.frame("openTab")
    assert _opens(peer, third) == [announced, announced], "the batch is sent again as it was"
    deliver(page, third, _UNRELATED)
    assert page.evaluate(_TAB_IDS_JS) == ["t1", new_id], "an unrelated snapshot dropped the tab"

    deliver(page, third, {"type": "tabs_state", "tabs": [_ROOT], "acks": [announced["ack"]]})
    assert page.evaluate(_TAB_IDS_JS) == ["t1"], "the answer that names the open rules"
    third.send({"type": "pong"})
    deliver(page, third, _UNRELATED)
    assert _opens(peer, third) == [announced, announced], "a third open went out"


def test_ready_goes_out_once_on_the_connection_after_a_lost_pong(
    page: Page, peer: LoopbackPeer,
) -> None:
    """A reconnect dies before its ``pong``: the connection after it carries one ``ready``."""
    lose(page, peer, _first_session(page, peer))
    page.evaluate(_QUEUE_A_COMMAND_JS)
    lose(page, peer, _reconnect(page, peer, 1))

    third = _reconnect(page, peer, 2)
    third.send({"type": "pong"})
    third.frame("ready")
    deliver(page, third, _UNRELATED)
    third.settle()
    assert len(third.frames("ready")) == 1
