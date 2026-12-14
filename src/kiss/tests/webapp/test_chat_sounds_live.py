# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The chat sounds, end to end: a real page, a real daemon, a registered machine.

The webapp served by a local ``RemoteAccessServer`` is opened in a
real headless Chromium under its normal autoplay policy (no flag): the
user picks the registered machine "box" in the chat header, types a
task and presses Enter, as they would.  The page plays
``media/chat-send.mp3`` for the message it just sent
(``playSendSound`` in ``main.js``).  "box" is a second daemon with
a fake model whose every answer is a ``finish`` call (see
:mod:`kiss.tests.server.test_remote_tabs`); its ``task_done`` is
relayed to the page, which then plays ``media/chat-receive.mp3``
(``playReceiveSound``), the typing having been the gesture the policy
wants.

Nothing in the page is replaced.  The proof of playback is Chromium's
own media log (what ``chrome://media-internals`` shows), read over the
DevTools protocol's ``Media`` domain: the player the page created for
a clip's URL goes through ``kPlay`` and reaches ``kEnded``.  A player
that was only created (``new Audio(url)`` preloads the clip) logs its
``kLoad`` but never ``kPlay``, so a fetch alone would not pass.

A second page opened to watch (tabs are the same on every surface, so
it shows the same chat) sounds the next finish too, on its own player,
and no "sent" clip: it sent nothing.  Last, the first page's Settings
boxes (the "..." menu > Settings > Sounds), one for each sound: with
"Chat finished" unticked the next task still sounds "sent" there and
makes no "received" player, while the watching page, unmuted, sounds
its finish; with "Message sent" unticked too, the task after it makes
no player there at all.

The clips are soft: each one the daemon serves, decoded by the browser
that plays it (Web Audio), stays under the ceiling the renderer's own
test states (``test_make_chat_sounds.test_the_clips_are_soft``).

The autoplay refusal itself (a ``play()`` rejected with
``NotAllowedError`` on a page without a gesture, sounded at the next
one) is not reachable here: headless Chromium resolves ``play()`` on
an untouched page whatever ``--autoplay-policy`` says (measured on
1243), so that path is exercised by the jsdom suite
``test/chatSounds.test.js`` with the rejection the browser would
give, as is the "received" clip of a question (the fake model asks
none).

Under full-suite load Chromium drops requests in flight with
``net::ERR_NETWORK_CHANGED`` whenever a host interface appears or
goes away (other jobs' Docker containers add and remove veth links
all the time).  A navigation that dies that way is retried as the
sync tests do with ``conftest.goto_retrying_network_change``; a
clip download cut short that way is the page's own business: it
fetches the "received" clip again on a fresh player (``playerFailed``
in ``media/kissSounds.js``), so a finish may leave a second clip
player that never started beside the one that played, and it drops
the "sent" clip, which is then one that was made and never played
(``MediaLog.cut_short``).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from typing import Any

from playwright.async_api import Browser, BrowserContext, Page, async_playwright
from playwright.async_api import Error as PlaywrightError

from kiss.tests.scripts.test_make_chat_sounds import LOUD_RMS
from kiss.tests.server.test_remote_tabs import RemoteTabsHarness

CLIP = "/media/chat-receive.mp3?v="
SEND_CLIP = "/media/chat-send.mp3?v="

# The peak and the RMS level of the clip at a URL, decoded by the browser.
_CLIP_LEVEL_JS = """async (url) => {
  const bytes = await (await fetch(url)).arrayBuffer();
  const clip = await new OfflineAudioContext(1, 1, 44100).decodeAudioData(bytes);
  const samples = clip.getChannelData(0);
  let peak = 0;
  let squares = 0;
  for (const sample of samples) {
    peak = Math.max(peak, Math.abs(sample));
    squares += sample * sample;
  }
  return [peak, Math.sqrt(squares / samples.length)];
}"""
# What the browser keeps for the box "Message sent", for the box "Chat
# finished" and for the one box there was for both.
_KEPT_SOUNDS_JS = (
    "['kissSendSound', 'kissFinishSound', 'kissVictorySound']"
    ".map(key => localStorage.getItem(key))"
)


class MediaLog:
    """One page's media players and their events, from the ``Media`` CDP domain."""

    def __init__(self) -> None:
        self.events: dict[str, list[dict[str, Any]]] = {}
        # The URLs of the requests the host's network cut short.
        self.failed_urls: list[str] = []

    @classmethod
    async def attach(cls, context: BrowserContext, page: Page) -> MediaLog:
        """Start recording *page*'s media log."""
        log = cls()
        cdp = await context.new_cdp_session(page)
        cdp.on("Media.playerEventsAdded", log.on_events)
        await cdp.send("Media.enable")
        page.on("requestfailed", log.on_request_failed)
        return log

    def on_events(self, msg: dict[str, Any]) -> None:
        """Record a ``Media.playerEventsAdded`` notification."""
        player = self.events.setdefault(str(msg["playerId"]), [])
        player.extend(json.loads(ev["value"]) for ev in msg["events"])

    def on_request_failed(self, request: Any) -> None:
        """Record a request that died of ``net::ERR_NETWORK_CHANGED``."""
        if "net::ERR_NETWORK_CHANGED" in str(request.failure):
            self.failed_urls.append(str(request.url))

    def cut_short(self, clip: str) -> list[str]:
        """The downloads of *clip* the host's network cut short."""
        return [url for url in self.failed_urls if clip in url]

    def players_of(self, url_part: str) -> list[str]:
        """The ids of the players that loaded a URL containing *url_part*."""
        return [
            pid for pid, evs in self.events.items()
            if any(ev.get("event") == "kLoad" and url_part in ev.get("url", "") for ev in evs)
        ]

    def names(self, player_id: str) -> list[str]:
        """The event names of *player_id*, in order."""
        return [str(ev.get("event")) for ev in self.events[player_id]]

    def played_to_the_end(self, clip: str = CLIP) -> list[str]:
        """The players of *clip* that logged both ``kPlay`` and ``kEnded``.

        Not "``kEnded`` after ``kPlay``": the media pipeline and the
        player report through separate batches, and for the ~0.5 s clip
        the pipeline's ``kEnded`` is often delivered before the player's
        ``kPlay`` (seen on Linux under load).  A preloaded player that
        was never played logs neither.
        """
        return [
            pid for pid in self.players_of(clip)
            if {"kPlay", "kEnded"} <= set(self.names(pid))
        ]

    async def wait_sent(self, count: int, timeout: float = 15.0) -> None:
        """Wait until *count* "sent" players are logged, played to their end or cut short.

        Chromium sends a player's first events a second after it made
        the player, so a player is known here later than it sounded.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            sounded = len(self.played_to_the_end(SEND_CLIP))
            if (
                len(self.players_of(SEND_CLIP)) >= count
                and sounded + len(self.cut_short(SEND_CLIP)) >= count
            ):
                return
            await asyncio.sleep(0.1)
        raise AssertionError(f"{count} \"sent\" clip(s) never played: {self.events}")

    async def wait_played(self, count: int, timeout: float = 15.0) -> None:
        """Wait until *count* clip players have played to their end."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if len(self.played_to_the_end()) >= count:
                return
            await asyncio.sleep(0.1)
        raise AssertionError(f"{count} clip(s) never played to the end: {self.events}")


class TestChatSoundsLive(RemoteTabsHarness):
    """The served page plays "sent" for a typed task and "received" when it finishes."""

    async def _open_page(self, browser: Browser, init_script: str = "") -> tuple[Page, MediaLog]:
        """A fresh, untouched page on the served webapp and its media log.

        *init_script* runs in the page before its own scripts.

        The navigation is made up to three times while it fails with
        ``net::ERR_NETWORK_CHANGED`` (see the module docstring): a
        ``goto`` raising it, or a page whose script died of it and
        whose self-reload (``media/assetLoadGuard.js``) was cut the
        same way, so it ends on Chromium's error page or never shows
        its input.  Any other failure propagates unchanged.
        """
        context = await browser.new_context(
            ignore_https_errors=True, service_workers="block",
            viewport={"width": 1280, "height": 900},
        )
        page = await context.new_page()
        if init_script:
            await page.add_init_script(init_script)
        log = await MediaLog.attach(context, page)
        failures: list[str] = []

        def note_failed_request(request: Any) -> None:
            failures.append(f"{request.url} ({request.resource_type}): {request.failure}")

        page.on("requestfailed", note_failed_request)
        url = f"https://127.0.0.1:{self.server.port}/"
        for attempt in range(3):
            failures.clear()
            try:
                await page.goto(url)
                if page.url.startswith("chrome-error://"):
                    raise PlaywrightError(f"{url} ended on {page.url}")
                await page.wait_for_selector("#task-input", state="visible", timeout=30000)
            except PlaywrightError as exc:
                network_changed = "net::ERR_NETWORK_CHANGED" in str(exc) or any(
                    "net::ERR_NETWORK_CHANGED" in failure for failure in failures
                )
                if not network_changed or attempt == 2:
                    raise AssertionError(
                        f"{url}: {exc} (page at {page.url}; failed requests: {failures})",
                    ) from exc
                await asyncio.sleep(1.0)
                continue
            break
        page.remove_listener("requestfailed", note_failed_request)
        await page.wait_for_function(
            "() => [...document.querySelectorAll('#chat-machine option')]"
            ".some(o => o.value === 'box')",
            timeout=30000,
        )
        return page, log

    async def _type_task_for_box(self, page: Page, tab: str, prompt: str) -> None:
        """Pick "box", type *prompt*, press Enter, and wait for the run to end.

        The end is the daemon's own ``status running:false`` for *tab*
        on the harness connection, which addressed no tab and so gets
        every tab's frames (``_local_clients_for_tab``).
        """
        await page.select_option("#chat-machine", "box")
        await page.click("#task-input")
        await page.keyboard.type(prompt)
        await page.keyboard.press("Enter")
        await self._run_until_idle(tab)

    def _assert_sounded(self, log: MediaLog, count: int, url: str) -> None:
        """*count* finishes sounded on *log*'s page, each once.

        *count* clip players played to their end, every one of them
        created for the clip's *url*; any other clip player never
        started (``kLoad`` without ``kPlay``): its download was cut
        short (``ERR_NETWORK_CHANGED``, see the module docstring) and
        the page fetched the clip again on one of those that played.
        """
        played = log.played_to_the_end()
        self.assertEqual(len(played), count, log.events)
        for pid in log.players_of(CLIP):
            loaded = next(ev for ev in log.events[pid] if ev.get("event") == "kLoad")
            self.assertEqual(loaded["url"], f"https://127.0.0.1:{self.server.port}{url}")
            if pid not in played:
                self.assertNotIn("kPlay", log.names(pid), log.events)

    def _assert_sent(self, log: MediaLog, count: int, url: str) -> None:
        """*count* messages sent from *log*'s page sounded, each once.

        One "sent" player per message, created for the clip's *url*,
        and each played to its end unless the host's network cut its
        download short (see the module docstring).
        """
        players = log.players_of(SEND_CLIP)
        self.assertEqual(len(players), count, log.events)
        for pid in players:
            loaded = next(ev for ev in log.events[pid] if ev.get("event") == "kLoad")
            self.assertEqual(loaded["url"], f"https://127.0.0.1:{self.server.port}{url}")
        sounded = len(log.played_to_the_end(SEND_CLIP))
        self.assertLessEqual(count - len(log.cut_short(SEND_CLIP)), sounded, log.events)

    async def test_typed_task_sounds_sent_and_its_finish_received(self) -> None:
        """Typed task on "box": one "sent" player and one "received" player,
        each played to its end under the browser's own autoplay policy;
        a second surface sounds the finish too; a sound muted in
        Settings makes no player of its clip on that page; and the
        clips served are soft."""
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(headless=True)
            try:
                page, log = await self._open_page(browser)
                tab = str(await page.evaluate("window._testApi.getActiveTabId()"))
                self.assertTrue(tab)
                url = str(await page.evaluate("window.__VOICE__.chatReceiveAudioUrl"))
                self.assertTrue(url.startswith(CLIP), url)
                send_url = str(await page.evaluate("window.__VOICE__.chatSendAudioUrl"))
                self.assertTrue(send_url.startswith(SEND_CLIP), send_url)
                self.assertEqual(
                    await page.evaluate(
                        "['cfg-send-sound', 'cfg-finish-sound']"
                        ".map(id => document.getElementById(id).checked)"
                    ),
                    [True, True],
                    "both chat sounds are on by default",
                )
                # The clips are soft: a peak under a quarter of full scale,
                # an RMS level under half of what the clip had at first.
                for clip_url, name in ((send_url, "send"), (url, "receive")):
                    peak, rms = await page.evaluate(_CLIP_LEVEL_JS, clip_url)
                    self.assertLess(peak, 0.25, clip_url)
                    self.assertGreater(peak, 0.05, f"{clip_url}: no sound in it")
                    self.assertLess(rms, LOUD_RMS[name] / 2, clip_url)

                # 1. The typed task: the typing is the gesture the policy wants.
                await self._type_task_for_box(page, tab, "Say hello")
                await log.wait_sent(1)
                await log.wait_played(1)
                self._assert_sent(log, 1, send_url)
                self._assert_sounded(log, 1, url)

                # 2. A page opened to watch shows the same chat (tabs are
                #    shared across surfaces) and sounds the next finish
                #    on its own player, once.  It sent nothing.
                watcher, watch_log = await self._open_page(browser)
                await self._type_task_for_box(page, tab, "Say hello again")
                await log.wait_sent(2)
                await log.wait_played(2)
                await watch_log.wait_played(1)
                self._assert_sent(log, 2, send_url)
                self._assert_sounded(log, 2, url)
                self._assert_sounded(watch_log, 1, url)
                self.assertEqual(watch_log.players_of(SEND_CLIP), [], watch_log.events)

                # 3. The finish muted on the first page, the way the user
                #    does it: "..." > Settings > Sounds > the box of that
                #    sound.  The message still sounds there.  Per page:
                #    the watcher still sounds the finish.
                await page.click("#more-btn")
                await page.click("#settings-btn")
                await page.click("#sounds-toggle")
                await page.get_by_label("Chat finished", exact=True).uncheck()
                self.assertEqual(await page.evaluate(_KEPT_SOUNDS_JS), [None, "off", None])
                await page.click("#settings-panel-close")
                muted_players = len(log.players_of(CLIP))
                await self._type_task_for_box(page, tab, "Say hello a third time")
                await log.wait_sent(3)
                await watch_log.wait_played(2)
                self._assert_sounded(watch_log, 2, url)
                self.assertEqual(len(log.players_of(CLIP)), muted_players, "muted: no new player")
                self._assert_sent(log, 3, send_url)

                # 4. The message muted there too: the page makes no player.
                await page.click("#more-btn")
                await page.click("#settings-btn")
                await page.click("#sounds-toggle")
                await page.get_by_label("Message sent", exact=True).uncheck()
                self.assertEqual(await page.evaluate(_KEPT_SOUNDS_JS), ["off", "off", None])
                await page.click("#settings-panel-close")
                await self._type_task_for_box(page, tab, "Say hello a fourth time")
                await watch_log.wait_played(3)
                self._assert_sounded(watch_log, 3, url)
                self.assertEqual(len(log.players_of(CLIP)), muted_players, "still muted")
                self._assert_sent(log, 3, send_url)
            finally:
                await browser.close()

    async def test_a_pause_while_the_clip_still_loads_does_not_fail_the_player(self) -> None:
        """A clip player paused before its download arrives (the user agent
        pauses a player when the tab loses the audio focus) is over, not
        failed: Chromium rejects its still-pending ``play()`` with
        ``AbortError`` after the page retires it, and that rejection
        must neither fetch the clip again from the emptied source nor
        pass the turn a second time (review 2026-11-08, W6/F3).  The
        next finish sounds as usual.

        The elements are Chromium's own: the page's ``Audio`` is only
        wrapped to remember them, so the test can pause the one the
        finish made the way the user agent would.
        """
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(headless=True)
            try:
                page, log = await self._open_page(browser, _REMEMBER_AUDIO_ELEMENTS_JS)
                tab = str(await page.evaluate("window._testApi.getActiveTabId()"))
                url = str(await page.evaluate("window.__VOICE__.chatReceiveAudioUrl"))
                self.assertTrue(url.startswith(CLIP), url)
                origin = f"https://127.0.0.1:{self.server.port}"
                clip_url = origin + url
                send_url = origin + str(await page.evaluate("window.__VOICE__.chatSendAudioUrl"))
                # The clip's download is held back: play() stays pending.
                held: list[Any] = []
                await page.route(f"**{CLIP}*", lambda route: held.append(route))
                await self._type_task_for_box(page, tab, "Say hello")
                await page.wait_for_function(
                    "() => window.__audioElements.length === 1"
                    " && window.__audioElements[0].readyState === 0"
                    " && !window.__audioElements[0].paused",
                )
                self.assertEqual(await page.evaluate("window.__audioElements[0].src"), clip_url)
                await page.evaluate("() => window.__audioElements[0].pause()")
                # The page's `pause` handler retires the player (its source
                # emptied); the pending play() is then rejected.
                await page.wait_for_function(
                    "() => window.__audioElements[0].getAttribute('src') === ''",
                )
                await asyncio.sleep(0.5)
                self.assertEqual(
                    await page.evaluate("window.__audioElements.length"),
                    1,
                    "BUG - the rejection of the retired player's play() made another player",
                )
                loaded = [
                    ev.get("url")
                    for evs in log.events.values()
                    for ev in evs
                    if ev.get("event") == "kLoad"
                ]
                # (The "sent" player of the typed task is logged a second
                # after it was made, which may be later than this.)
                self.assertLessEqual(set(loaded), {clip_url, send_url}, log.events)
                self.assertIn(clip_url, loaded, log.events)
                # The clip reachable again, the next finish sounds, once.
                await page.unroute(f"**{CLIP}*")
                for route in held:
                    with contextlib.suppress(PlaywrightError):
                        await route.abort()
                await self._type_task_for_box(page, tab, "Say hello again")
                await log.wait_played(1)
                self._assert_sounded(log, 1, url)
                # One player for this finish, and the one the page fetched
                # the clip again on when the host's network cut its first
                # download short (see the module docstring).
                made = await page.evaluate("window.__audioElements.length") - 1
                cut_short = log.cut_short(CLIP)
                self.assertIn(made, (1, 2) if cut_short else (1,), cut_short)
            finally:
                await browser.close()


# Wraps the page's Audio constructor to remember the elements it makes
# for the "received" clip (`window.__audioElements`); the elements
# themselves are the browser's.
_REMEMBER_AUDIO_ELEMENTS_JS = """
(() => {
  const RealAudio = window.Audio;
  const made = [];
  window.__audioElements = made;
  window.Audio = function Audio(src) {
    const element = new RealAudio(src);
    if (String(src).includes('/media/chat-receive.mp3')) made.push(element);
    return element;
  };
})();
"""
