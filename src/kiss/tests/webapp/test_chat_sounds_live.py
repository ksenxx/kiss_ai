# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The chat sounds, end to end: a real page, a real daemon, a registered machine.

The webapp served by a local ``RemoteAccessServer`` is opened in a
real headless Chromium under its normal autoplay policy (no flag): the
user picks the registered machine "box" in the top strip, types a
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
boxes (the Settings row of the Chats panel > Sounds), one for each sound: with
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
give, as is the "received" clip of a question.

What a chat tells of (Settings > Notifications) is tested in the whole
Chromium, with the site allowed to notify: the headless shell of the
sound tests lets no site do so.  The page's ``Notification`` is the
browser's.  A chat that finishes is told by the system to a user who
is away from every page of the app, once however many pages of the
browser show the chat (when the page that told it is closed, a page
that is left tells the next finish), and by the window alone to one
who is at one of them; a chat that asks a question (the fake model
then asks one) is told by the system to a user who is away, until the
box of the questions is clear.  The pages agree on the one that tells
through the browser's Web Locks, by the id the daemon gives each end
and each question.  A browser that lets a site notify has the locks
and grants them to a page served as this one is, and this daemon
gives every end and question its id, so what a page does without
either, or when the browser refuses a lock (it tells: a notification
too many is better than none), is not reachable here.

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
from pathlib import Path
from typing import Any

from playwright.async_api import Browser, BrowserContext, Page, async_playwright, expect
from playwright.async_api import Error as PlaywrightError

from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.scripts.test_make_chat_sounds import LOUD_RMS
from kiss.tests.server.test_remote_tabs import RemoteTabsHarness, _FinishingModel
from kiss.tests.webapp.test_released_page import MODEL_NAMED

CLIP = "/media/chat-receive.mp3?v="
SEND_CLIP = "/media/chat-send.mp3?v="

# The peak and the RMS level of the clip at a URL, decoded by the browser.
_CLIP_LEVEL_JS = """async (url) => {
  const bytes = await (await fetch(url, {signal: AbortSignal.timeout(15000)})).arrayBuffer();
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


# Wraps the page's Notification: every notification of the system the page
# raises is noted in `window.__raised` as [title, body, tag, silent] and kept
# in `window.__notices`, and raised all the same.
_NOTE_RAISED_JS = """
(() => {
  const RealNotification = window.Notification;
  window.__raised = [];
  window.__notices = [];
  window.Notification = function Notification(title, options) {
    window.__raised.push([title, options.body, options.tag, options.silent]);
    const notice = new RealNotification(title, options);
    window.__notices.push(notice);
    return notice;
  };
  Object.defineProperty(window.Notification, 'permission', {
    get: () => RealNotification.permission,
  });
  window.Notification.requestPermission = () => RealNotification.requestPermission();
})();
"""
# Whether the boxes of the Settings sheet's "Notifications" are ticked (a
# chat that finishes, one that asks a question, the notifications of the
# system), and what the browser keeps for them.
_NOTICE_BOXES_JS = (
    "['cfg-notify-finished', 'cfg-notify-question', 'cfg-notify-desktop']"
    ".map(id => document.getElementById(id).checked)"
)
_KEPT_NOTICES_JS = (
    "['kissNotifyFinished', 'kissNotifyQuestion', 'kissDesktopNotices']"
    ".map(key => localStorage.getItem(key))"
)
# The notices of the chats the window shows: [title, text, its buttons] of each.
_CHAT_NOTICES_JS = """Array.from(
  document.querySelectorAll('.kiss-notification[data-notification-id^="chat-notice-"]'),
  notice => [
    notice.querySelector('.kiss-notification-title').textContent,
    notice.querySelector('.kiss-notification-message').textContent,
    Array.from(notice.querySelectorAll('.kiss-notification-action'), b => b.textContent),
  ],
)"""
# Whether the page has the tab of an id open, on screen or behind another.
_HAS_TAB_JS = "id => window._testApi.openTabs().some(tab => tab.id === id)"
# How many pages of the browser hold the lock of a page that has the focus.
_FOCUS_LOCKS_JS = (
    "navigator.locks.query().then(state =>"
    " state.held.filter(lock => lock.name.startsWith('kiss-page-in-focus:')).length)"
)
# The line under a ticked "Also notify on the desktop" in a browser that
# lets this site notify.
ALLOWED = "The browser allows this site to notify you."
# What the tab of the chat is titled after: the task typed into it.
TASK = "Say hello"
# How long the daemons may take over what the fake model's task or a
# closed tab asks of them: a fraction of a second on a quiet machine.
SETTLES_WITHIN = 60.0
# The task of the chat that asks a question, the question, and how a
# notification tells of it: the chat and what it asks, cut to 140 characters.
ASKING = "Paint the hall"
QUESTION = (
    "Which of the two colours of the sample card do you want for the walls of the hall,"
    " and shall the ceiling and the frames of the doors get the lighter one of them?"
)
ASKED = f"{ASKING}: {QUESTION}"[:140] + "\u2026"


async def _until(page: Page, condition: str) -> None:
    """Wait until the JavaScript expression *condition* holds in *page*.

    Asked from here every time: a page in the background draws no frame,
    and ``wait_for_function`` asks once per frame.  The 30 s bound
    covers each ``evaluate`` as well, which itself waits without one.
    """
    try:
        async with asyncio.timeout(30):
            while not await page.evaluate(condition):
                await asyncio.sleep(0.05)
    except TimeoutError:
        raise AssertionError(f"never held: {condition}") from None


async def _raised(page: Page, count: int) -> list[list[Any]]:
    """The notifications of the system *page* raised, once there are *count*."""
    await _until(page, f"window.__raised.length >= {count}")
    noted: list[list[Any]] = await page.evaluate("window.__raised")
    return noted


async def _raised_by(pages: list[Page], count: int) -> list[int]:
    """How many notifications each of *pages* raised, once they raised *count* in all."""
    raised: list[int] = []
    try:
        async with asyncio.timeout(30):
            while True:
                raised = [len(await page.evaluate("window.__raised")) for page in pages]
                if sum(raised) >= count:
                    return raised
                await asyncio.sleep(0.05)
    except TimeoutError:
        raise AssertionError(f"raised {raised}, not {count} in all") from None


async def _real_focus(page: Page) -> None:
    """Have *page* live with the focus it really has.

    Playwright tells every page that it has the focus.  With that switched
    off, one page of the browser has it: the one brought to the front.
    """
    session = await page.context.new_cdp_session(page)
    await session.send("Emulation.setFocusEmulationEnabled", {"enabled": False})


async def _heard_of_the_locks(page: Page) -> None:
    """Wait until *page* has done what it does once the browser tells it of the locks.

    A page its user is away from asks the browser which pages hold a focus
    lock and, when none does, for the lock of what it is about to tell the
    system, and notifies or not by the answers.  The browser answers a page
    in the order asked: when it has answered two later questions, the second
    asked once the first was answered, and the page has taken one more turn,
    the earlier answers have been acted on.
    """
    await page.evaluate(
        "navigator.locks.query().then(() => navigator.locks.query())"
        ".then(() => new Promise(done => setTimeout(done, 0)))"
    )


# The context of a page: the daemon's own certificate, no service worker.
_CONTEXT: dict[str, Any] = {
    "ignore_https_errors": True, "service_workers": "block",
    "viewport": {"width": 1280, "height": 900},
}
# Whether the top strip offers the registered machine "box": the page has
# heard from its daemon.
_BOX_LISTED_JS = (
    "() => [...document.querySelectorAll('#chat-machine option')].some(o => o.value === 'box')"
)
# The entry of "box" in the strip's machine list: its place and its text.
_BOX_ENTRY_JS = """() => {
  const option = [...document.getElementById('chat-machine').options].find(o => o.value === 'box');
  return [option.index, option.textContent];
}"""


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
        """A fresh, untouched page on the served webapp, in a context of its own, and its media log.

        *init_script* runs in the page before its own scripts.
        """
        return await self._open_page_in(await browser.new_context(**_CONTEXT), init_script)

    async def _open_page_in(
        self, context: BrowserContext, init_script: str = "", url: str = "",
    ) -> tuple[Page, MediaLog]:
        """A fresh, untouched page of *context* on the served webapp and its media log.

        *init_script* runs in the page before its own scripts.  *url* is
        the page of another daemon than the harness's own, one that
        knows no "box".

        The navigation is made up to three times while it fails with
        ``net::ERR_NETWORK_CHANGED`` (see the module docstring): a
        ``goto`` raising it, or a page whose script died of it and
        whose self-reload (``media/assetLoadGuard.js``) was cut the
        same way, so it ends on Chromium's error page or never shows
        its input.  Any other failure propagates unchanged.
        """
        page = await context.new_page()
        if init_script:
            await page.add_init_script(init_script)
        log = await MediaLog.attach(context, page)
        failures: list[str] = []

        def note_failed_request(request: Any) -> None:
            failures.append(f"{request.url} ({request.resource_type}): {request.failure}")

        page.on("requestfailed", note_failed_request)
        heard = MODEL_NAMED if url else _BOX_LISTED_JS
        url = url or f"https://127.0.0.1:{self.server.port}/"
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
        await page.wait_for_function(heard, timeout=30000)
        return page, log

    async def _type_task_for_box(self, page: Page, tab: str, prompt: str) -> None:
        """Pick "box", type *prompt*, press Enter, and wait for the run to end.

        The end is the daemon's own ``status running:false`` for *tab*
        on the harness connection, which addressed no tab and so gets
        every tab's frames (``_local_clients_for_tab``).
        """
        machines = page.locator("#chat-machine-wrap")
        await machines.locator(".strip-select-btn").click()
        index, text = await page.evaluate(_BOX_ENTRY_JS)
        await machines.locator(".search-select-search").fill(text)
        await machines.locator(f'.search-select-item[data-index="{index}"]').click()
        await page.click("#task-input")
        await page.keyboard.type(prompt)
        await page.keyboard.press("Enter")
        await self._run_until_idle(tab)

    async def _run_until_idle(self, tab_id: str) -> list[dict[str, Any]]:
        """Collect *tab_id*'s frames up to the end of its run, due within ``SETTLES_WITHIN``.

        The harness's own wait counts frames, and the daemon's heartbeat
        every 15 s is one: a task the daemon never ran kept a test
        waiting until the suite's timeout ended pytest, and with it
        every test that was still to run.
        """
        try:
            async with asyncio.timeout(SETTLES_WITHIN):
                return await super()._run_until_idle(tab_id)
        except TimeoutError:
            raise AssertionError(
                f"the daemon told no end of a run in tab {tab_id} within {SETTLES_WITHIN:.0f} s",
            ) from None

    async def _closed_everywhere(self, tab: str) -> None:
        """Wait until *tab*, which its page has closed, is closed on the daemon and on "box".

        A page that leaves a chat with nothing going on in it for a new
        one closes the chat's tab on every device (``retireIdleChat`` in
        ``main.js``), and the daemon has "box" close it too.  A task
        sent to the tab while that close is on its way is not carried
        out: the close wins (``RemoteTabs.expect_bind``,
        ``AgentServer._close_tab``).  Another surface learns of the
        close as the harness connection does, from the daemon's
        ``tabs_state`` without the tab; what "box" has is asked of it.
        A failure names the one of the two that still had the tab.
        """
        holder = "the daemon (no tabs_state without the tab came)"
        try:
            async with asyncio.timeout(SETTLES_WITHIN):
                while tab in [t["tabId"] for t in (await self._until("tabs_state"))["tabs"]]:
                    pass
                holder = '"box" (its registry still lists the tab)'
                while tab in await self._remote_tabs_state():
                    await asyncio.sleep(0.1)
        except TimeoutError:
            raise AssertionError(
                f"tab {tab}, closed by its page, was still open on {holder}"
                f" after {SETTLES_WITHIN:.0f} s",
            ) from None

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
                    async with asyncio.timeout(SETTLES_WITHIN):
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
                #    does it: the Settings row of the Chats panel > Sounds >
                #    the box of that sound.  The message still sounds there.
                #    Per page: the watcher still sounds the finish.
                await page.click("#settings-row")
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
                await page.click("#settings-row")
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
                try:
                    await self._type_task_for_box(page, tab, "Say hello")
                    await page.wait_for_function(
                        "() => window.__audioElements.length === 1"
                        " && window.__audioElements[0].readyState === 0"
                        " && !window.__audioElements[0].paused",
                    )
                    self.assertEqual(
                        await page.evaluate("window.__audioElements[0].src"), clip_url,
                    )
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
                finally:
                    # The clip reachable again; a held request left pending
                    # would outlive the browser in Playwright's route handler.
                    with contextlib.suppress(PlaywrightError):
                        await page.unroute(f"**{CLIP}*")
                    for route in held:
                        with contextlib.suppress(PlaywrightError):
                            await route.abort()
                # The next finish sounds, once.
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

    async def _leave(self, page: Page, elsewhere: Page) -> None:
        """The user turns from *page* to *elsewhere*: no page of the app has the focus."""
        await elsewhere.bring_to_front()
        await _until(page, "!document.hasFocus()")
        await _until(page, f"{_FOCUS_LOCKS_JS}.then(held => held === 0)")

    async def test_a_chat_tells_a_user_who_is_away_by_a_notification_of_the_system(self) -> None:
        """ "Also notify on the desktop": what a chat tells of, the system
        shows to a user who is away from the window, once per chat, and
        nothing to one who is at a page of the app.  Of two pages the
        user is away from, one tells the system, and when that page is
        closed the other one tells the next finish.

        The page's ``Notification`` is the browser's, wrapped only to
        note what the page raises.  The whole Chromium is used: the
        headless shell of the other tests lets no site notify, while
        the whole browser keeps the permission its context is given,
        as a person's browser keeps a "yes", and, once Playwright no
        longer says otherwise, gives the focus to one page at a time.
        The tasks of a user who is away are sent by the harness
        connection, as another surface of theirs would.
        """
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(headless=True, channel="chromium")
            try:
                context = await browser.new_context(**_CONTEXT, permissions=["notifications"])
                page, log = await self._open_page_in(context, _NOTE_RAISED_JS)

                # 1. Asked for in Settings > Notifications: the browser's
                #    answer stands under the box, and the choice is kept.
                #    A page loaded with it is whole, and shows it.
                await page.click("#settings-row")
                await page.click("#notifications-toggle")
                self.assertEqual(await page.evaluate(_NOTICE_BOXES_JS), [True, True, False])
                await page.get_by_label("Also notify on the desktop", exact=True).check()
                await expect(page.locator("#cfg-notify-desktop-status")).to_have_text(ALLOWED)
                self.assertEqual(await page.evaluate(_KEPT_NOTICES_JS), [None, None, "on"])
                await page.reload()
                await page.wait_for_function(_BOX_LISTED_JS, timeout=30000)
                self.assertEqual(await page.evaluate(_NOTICE_BOXES_JS), [True, True, True])
                await expect(page.locator("#cfg-notify-desktop-status")).to_have_text(ALLOWED)

                # 2. The user is at the page: the task they type finishes
                #    with its sound, and the system is told nothing.
                chat = str(await page.evaluate("window._testApi.getActiveTabId()"))
                tag = f"kiss-chat-{chat}"
                await self._type_task_for_box(page, chat, TASK)
                await log.wait_played(1)
                self.assertEqual(await page.evaluate("window.__raised"), [])
                self.assertEqual(await page.evaluate(_CHAT_NOTICES_JS), [])

                # 3. The user opens another chat and turns to another tab
                #    of the browser.  The page closes the chat it left on
                #    every device, unless something of it is still going
                #    on: while a sub-agent of the chat still writes the
                #    update of its task, the chat stays open behind the
                #    new one.  Once a close has landed, the first chat is
                #    given a task (a closed chat opens again, behind the
                #    other one).  It finishes: the system shows it, as
                #    the window does, and a press on the notification
                #    shows the chat.
                await page.click("#new-chat-row")
                other = str(await page.evaluate("window._testApi.getActiveTabId()"))
                self.assertNotEqual(other, chat)
                if not await page.evaluate(_HAS_TAB_JS, chat):
                    await self._closed_everywhere(chat)
                await _real_focus(page)
                elsewhere = await context.new_page()
                await self._leave(page, elsewhere)
                await self._submit(chat, TASK, "box")
                await self._run_until_idle(chat)
                self.assertEqual(await _raised(page, 1), [["Chat finished", TASK, tag, True]])
                self.assertEqual(
                    await page.evaluate(_CHAT_NOTICES_JS), [["Chat finished", TASK, ["Show chat"]]],
                )
                await page.evaluate("window.__notices[0].dispatchEvent(new Event('click'))")
                self.assertEqual(await page.evaluate("window._testApi.getActiveTabId()"), chat)

                # 4. The notice of the window goes away by itself.  The
                #    user is then at a second page of the app, another chat
                #    on screen in both.  The chat finishes a task: each
                #    window shows its notice, and the system is told
                #    nothing, since the user is at the app.
                await _until(page, f"{_CHAT_NOTICES_JS}.length === 0")
                await page.evaluate("id => window._testApi.switchToTab(id)", other)
                second, _ = await self._open_page_in(context, _NOTE_RAISED_JS)
                await _real_focus(second)
                await second.bring_to_front()
                await second.click("#new-chat-row")
                await _until(second, "document.hasFocus()")
                await _until(page, f"{_FOCUS_LOCKS_JS}.then(held => held === 1)")
                await self._submit(chat, TASK, "box")
                await self._run_until_idle(chat)
                for window in (page, second):
                    await _until(window, f"{_CHAT_NOTICES_JS}.length === 1")
                await _heard_of_the_locks(page)
                self.assertEqual(len(await page.evaluate("window.__raised")), 1)
                self.assertEqual(await second.evaluate("window.__raised"), [])

                # 5. The user turns away from both pages, and the chat
                #    finishes a task.  Each window shows its notice, and
                #    the system is told once: by one of the two pages.
                windows = [page, second]
                for window in windows:
                    await _until(window, f"{_CHAT_NOTICES_JS}.length === 0")
                await self._leave(second, elsewhere)
                await self._submit(chat, TASK, "box")
                await self._run_until_idle(chat)
                for window in windows:
                    await _until(window, f"{_CHAT_NOTICES_JS}.length === 1")
                    await _heard_of_the_locks(window)
                told = await _raised_by(windows, 2)
                self.assertEqual(sum(told), 2, f"one finish, told by each page: {told}")

                # 6. The page that told it goes (the second one had told
                #    nothing before).  The chat's next finish is told by
                #    the page that is left.
                teller = windows.pop(1 if told[1] else 0)
                await teller.close()
                (left,) = windows
                heard = len(await left.evaluate("window.__raised"))
                await self._submit(chat, TASK, "box")
                await self._run_until_idle(chat)
                self.assertEqual(
                    (await _raised(left, heard + 1))[heard:], [["Chat finished", TASK, tag, True]],
                )
            finally:
                await browser.close()

    async def _type_and_send(self, page: Page, text: str) -> None:
        """The user of *page* types *text* into the box under the chat and sends it."""
        await page.click("#task-input")
        await page.keyboard.type(text)
        await page.keyboard.press("Enter")

    async def test_a_question_is_told_by_the_system_to_a_user_who_is_away(self) -> None:
        """ "Notify when a chat asks a question": the system says which
        chat asks what to a user who is away from the window, and
        nothing of a question once the box is clear.

        The daemon is one in a process of its own that runs as a release
        does (``KISS_SINGULARITY=0``) on the fake model, and the page is
        the one it serves.  The harness's own daemon will not do in a
        checkout that has the private features: it serves one user, and
        its page, which is the one for several, takes a task's question
        as asked only once a daemon of several users has said whose it
        is.  The user who is away asks from another device: a page in a
        browser context of its own, which shares neither the focus nor
        the locks of the first.

        The chat is behind another one when it asks: the user left it
        while it waited for an answer, since a chat left with nothing
        going on in it is closed on every device.  The fake model asks
        its question of the task's own agent alone, whichever agent
        calls it first: the one that writes the task's update for the
        panel of a page that shows the task has no tool to ask with.
        """
        home = Path(self.tmpdir) / "released-home"
        released = await asyncio.to_thread(
            start_remote_daemon, home,
            config={
                "custom_endpoint": f"http://127.0.0.1:{self.model_port}/v1",
                "custom_api_key": "k", "max_budget": 100,
            },
            env={"HOME": str(home), "KISS_SINGULARITY": "0"},
        )
        self.addCleanup(released.stop)
        url = released.url + "/"
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(headless=True, channel="chromium")
            try:
                context = await browser.new_context(**_CONTEXT, permissions=["notifications"])
                page, log = await self._open_page_in(context, _NOTE_RAISED_JS, url)

                # 1. The user has the system told too and gives the chat a
                #    task.  They are at the page when it finishes: the
                #    system is told nothing.
                await page.click("#settings-row")
                await page.click("#notifications-toggle")
                await page.get_by_label("Also notify on the desktop", exact=True).check()
                await expect(page.locator("#cfg-notify-desktop-status")).to_have_text(ALLOWED)
                await page.click("#settings-row")
                asking = str(await page.evaluate("window._testApi.getActiveTabId()"))
                await self._type_and_send(page, TASK)
                await log.wait_played(1)
                self.assertEqual(await page.evaluate("window.__raised"), [])

                # 2. Another device of theirs shows the chat, and there
                #    they give it its next task.  The chat asks a question
                #    while they are still at the page: the system is told
                #    nothing.
                device, _ = await self._open_page_in(await browser.new_context(**_CONTEXT), url=url)
                self.assertEqual(await device.evaluate("window._testApi.getActiveTabId()"), asking)
                tab = f"window._testApi.openTabs().filter(tab => tab.id === '{asking}')"
                asks = f"{tab}.some(tab => tab.askPending)"
                idle = f"{tab}.some(tab => !tab.isRunning && !tab.askPending)"
                question = ["Chat asks a question", ASKED, f"kiss-chat-{asking}", True]
                finished = ["Chat finished", ASKING, f"kiss-chat-{asking}", True]
                _FinishingModel.question = QUESTION
                await self._type_and_send(device, ASKING)
                await _until(page, asks)
                await _heard_of_the_locks(page)
                self.assertEqual(await page.evaluate("window.__raised"), [])

                # 3. At the page they open a second chat, behind which the
                #    first one stays, as it waits for its answer, and turn
                #    to another tab of the browser.  Answered on the device,
                #    the chat finishes: the system says so.
                await page.click("#new-chat-row")
                self.assertNotEqual(
                    await page.evaluate("window._testApi.getActiveTabId()"), asking,
                )
                await _real_focus(page)
                elsewhere = await context.new_page()
                await self._leave(page, elsewhere)
                await _until(device, asks)
                await self._type_and_send(device, "The lighter one")
                self.assertEqual(await _raised(page, 1), [finished])

                # 4. On the device the user gives the chat another task,
                #    and it asks again.  The window left alone shows the
                #    chat and stacks no notice of the question; the system
                #    says which chat asks what, cut to a line.  Answered on
                #    the device, the chat finishes, which the system says
                #    too.
                await _until(device, idle)
                _FinishingModel.question = QUESTION
                await self._type_and_send(device, ASKING)
                self.assertEqual(await _raised(page, 2), [finished, question])
                self.assertEqual(await page.evaluate("window._testApi.getActiveTabId()"), asking)
                stacked = [title for title, _, _ in await page.evaluate(_CHAT_NOTICES_JS)]
                self.assertNotIn("Chat asks a question", stacked)
                await _until(device, asks)
                await self._type_and_send(device, "The lighter one")
                self.assertEqual(await _raised(page, 3), [finished, question, finished])

                # 5. Back at the window, the user clears "Notify when a
                #    chat asks a question" and leaves again.  Of the chat's
                #    next question the system is told nothing; of the
                #    finish it is told still.
                await page.bring_to_front()
                await _until(page, "document.hasFocus()")
                await page.click("#settings-row")
                await page.click("#notifications-toggle")
                await page.get_by_label("Notify when a chat asks a question", exact=True).uncheck()
                self.assertEqual(await page.evaluate(_KEPT_NOTICES_JS), [None, "off", "on"])
                await self._leave(page, elsewhere)
                await _until(device, idle)
                _FinishingModel.question = QUESTION
                await self._type_and_send(device, ASKING)
                await _until(page, asks)
                await _heard_of_the_locks(page)
                self.assertEqual(len(await page.evaluate("window.__raised")), 3)
                await _until(device, asks)
                await self._type_and_send(device, "The lighter one")
                self.assertEqual(
                    await _raised(page, 4), [finished, question, finished, finished],
                )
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
