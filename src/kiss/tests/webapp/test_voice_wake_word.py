# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Chromium mic-browser wake-word test: a real Chromium visits the
served chat page, so the in-page vosk listener in ``media/voice.js``
(bundled under ``src/kiss/webapp/media``) runs for real.  The WAV/TTS
helpers come from ``kiss.tests.server.voice_tts``.
"""

from __future__ import annotations

import unittest
from pathlib import Path
from typing import Any

import pytest

from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.server.conftest import start_threaded_tls_daemon
from kiss.tests.server.voice_tts import HAVE_MAC_TTS, _make_sorcar_wav, _say_wav

# Turns the listener on at *sensitivity* with its debug log, before the
# page's scripts run, and records what the page hears: `window.__voiceLog`
# is every console line (the recognizers' finals are its `[voice] result:`
# and `[voice] free-result:` lines), `window.__wakes` the stored
# sensitivity at each wake (each time the voice button turns
# `voice-triggered`).
_RECORD_WAKES_JS = """
localStorage.setItem('kissVoiceEnabled', '1');
localStorage.setItem('kissVoiceDebug', '1');
localStorage.setItem('kissVoiceSensitivity', '%d');
window.__voiceLog = [];
const log = console.log.bind(console);
console.log = (...args) => { window.__voiceLog.push(args.join(' ')); log(...args); };
window.__wakes = [];
document.addEventListener('DOMContentLoaded', () => {
  const btn = document.getElementById('voice-btn');
  if (!btn) return;
  let woke = false;
  new MutationObserver(() => {
    const now = btn.classList.contains('voice-triggered');
    if (now && !woke) window.__wakes.push(localStorage.getItem('kissVoiceSensitivity'));
    woke = now;
  }).observe(btn, {attributes: true, attributeFilter: ['class']});
});
"""
# Whether the recognizer finals of *kind* (`result` or `free-result`)
# whose text matches the regular expression *pattern* number *n* or more.
_FINALS_JS = """([kind, pattern, n]) => window.__voiceLog.filter(line =>
  line.startsWith(`[voice] ${kind}: `) && new RegExp(pattern, 'i').test(line)).length >= n"""


@unittest.skipUnless(HAVE_MAC_TTS, "requires macOS `say` and `afconvert`")
@pytest.mark.usefixtures("stand_in_microphone")
class TestVoiceWakeWordMicBrowser(unittest.TestCase):
    """Speaking 'Hey Sorcar' into the (fake-device) microphone of a real
    Chromium visiting the real web app fires the wake indicator and
    never types the literal wake phrase into the input."""

    def setUp(self) -> None:
        self.server, _, self.tmpdir = start_threaded_tls_daemon(self, "kiss-wake-")

    def test_wake_word_mic_browser(self) -> None:
        from playwright.sync_api import sync_playwright

        wav = _make_sorcar_wav(self.tmpdir)
        with sync_playwright() as pw:
            browser = _launch_chromium_with_mic(pw, wav)
            try:
                page = _open_listening_page(browser, self.server.port, 80)
                page.evaluate(
                    "window.__seenInputValues = [];"
                    "const inp = document.getElementById('task-input');"
                    "if (inp) inp.addEventListener('input', () =>"
                    " window.__seenInputValues.push(inp.value));"
                )
                page.wait_for_function(
                    "document.getElementById('voice-btn')"
                    " && document.getElementById('voice-btn')"
                    ".classList.contains('voice-triggered')",
                    timeout=300_000,
                )
                value = page.evaluate(
                    "document.getElementById('task-input').value"
                )
                self.assertEqual(value, "")
                seen = page.evaluate("window.__seenInputValues")
                self.assertEqual(seen, [])
            finally:
                browser.close()

    def test_wake_after_30_seconds_of_listening(self) -> None:
        """Chrome swaps an audio sink that has played 30 s of exact
        silence for a fake one that ran the page's audio processor at
        under half speed, so the recognizers got chopped audio and a
        wake phrase said after the first 30 s of listening was missed.
        The phrase here first plays 35 s after the mic opens."""
        from playwright.sync_api import sync_playwright

        wav = _say_wav(
            self.tmpdir,
            "late",
            "[[slnc 35000]] "
            + " [[slnc 1200]] ".join(["Hey Sorcar"] * 3)
            + " [[slnc 1200]]",
        )
        with sync_playwright() as pw:
            browser = _launch_chromium_with_mic(pw, wav)
            try:
                page = _open_listening_page(browser, self.server.port, 80)
                page.wait_for_function(
                    "document.getElementById('voice-btn')"
                    ".classList.contains('voice-listening')",
                    timeout=120_000,
                )
                started = page.evaluate("performance.now()")
                page.wait_for_function(
                    "document.getElementById('voice-btn')"
                    ".classList.contains('voice-triggered')",
                    timeout=70_000,
                )
                woke_after = (page.evaluate("performance.now()") - started) / 1000
                self.assertGreater(woke_after, 30)
            finally:
                browser.close()

    def test_everyday_speech_does_not_wake(self) -> None:
        """Everyday speech that shares the wake grammar's words must
        leave the listener asleep at the most permissive sensitivity
        (100): "sorry car" lacks the "hey", and a sentence that goes on
        after "hey so, the car" ends its grammar final in [unk].  (A
        paused "Hey, so the car." or "hey soccer" does wake the browser;
        the daemon's transcript check rejects the first, see
        test_voice_dual_check.py, and the second sounds the same as the
        wake phrase.)"""
        from playwright.sync_api import sync_playwright

        wav = _say_wav(
            self.tmpdir,
            "everyday",
            " [[slnc 1200]] ".join([
                "sorry car",
                "hey so the car is ready",
                "hey so, the car broke down again",
                "hey sir, the car is here",
                "hey sarah can you call me",
                "I play soccer every Saturday",
            ]) + " [[slnc 1200]]",
        )
        with sync_playwright() as pw:
            browser = _launch_chromium_with_mic(pw, wav)
            try:
                page = _open_listening_page(browser, self.server.port, 100)
                # Chromium loops the WAV: once the free recognizer has
                # finished its last phrase twice, both recognizers have
                # decoded every phrase of one whole loop.
                page.wait_for_function(
                    _FINALS_JS, arg=["free-result", "saturday", 2], timeout=300_000,
                )
                self.assertEqual(
                    page.evaluate("window.__wakes"), [],
                    "everyday speech must not wake the listener",
                )
            finally:
                browser.close()


def _launch_chromium_with_mic(pw: Any, wav: Path) -> Any:
    """Launch headless Chromium whose fake microphone plays *wav* on a loop.

    The microphone plays *wav* from its first sample the moment a page
    opens it, and the page's listener hears it from its first audio
    block on, some 100 ms later: a recording whose first saying must be
    heard whole begins with a pause.

    Chromium itself accepts the daemon's self-signed certificate
    (``--ignore-certificate-errors``).  Left to the context's
    ``ignore_https_errors``, every new connection fails its certificate
    check and the request it is handed to starts over.  The page asks
    for all of its scripts at once, and on a busy machine one request
    is handed 32 such connections in a row, which is as many restarts
    as Chromium allows (``net::ERR_TOO_MANY_RETRIES``).
    """
    return pw.chromium.launch(
        headless=True,
        args=[
            "--use-fake-device-for-media-stream",
            "--use-fake-ui-for-media-stream",
            f"--use-file-for-fake-audio-capture={wav}",
            "--autoplay-policy=no-user-gesture-required",
            "--mute-audio",
            "--ignore-certificate-errors",
        ],
    )


def _open_listening_page(browser: Any, port: int, sensitivity: int) -> Any:
    """Open the daemon's page on *port* in a fresh context of *browser*,
    its listener on at *sensitivity* and recorded (``_RECORD_WAKES_JS``)."""
    context = browser.new_context(ignore_https_errors=True)
    context.add_init_script(_RECORD_WAKES_JS % sensitivity)
    page = context.new_page()
    goto_retrying_network_change(
        page, f"https://127.0.0.1:{port}/", wait_until="load", timeout=60_000,
    )
    return page


if __name__ == "__main__":
    unittest.main()
