# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Chromium slider test: a real Chromium visits the served chat page,
so the in-page listener in ``media/voice.js`` (bundled under
``src/kiss/webapp/media``) runs for real.  At a stored strict
sensitivity (50) the wake indicator never fires; dragging the
settings-panel sensitivity slider to 85 makes the very same audio wake
the listener and persists the value in localStorage.  A fresh profile
defaults the slider to 80.  The TTS helpers come from
``kiss.tests.server.voice_tts``.
"""

from __future__ import annotations

import unittest

import pytest

from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.server.conftest import start_threaded_tls_daemon
from kiss.tests.server.voice_tts import HAVE_MAC_TTS, _say_wav
from kiss.tests.webapp.test_voice_wake_word import (
    _FINALS_JS,
    _launch_chromium_with_mic,
    _open_listening_page,
)

# Reads what woke the listener so far and, in the same task, drags the
# slider to 85: a wake the page records later came at 85.
_WAKES_THEN_85_JS = """() => {
  const wakes = window.__wakes.slice();
  const s = document.getElementById('cfg-voice-sensitivity');
  s.value = '85';
  s.dispatchEvent(new Event('input', {bubbles: true}));
  return wakes;
}"""


@unittest.skipUnless(HAVE_MAC_TTS, "requires macOS `say` and `afconvert`")
@pytest.mark.usefixtures("stand_in_microphone")
class TestSensitivitySliderBrowser(unittest.TestCase):
    """Dragging the settings-panel slider changes what real spoken
    audio wakes the in-browser (remote webapp) listener."""

    def setUp(self) -> None:
        self.server, _, tmpdir = start_threaded_tls_daemon(self, "kiss-wake-sensitivity-")
        # Said without a pause, the greeting and the wake phrase land in
        # one grammar final ("hey sir hey sore car"), which only the
        # trailing-alias match (sensitivity >= 75) accepts.  The pause
        # comes first: the stand-in microphone plays the recording from
        # the moment it opens, and the listener hears it from its first
        # audio block on, some 100 ms later.  A recording that began
        # with the greeting lost the start of its first saying; the
        # grammar recognizer then wrote what was left of that greeting
        # as noise ("[unk] hey sore car"), and the wake phrase after at
        # most 0.35 s of noise wakes at every sensitivity (voice.js
        # ``wakeWithLeadingNoise``).
        self.wav = _say_wav(tmpdir, "hey", "[[slnc 1500]] hey there Hey Sorcar")

    @pytest.mark.slow
    def test_slider_changes_browser_wake_sensitivity(self) -> None:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            browser = _launch_chromium_with_mic(pw, self.wav)
            try:
                page = _open_listening_page(browser, self.server.port, 50)
                slider = page.evaluate(
                    "(() => { const s = document.getElementById("
                    "'cfg-voice-sensitivity'); return s &&"
                    " {value: s.value, min: s.min, max: s.max}; })()"
                )
                self.assertIsNotNone(slider, "sensitivity slider missing")
                self.assertEqual(slider["value"], "50")
                self.assertEqual(slider["min"], "0")
                self.assertEqual(slider["max"], "100")
                # Chromium loops the WAV: two finals of each recognizer
                # that heard the greeting mean one whole saying of it
                # was decoded at 50.
                for kind in ("result", "free-result"):
                    page.wait_for_function(_FINALS_JS, arg=[kind, "hey", 2], timeout=300_000)
                self.assertEqual(
                    page.evaluate(_WAKES_THEN_85_JS), [], "audio must not wake at sensitivity 50",
                )
                self.assertEqual(
                    page.evaluate(
                        "localStorage.getItem('kissVoiceSensitivity')"
                    ),
                    "85",
                    "slider must persist the sensitivity",
                )
                page.wait_for_function("window.__wakes.length > 0", timeout=120_000)
                self.assertEqual(set(page.evaluate("window.__wakes")), {"85"})
                fresh = browser.new_context(ignore_https_errors=True)
                fresh_page = fresh.new_page()
                goto_retrying_network_change(
                    fresh_page,
                    f"https://127.0.0.1:{self.server.port}/",
                    wait_until="load",
                    timeout=60_000,
                )
                self.assertEqual(
                    fresh_page.evaluate(
                        "document.getElementById("
                        "'cfg-voice-sensitivity').value"
                    ),
                    "80",
                    "a fresh profile must default the slider to 80",
                )
                fresh.close()
            finally:
                browser.close()


if __name__ == "__main__":
    unittest.main()
