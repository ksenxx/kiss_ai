# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `harness` module fixture is imported from a
#   sibling test module and reused as a parameter)
"""E2E tests in a real browser: "Show/hide summaries" and "Voice and Speech" of the Settings sheet.

A REAL browser (Playwright Chromium) visits the chat page of a REAL
:class:`RemoteAccessServer`.

* "Show/hide summaries" is ticked on a fresh install.  Cleared and saved
  (the sheet saves when it closes), it is the daemon's ``summaries``
  setting: the next run of the process is offered no ``summary`` tool
  and is told nothing of the 10-step rule, so it spends no token on a
  summary.  Ticked again, the next run gets both back.
* "Voice and Speech" starts folded and holds "Auto submit spoken task",
  the wake phrase's sensitivity, the microphone, the speaker and the
  mute.  The browser's devices are Chromium's fake ones (two
  microphones, two speakers), which it names only to a page that may
  use the microphone: "List devices" is refused at first, as it is for
  a user who has not allowed the microphone, and lists them once it is
  allowed.  Dictation then opens the microphone chosen and moves to
  another one picked while it listens, here or on another page of the
  profile, whose choice the browser tells this page of; the "sent"
  clip of a message sounds on the speaker chosen; the mute button
  stops a reply that is being spoken and silences what comes after it;
  and the three choices are there after a reload.

Nothing of the page is replaced: the recorder of ``_REMEMBER_AUDIO_JS``
hands every call on to the browser and notes the microphone each
request opened and the speaker each clip sounded on.  What a real
device cannot be made to do on demand (a microphone or a speaker that
was unplugged, a browser that cannot route sound) is driven in
``src/kiss/webapp/test/audioPrefs.test.js`` and ``chatSounds.test.js``.
"""

from __future__ import annotations

import base64
import io
import wave

import pytest
from playwright.sync_api import expect, sync_playwright

from kiss.core.config import DEFAULT_CONFIG
from kiss.tests.agents.seas.sea_contract import system_message, tool_names
from kiss.tests.agents.sorcar.test_summary_tool import _first_request
from kiss.tests.conftest import (
    goto_retrying_network_change,
    reload_retrying_network_change,
    wait_for,
)
from kiss.tests.server.test_explorer_scm_commands import (
    _request,
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_projects_page import _open_page, _open_settings, _save_settings

# The heading of the system prompt's section on the 10-step rule.
_RULE = "## Periodic Activity Summaries"
_DESKTOP = {"width": 1400, "height": 900}

# Notes what the page asks of the browser's audio, which stays the
# browser's own: the label of the microphone each request opened
# (`window.__mics`) and, for each clip the page makes, its file and the
# speaker it sounded on (`window.__clips`; `speaker` is null until the
# clip sounds) and its player (`window.__players`).
_REMEMBER_AUDIO_JS = """
() => {
  window.__mics = [];
  window.__clips = [];
  window.__players = [];
  const media = navigator.mediaDevices;
  const open = media.getUserMedia.bind(media);
  media.getUserMedia = async constraints => {
    const stream = await open(constraints);
    window.__mics.push(stream.getAudioTracks()[0].label);
    return stream;
  };
  const RealAudio = window.Audio;
  window.Audio = function Audio(src) {
    const element = new RealAudio(src);
    const clip = {file: String(src).split('/').pop().split('?')[0], speaker: null};
    window.__clips.push(clip);
    window.__players.push(element);
    element.addEventListener('playing', () => {
      clip.speaker = element.sinkId;
    });
    return element;
  };
}
"""
# Another document of the page's origin (a frame of it) chooses the
# microphone *mic*, and in the same task the page chooses the default:
# what the browser tells the page of the other choice (`window.__heard`:
# the value of each `storage` event) is queued for a later task, so it
# comes after the page's own.
_CHOOSE_AFTER_ANOTHER_DOCUMENT_JS = """
mic => {
  window.__heard = [];
  window.addEventListener('storage', event => window.__heard.push(event.newValue));
  const frame = document.body.appendChild(document.createElement('iframe'));
  frame.contentWindow.localStorage.setItem('kissAudioMic', mic);
  const list = document.getElementById('cfg-audio-mic');
  list.value = '';
  list.dispatchEvent(new Event('change', {bubbles: true}));
}
"""
# The daemon's `talk` event for a spoken reply, delivered the way
# media/transport.js delivers every event of the daemon.
_SPEAK_JS = """([audioB64, talkId]) => window.dispatchEvent(new MessageEvent('message', {
  data: {type: 'talk', text: 'hello', audioB64, audioMime: 'audio/wav', talkId},
}))"""
# Whether the clip of the player *i* is sounding.
_SOUNDING_JS = """i => window.__players.length > i
  && !window.__players[i].paused && window.__players[i].currentTime > 0"""
# The texts of the entries of the select *id*.
_ENTRIES_JS = "id => Array.from(document.getElementById(id).options, o => o.textContent)"
# Whether a file tab named *name* is open.
_FILE_TAB_JS = """name =>
  window._testApi.openTabs().some(t => t.isContentTab && t.title === name)"""


@pytest.fixture(scope="module")
def browser(tmp_path_factory):
    """A headless Chromium with Chromium's fake audio devices, the microphone not yet allowed.

    The fake devices are two microphones and two speakers.  The
    microphones play a silent file, so a dictation hears nothing that
    it would send to be transcribed.  A page's request for the
    microphone is refused until its context is granted it, as it is
    while the user has not allowed it.
    """
    silence = tmp_path_factory.mktemp("microphone") / "silence.wav"
    with wave.open(str(silence), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(bytes(2 * 16000 * 5))
    with sync_playwright() as p:
        b = p.chromium.launch(
            channel="chromium",
            headless=True,
            args=[
                "--ignore-certificate-errors",
                "--use-fake-device-for-media-stream",
                f"--use-file-for-fake-audio-capture={silence}",
            ],
        )
        yield b
        b.close()


def _summaries_stored(harness) -> bool:
    """The daemon's ``summaries`` setting, read over a connection of its own."""
    stored: bool = _request(harness, {"type": "getConfig"}, "configData")["config"]["summaries"]
    return stored


def test_show_hide_summaries_is_ticked_at_first_and_cleared_spends_no_token_on_a_summary(
    browser, harness, monkeypatch, tmp_path,
):
    """The box is the daemon's ``summaries`` setting, which every run of the process reads."""
    # The daemon applies saved settings to this process too: undone with the test.
    monkeypatch.setattr(DEFAULT_CONFIG, "summaries", DEFAULT_CONFIG.summaries)
    context, page = _open_page(browser, harness, viewport=_DESKTOP)
    try:
        _open_settings(page)
        box = page.locator("#cfg-summaries")
        expect(page.locator("label", has=box)).to_have_text("Show/hide summaries")
        expect(box).to_be_checked()
        assert _summaries_stored(harness) is True
        request = _first_request(tmp_path)
        assert "summary" in tool_names(request) and _RULE in system_message(request)

        box.uncheck()
        page.click("#settings-panel-close")
        assert wait_for(lambda: _summaries_stored(harness) is False), "saved with the sheet"
        request = _first_request(tmp_path)
        assert "summary" not in tool_names(request), "no tool to call"
        assert _RULE not in system_message(request), "no rule to follow"

        # The sheet shows it cleared from then on; ticked again, the summaries are back.
        reload_retrying_network_change(page)
        page.wait_for_selector("#task-input", state="visible", timeout=30000)
        _open_settings(page)
        expect(box).not_to_be_checked()
        box.check()
        page.click("#settings-panel-close")
        assert wait_for(lambda: _summaries_stored(harness) is True)
        request = _first_request(tmp_path)
        assert "summary" in tool_names(request) and _RULE in system_message(request)
    finally:
        _save_settings(harness, summaries=True)
        context.close()


def _unfold_voice_and_speech(page):
    """Open the Settings sheet and unfold its "Voice and Speech"; return the subpanel's body."""
    _open_settings(page)
    body = page.locator("#voice-speech-body")
    expect(body).to_be_hidden()
    page.click("#voice-speech-toggle")
    expect(body).to_be_visible()
    return body


def _spoken_reply() -> str:
    """Half a minute of silence as a WAV file in base64: a reply long enough to be muted."""
    clip = io.BytesIO()
    with wave.open(clip, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(1)
        out.setframerate(8000)
        out.writeframes(b"\x80" * 8000 * 30)
    return base64.b64encode(clip.getvalue()).decode()


def _send_file_prompt(page, name: str) -> None:
    """Send the prompt *name*, a file of the chat's folder: the daemon answers with the file."""
    page.fill("#task-input", name)
    page.press("#task-input", "Enter")
    page.wait_for_function(_FILE_TAB_JS, arg=name, timeout=15000)


@pytest.mark.usefixtures("stand_in_microphone")
def test_voice_and_speech_lists_the_devices_and_the_page_uses_the_ones_chosen(browser, harness):
    """The subpanel, from a page not yet allowed the microphone to the choices a reload shows."""
    context, page = _open_page(browser, harness, viewport=_DESKTOP)
    try:
        page.evaluate(_REMEMBER_AUDIO_JS)
        body = _unfold_voice_and_speech(page)
        for control in (
            "cfg-voice-auto-submit", "cfg-voice-sensitivity", "cfg-audio-mic", "cfg-audio-speaker",
            "cfg-audio-mute",
        ):
            expect(body.locator(f"#{control}")).to_be_visible()

        # Not allowed the microphone, the browser names no device: each list
        # holds the default alone, and "List devices", which asks for the
        # microphone, says that it was refused.
        note = page.locator("#cfg-audio-note")
        list_devices = page.locator("#cfg-audio-devices")
        assert page.evaluate(_ENTRIES_JS, "cfg-audio-mic") == ["System default"]
        assert page.evaluate(_ENTRIES_JS, "cfg-audio-speaker") == ["System default"]
        expect(note).to_be_hidden()
        list_devices.click()
        expect(note).to_contain_text("Permission denied")

        # The user allows it: asked again, the browser names its devices.
        context.grant_permissions(["microphone"])
        list_devices.click()
        expect(page.locator("#cfg-audio-mic option")).to_have_text(
            ["System default", "Fake Audio Input 1", "Fake Audio Input 2"],
        )
        expect(page.locator("#cfg-audio-speaker option")).to_have_text(
            ["System default", "Fake Audio Output 1", "Fake Audio Output 2"],
        )
        expect(list_devices).to_be_hidden()
        expect(note).to_be_hidden()
        assert page.evaluate("window.__mics") == ["Fake Default Audio Input"]
        page.select_option("#cfg-audio-mic", label="Fake Audio Input 2")
        page.select_option("#cfg-audio-speaker", label="Fake Audio Output 2")
        speaker = page.input_value("#cfg-audio-speaker")
        assert speaker, "the browser's id of the speaker, not the default's empty one"
        page.click("#settings-panel-close")

        # Dictation listens on the microphone chosen, and moves to another
        # one picked while it listens.
        dictate = page.locator("#dictate-btn")
        dictate.click()
        page.wait_for_function("() => window.__mics.length === 2")
        assert page.evaluate("window.__mics[1]") == "Fake Audio Input 2"
        expect(dictate).to_have_attribute("aria-pressed", "true")
        _unfold_voice_and_speech(page)
        page.select_option("#cfg-audio-mic", label="Fake Audio Input 1")
        page.wait_for_function("() => window.__mics.length === 3")
        assert page.evaluate("window.__mics[2]") == "Fake Audio Input 1"
        expect(dictate).to_have_attribute("aria-pressed", "true")

        # Another document of the profile chooses a microphone, and this
        # page hears of it only after the user chose the default here: that
        # choice stands, and the dictation, which moved for it, does not
        # start over for the late news.  The next choice of another page is
        # the newer one: the dictation moves to it.
        here = page.input_value("#cfg-audio-mic")
        elsewhere = page.locator("#cfg-audio-mic option", has_text="Fake Audio Input 2")
        late = elsewhere.get_attribute("value")
        page.evaluate(_CHOOSE_AFTER_ANOTHER_DOCUMENT_JS, late)
        page.wait_for_function("mic => window.__heard.includes(mic)", arg=late)
        page.wait_for_function("() => window.__mics.length > 3")
        other = context.new_page()
        goto_retrying_network_change(other, harness.base_url + "/")
        other.evaluate("mic => localStorage.setItem('kissAudioMic', mic)", here)
        page.wait_for_function(
            "() => window.__mics.length > 4 && window.__mics.at(-1) === 'Fake Audio Input 1'",
        )
        assert page.evaluate("window.__mics.slice(3)") == [
            "Fake Default Audio Input", "Fake Audio Input 1",
        ]
        expect(page.locator("#cfg-audio-mic option:checked")).to_have_text("Fake Audio Input 1")
        expect(dictate).to_have_attribute("aria-pressed", "true")
        # The wake sensitivity set on the other page's slider shows on this
        # page's slider and its label.
        _unfold_voice_and_speech(other)
        for level in ("10", "80"):
            other.locator("#cfg-voice-sensitivity").fill(level)
            expect(page.locator("#cfg-voice-sensitivity")).to_have_value(level)
            expect(page.locator("#cfg-voice-sensitivity-value")).to_have_text(level)
        other.close()
        page.click("#settings-panel-close")
        dictate.click()
        expect(dictate).to_have_attribute("aria-pressed", "false")

        # A message sent sounds its "sent" clip on the speaker chosen ...
        _send_file_prompt(page, "README.md")
        page.wait_for_function("() => window.__clips.some(clip => clip.speaker !== null)")
        assert page.evaluate("window.__clips") == [{"file": "chat-send.mp3", "speaker": speaker}]

        # A reply being spoken stops when the page is muted, and the one
        # waiting behind it is not started.  Unmuted, the next one is spoken.
        _unfold_voice_and_speech(page)
        mute = page.locator("#cfg-audio-mute")
        expect(mute).to_have_text("Mute sounds and speech")
        expect(mute).to_have_attribute("aria-pressed", "false")
        reply = _spoken_reply()
        page.evaluate(_SPEAK_JS, [reply, "talk-1"])
        page.evaluate(_SPEAK_JS, [reply, "talk-2"])
        page.wait_for_function(_SOUNDING_JS, arg=1)
        mute.click()
        expect(mute).to_have_attribute("aria-pressed", "true")
        page.wait_for_function("() => window.__players[1].paused")
        mute.click()
        page.evaluate(_SPEAK_JS, [reply, "talk-3"])
        page.wait_for_function(_SOUNDING_JS, arg=2)
        assert page.evaluate("window.__players.length") == 3, "the reply that waited was skipped"

        # A muted page makes no clip for a message sent.
        mute.click()
        expect(mute).to_have_attribute("aria-pressed", "true")
        page.wait_for_function("() => window.__players[2].paused")
        page.click("#settings-panel-close")
        _send_file_prompt(page, "feature.txt")
        assert page.evaluate("window.__players.length") == 3, "muted"

        # The next visit: muted still, on the same microphone and speaker.
        reload_retrying_network_change(page)
        page.wait_for_selector("#task-input", state="visible", timeout=30000)
        page.evaluate(_REMEMBER_AUDIO_JS)
        _unfold_voice_and_speech(page)
        expect(mute).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#cfg-audio-mic option:checked")).to_have_text("Fake Audio Input 1")
        chosen = page.locator("#cfg-audio-speaker option:checked")
        expect(chosen).to_have_text("Fake Audio Output 2")
        assert page.input_value("#cfg-audio-speaker") == speaker
        page.click("#settings-panel-close")
        _send_file_prompt(page, "main-only.txt")
        assert page.evaluate("window.__clips") == [], "muted"
    finally:
        context.close()
