# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `harness` module fixture is imported from a
#   sibling test module and reused as a parameter)
"""E2E tests: dictation, the composer's mic (``#dictate-btn``).

A REAL browser (Playwright Chromium) visits the chat page of a REAL
:class:`RemoteAccessServer`, so the dictation code of ``media/voice.js``
runs on the browser's own microphone and audio graph, in the page's own
style sheets.  The browser's microphone is Chromium's fake device: the
user blocks it in the first test, it plays a tone in the next two and,
in the last, a Spanish sentence read aloud by the model that speaks for
the ``talk`` tool, which the daemon's own transcription models answer.
A tone has no words, so the words and the transcript of the tone tests
are the fixed replies of a local stand-in for the transcription API.

What a real microphone cannot be made to do on demand (a permission
prompt nobody answers, a device unplugged in mid-sentence, a transcript
that never comes, a missing microphone answered after the deadline) is
driven with a scripted microphone in
``src/kiss/webapp/test/dictation.test.js``.  Which microphones the
page asked for is read off the list the full Chromium keeps of them
(``chrome://webrtc-internals``), on a machine with no microphone: a
mic turned off while the browser looks for a chosen one that is gone
asks for no other.
"""

from __future__ import annotations

import base64
import io
import re
import time
import wave
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import expect, sync_playwright

from kiss.core.speech_synthesis import (
    DEFAULT_TTS_MODEL,
    DEFAULT_TTS_VOICE,
    TTS_SYSTEM_PROMPT,
    TalkSynthesisAgent,
    audio_timeout_seconds,
)
from kiss.server.speech import SAMPLE_RATE, trim_trailing_silence
from kiss.tests.conftest import reload_retrying_network_change, requires_openai_api_key
from kiss.tests.server.test_dictation import SpeechApi
from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.server.test_voice_dual_check import _tone_pcm
from kiss.tests.webapp.test_workspace_sections import _open_page

# A statement: handed a request or a question, the reader may answer it
# instead of reading it aloud.  The transcriber may mishear one word of
# a synthetic voice, so two of the three Spanish words are asked for.
SPANISH = "Mañana voy a comprar pan y leche."
SPANISH_WORDS = ("mañana", "comprar", "leche")
DRAFT = "Shopping: [END]"
CURSOR = len("Shopping: ")

# The colour of the mic's icon, and the colour that the palette's token
# (`--error`, `--red`, ...) stands for where the mic is.
_MIC_COLOUR_JS = """token => {
  const probe = document.createElement('span');
  probe.style.color = `var(${token})`;
  document.body.appendChild(probe);
  const expected = getComputedStyle(probe).color;
  probe.remove();
  return [getComputedStyle(document.getElementById('dictate-btn')).color, expected];
}"""

# The id of a microphone the browser does not have (any more).
_GONE_MIC = "a-microphone-unplugged-since"

# Ask the browser for the microphone it knows by an id, as the mic does
# for the one chosen in Settings: the name of its refusal, or "granted".
_ASK_FOR_MIC_JS = """id => navigator.mediaDevices
  .getUserMedia({audio: {deviceId: {exact: id}}})
  .then(stream => {
    stream.getTracks().forEach(track => track.stop());
    return 'granted';
  }, refusal => refusal.name)"""

# Keep what the mic looked like each time its state changed: its classes
# and the colour of its icon.
_WATCH_MIC_JS = """() => {
  const mic = document.getElementById('dictate-btn');
  window.__micStates = [];
  new MutationObserver(() => {
    window.__micStates.push([mic.className, getComputedStyle(mic).color]);
  }).observe(mic, {attributes: true, attributeFilter: ['class']});
}"""


# The wall-clock time (ms, as Date.now) the mic first stopped hearing.
_WATCH_HEARING_ENDS_JS = """() => {
  const mic = document.getElementById('dictate-btn');
  let heard = false;
  window.__hearingEndedAt = null;
  new MutationObserver(() => {
    const hearing = mic.classList.contains('dictate-hearing');
    if (heard && !hearing && window.__hearingEndedAt === null) {
      window.__hearingEndedAt = Date.now();
    }
    heard = heard || hearing;
  }).observe(mic, {attributes: true, attributeFilter: ['class']});
}"""


class _TimedRequests(list[dict[str, Any]]):
    """The stand-in's request list, with the wall-clock time each request came in."""

    def __init__(self) -> None:
        super().__init__()
        self.times_ms: list[float] = []

    def append(self, request: dict[str, Any]) -> None:
        """Keep *request* and the time (ms since the epoch, as Date.now) it came in."""
        self.times_ms.append(time.time() * 1000)
        super().append(request)


def _wait_streamed(page, sent: list[dict], seconds: float) -> None:
    """Pump Playwright until the page has streamed *seconds* of an utterance.

    The page streams an utterance (``voiceStream``) only once it is longer
    than the shortest speech it keeps, so one cut after this is transcribed.
    """
    needed = seconds * 2 * SAMPLE_RATE
    deadline = time.monotonic() + 30
    while sum(
        len(base64.b64decode(f["audio"])) for f in sent if f.get("type") == "voiceStream"
    ) < needed:
        assert time.monotonic() < deadline, f"{seconds} s of speech not streamed in 30 s"
        page.wait_for_timeout(20)


# What the stand-in for the transcription API makes out while it is sent
# the audio, a word a piece and more of them than a line of the box
# holds, and in the audio it is sent whole.
_WORDS = (
    "Open", " the", " kitchen", " window", " and", " let", " some", " fresh", " air", " in",
    " before", " the", " guests", " arrive", " then", " close", " the", " door", " to", " the",
    " garden", " so", " that", " the", " cat", " stays", " inside",
)
_HEARD = (
    "Open the kitchen window and let some fresh air in before the guests arrive, "
    "then close the door to the garden so that the cat stays inside."
)

# The dimmed words of an utterance once they fill more than a line, or
# null until then: where they are drawn, where a word typed after the
# text of the box would be (after that text and a blank, on the box's
# first line), and how tall the box and the composer around it are.
_PREVIEW_JS = """() => {
  const box = document.getElementById('task-input');
  const words = document.querySelector('#dictation-preview .dictation-words');
  const lines = words ? [...words.getClientRects()] : [];
  if (new Set(lines.map(line => Math.round(line.top))).size < 2) return null;
  const style = getComputedStyle(box);
  const pen = document.createElement('canvas').getContext('2d');
  pen.font = style.font;
  const frame = box.getBoundingClientRect();
  const composer = box.parentElement.getBoundingClientRect();
  const firstLine = frame.top + parseFloat(style.borderTopWidth) + parseFloat(style.paddingTop);
  return {
    value: box.value,
    text: words.textContent,
    left: lines[0].left,
    typedLeft: frame.left + parseFloat(style.borderLeftWidth) +
      parseFloat(style.paddingLeft) + pen.measureText(box.value + ' ').width,
    onFirstLine: lines[0].top >= firstLine - 2 &&
      lines[0].bottom <= firstLine + parseFloat(style.lineHeight) + 2,
    inTheComposer: lines.every(line => line.left >= composer.left &&
      line.right <= composer.right && line.bottom <= composer.bottom + 0.5),
    onScreen: composer.bottom <= innerHeight,
    boxHeight: frame.height,
    colour: getComputedStyle(words).color,
    placeholder: getComputedStyle(box, '::placeholder').color,
  };
}"""


@pytest.fixture(scope="module")
def chromium():
    """The Chromium launcher of one Playwright for every test of this module."""
    with sync_playwright() as playwright:
        yield playwright.chromium


@pytest.fixture
def speech_api(monkeypatch):
    """A stand-in for the transcription API, which the daemon's requests go to."""
    api = SpeechApi(
        heard={"text": _HEARD, "languages": [{"code": "en"}]}, written=f"en\n{_HEARD}",
        words=_WORDS,
    )
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{api.port}/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-kiss-dictation-test")
    yield api
    api.close()


def _launch(chromium, microphone: str):
    """Launch a headless Chromium with a microphone.

    *microphone* is the answer to the page's request for it: ``deny``,
    or the path of the WAV file that the microphone plays once, from
    the moment it opens, before it goes silent.
    """
    answer = "=deny" if microphone == "deny" else ""
    plays = [] if answer else [f"--use-file-for-fake-audio-capture={microphone}%noloop"]
    return chromium.launch(
        headless=True,
        args=[
            "--ignore-certificate-errors",
            "--use-fake-device-for-media-stream",
            f"--use-fake-ui-for-media-stream{answer}",
            "--mute-audio",
            *plays,
        ],
    )


def _mic_wav(path: Path, pcm: bytes, rate: int) -> None:
    """Write the WAV at *path*: *pcm* (mono, 16-bit) with silence around it.

    One second before it and four after: past the end of its file the
    fake microphone goes on repeating the last few milliseconds, which
    must be silent.
    """
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(bytes(2 * rate) + pcm + bytes(8 * rate))


def _read_aloud(script: str) -> tuple[bytes, int]:
    """Return *script* read aloud, as mono 16-bit PCM and its sample rate.

    The reader is the model that speaks for the ``talk`` tool.
    """
    agent = TalkSynthesisAgent("dictation-test-speech")
    agent.run(
        model_name=DEFAULT_TTS_MODEL,
        prompt_template="Script:\n{script}",
        arguments={"script": script},
        system_prompt=TTS_SYSTEM_PROMPT.format(tone="in a clear, natural tone"),
        is_agentic=False,
        model_config={
            "modalities": ["text", "audio"],
            "audio": {"voice": DEFAULT_TTS_VOICE, "format": "wav"},
            "timeout": audio_timeout_seconds(),
        },
        verbose=False,
    )
    reading = base64.b64decode(getattr(agent.model, "last_audio_data", None) or "")
    with wave.open(io.BytesIO(reading), "rb") as spoken:
        assert (spoken.getnchannels(), spoken.getsampwidth()) == (1, 2)
        return spoken.readframes(spoken.getnframes()), spoken.getframerate()


def _mic_colours(page, state: str) -> list[str]:
    """Return the colours the watched mic had while its classes held *state*."""
    return [
        colour
        for classes, colour in page.evaluate("window.__micStates")
        if state in classes.split()
    ]


def test_a_blocked_microphone_turns_the_mic_off_in_the_error_colour(chromium, harness):
    """The user has blocked the microphone for the site.

    The mic goes back to off, says why in its tooltip and in a
    notification, and shows the palette's error colour with the pointer
    on it and away from it.  The remote skin's colours for the
    composer's buttons used to outrank the error colour, so a failed
    mic looked like one never clicked.
    """
    browser = _launch(chromium, "deny")
    try:
        _context, page, sent = _open_page(browser, harness)
        mic = page.locator("#dictate-btn")
        mic.click()
        expect(mic).to_have_class(re.compile(r"\bdictate-error\b"))
        expect(mic).to_have_attribute("aria-pressed", "false")
        expect(mic).to_have_attribute(
            "data-tooltip",
            re.compile(r"^Dictation error: Microphone access was denied\."),
        )
        expect(page.locator(".kiss-notification")).to_contain_text(
            "Microphone access was denied.",
        )
        mic_colour, error = page.evaluate(_MIC_COLOUR_JS, "--error")
        assert mic_colour == error, "under the pointer"
        page.mouse.move(5, 300)
        mic_colour, error = page.evaluate(_MIC_COLOUR_JS, "--error")
        assert mic_colour == error, "with the pointer away"
        assert not [f for f in sent if f.get("type") == "voiceTranscribe"]
    finally:
        browser.close()


@pytest.mark.usefixtures("stand_in_microphone")
def test_the_mic_turned_off_in_mid_sentence_types_what_it_heard(
    chromium, harness, tmp_path, speech_api,
):
    """The mic is turned off while a sound still comes in.

    The mic is red while it hears the sound.  What it heard up to the
    click goes to the daemon, marked as dictation, and the mic (off,
    with the pointer still on it) is amber until the transcript is
    back, which is typed although the mic is off.
    """
    _mic_wav(tmp_path / "tone.wav", _tone_pcm(20.0), SAMPLE_RATE)
    browser = _launch(chromium, str(tmp_path / "tone.wav"))
    try:
        _context, page, sent = _open_page(browser, harness)
        page.evaluate(_WATCH_MIC_JS)
        mic = page.locator("#dictate-btn")
        mic.click()
        expect(mic).to_have_class(re.compile(r"\bdictate-hearing\b"), timeout=30_000)
        _wait_streamed(page, sent, 1.0)
        mic.click()
        expect(mic).to_have_attribute("aria-pressed", "false")
        expect(page.locator("#task-input")).to_have_value(_HEARD, timeout=120_000)
        expect(mic).to_have_class("toggle-btn")

        _mic, red = page.evaluate(_MIC_COLOUR_JS, "--red")
        _mic, amber = page.evaluate(_MIC_COLOUR_JS, "--warning")
        assert red != amber
        assert set(_mic_colours(page, "dictate-hearing")) == {red}
        states = page.evaluate("window.__micStates")
        off = [(classes, colour) for classes, colour in states if "active" not in classes.split()]
        assert ("toggle-btn dictate-transcribing", amber) in off, off

        (request,) = [f for f in sent if f.get("type") == "voiceTranscribe"]
        assert request["dictation"] is True and "wakePrefixed" not in request
        heard_seconds = len(base64.b64decode(request["audio"])) / (2 * SAMPLE_RATE)
        assert 0.5 < heard_seconds < 15, "cut at the click, not at the tone's end"
        assert len(speech_api.transcriptions) == 1, "gpt-transcribe is asked once for speech"
        assert len(speech_api.chats) == 1, "and the audio model once for the words"
    finally:
        browser.close()


@pytest.mark.usefixtures("stand_in_microphone")
def test_a_chosen_microphone_that_is_gone_gives_way_to_the_default_one_of_a_mic_left_on(
    chromium, harness, tmp_path, speech_api,
):
    """The microphone chosen in Settings has been unplugged since.

    The browser refuses the request for it.  A mic turned off while the
    browser still looks stays off and reports nothing; a mic left on
    listens on the default microphone instead.
    """
    _mic_wav(tmp_path / "tone.wav", _tone_pcm(20.0), SAMPLE_RATE)
    browser = _launch(chromium, str(tmp_path / "tone.wav"))
    try:
        _context, page, sent = _open_page(browser, harness)
        # The page reads the choice when it loads.
        page.evaluate("id => localStorage.setItem('kissAudioMic', id)", _GONE_MIC)
        reload_retrying_network_change(page)
        page.wait_for_selector("#task-input", state="visible", timeout=30_000)
        mic = page.locator("#dictate-btn")
        # On and off in one task: off while the browser looks for the microphone.
        mic.evaluate("mic => { mic.click(); mic.click(); }")
        # The browser answers its requests in turn: once it has refused
        # this one, it has refused the mic's.
        assert page.evaluate(_ASK_FOR_MIC_JS, _GONE_MIC) == "OverconstrainedError"
        expect(mic).to_have_class("toggle-btn")
        expect(mic).to_have_attribute("data-tooltip", re.compile(r"^(?!Dictation error)"))
        expect(page.locator(".kiss-notification")).to_have_count(0)
        mic.click()
        expect(mic).to_have_class(re.compile(r"\bdictate-hearing\b"), timeout=30_000)
        _wait_streamed(page, sent, 0.5)
        mic.click()
        expect(page.locator("#task-input")).to_have_value(_HEARD, timeout=120_000)
    finally:
        browser.close()


# The requests for a microphone in the list Chromium's diagnostics page
# keeps of them (what each asked for, and how it failed), and whether
# the list has both requests for the microphone given.
_MIC_REQUESTS_JS = """() => Array.from(
  document.querySelectorAll('.user-media-request-div-class'), request => request.textContent)"""
_LISTED_TWICE_JS = """id => Array.from(document.querySelectorAll('.user-media-request-div-class'))
  .filter(request => request.textContent.includes(id)).length === 2"""


def _asked_for_the_chosen_microphone(page, diagnostics, probe: str) -> list[bool]:
    """Each microphone request the mic has made so far: whether it named the chosen one.

    The browser answers the requests of a page in turn and lists them
    in the order they were made.  So the page asks twice for *probe*,
    a microphone no machine has: the first refusal comes after the
    mic's own, and whatever the mic asked for on that is listed before
    the second request.
    """
    for _ in range(2):
        assert page.evaluate(_ASK_FOR_MIC_JS, probe) == "NotFoundError"
    diagnostics.wait_for_function(_LISTED_TWICE_JS, arg=probe)
    requests = diagnostics.evaluate(_MIC_REQUESTS_JS)
    return [_GONE_MIC in request for request in requests if "probe-" not in request]


def test_a_mic_turned_off_while_the_browser_looks_for_a_chosen_microphone_asks_for_no_other(
    chromium, harness,
):
    """The machine has no microphone, and the one chosen in Settings is gone.

    The full Chromium lists what a page asked it for.  A mic turned off
    while the browser still looks for the chosen microphone asks for
    that one alone; a mic left on asks for the default one too, and
    fails as there is none.
    """
    try:
        browser = chromium.launch(
            headless=True, channel="chromium", args=["--ignore-certificate-errors"],
        )
    except PlaywrightError:
        pytest.skip("the full Chromium, whose diagnostics page lists the requests, is not here")
    try:
        context, page, _sent = _open_page(browser, harness)
        if page.evaluate(_ASK_FOR_MIC_JS, "probe-0") != "NotFoundError":
            pytest.skip("this machine has a microphone")
        diagnostics = context.new_page()
        diagnostics.goto("chrome://webrtc-internals/")
        page.evaluate("id => localStorage.setItem('kissAudioMic', id)", _GONE_MIC)
        reload_retrying_network_change(page)
        page.wait_for_selector("#task-input", state="visible", timeout=30_000)
        mic = page.locator("#dictate-btn")
        # On and off in one task: off while the browser looks for the microphone.
        mic.evaluate("mic => { mic.click(); mic.click(); }")
        assert _asked_for_the_chosen_microphone(page, diagnostics, "probe-1") == [True]
        expect(mic).to_have_class("toggle-btn")
        mic.click()
        expect(mic).to_have_attribute(
            "data-tooltip", re.compile(r"^Dictation error:"), timeout=30_000,
        )
        asked = _asked_for_the_chosen_microphone(page, diagnostics, "probe-2")
        assert sorted(asked) == [False, True, True], "the default one, of the mic left on alone"
    finally:
        browser.close()


@pytest.mark.usefixtures("stand_in_microphone")
def test_words_are_shown_while_they_are_spoken_and_typed_when_a_pause_ends_them(
    chromium, harness, tmp_path, speech_api,
):
    """Someone says a sentence after the text of the box and falls silent.

    The audio goes to the daemon while it is spoken, and the words made
    out so far stand dimmed after the text, where the transcript is
    typed once the pause has ended the utterance; the composer makes
    room for those that do not fit the line.  The daemon asks for the
    transcript during the pause, while the page still records it, of
    the very audio the page then sends whole: one request is all it
    takes.
    """
    _mic_wav(tmp_path / "tone.wav", _tone_pcm(1.5), SAMPLE_RATE)
    speech_api.transcriptions = asked_at = _TimedRequests()
    browser = _launch(chromium, str(tmp_path / "tone.wav"))
    try:
        _context, page, sent = _open_page(browser, harness, width=1100)
        page.evaluate(_WATCH_HEARING_ENDS_JS)
        page.fill("#task-input", "Note:")
        box_height = page.locator("#task-input").bounding_box()["height"]
        _mic, faint = page.evaluate(_MIC_COLOUR_JS, "--faint")
        mic = page.locator("#dictate-btn")
        mic.click()
        shown = page.wait_for_function(_PREVIEW_JS, timeout=30_000).json_value()
        assert shown["text"].startswith("Open the kitchen window and"), shown
        assert "".join(_WORDS).startswith(shown["text"]), shown
        assert abs(shown["left"] - shown["typedLeft"]) < 1.5, shown
        assert shown["onFirstLine"] and shown["inTheComposer"] and shown["onScreen"], shown
        assert shown["boxHeight"] == box_height, "the text box keeps the height of its text"
        assert shown["colour"] == faint, shown
        assert shown["placeholder"] == "rgba(0, 0, 0, 0)", shown
        assert shown["value"] == "Note:", "the words are no text yet"

        expect(page.locator("#task-input")).to_have_value("Note: " + _HEARD, timeout=120_000)
        # The page sends the utterance whole and stops hearing in one task.
        ended_at = page.evaluate("window.__hearingEndedAt")
        assert asked_at.times_ms and ended_at is not None
        assert asked_at.times_ms[0] < ended_at, "asked for during the pause"
        expect(page.locator("#dictation-preview .dictation-words")).to_have_count(0)
        composer = page.locator("#input-text-wrap")
        expect(composer).not_to_have_class(re.compile(r"\bdictating\b"))
        assert composer.evaluate("composer => composer.style.minHeight") == ""

        (request,) = [f for f in sent if f.get("type") == "voiceTranscribe"]
        utterance = base64.b64decode(request["audio"])
        pieces = [f for f in sent if f.get("type") == "voiceStream"]
        assert {f["round"] for f in pieces} == {request["round"]}
        assert b"".join(base64.b64decode(f["audio"]) for f in pieces) == utterance
        (asked,) = speech_api.transcriptions
        assert asked["pcm"] == trim_trailing_silence(utterance)
        assert len(speech_api.chats) == 1, "the audio model wrote the words once, in the pause"
        (session,) = speech_api.sessions
        assert session["closed"].wait(10), "the words' session ends with the utterance"
        assert len(session["audio"]) > 0
    finally:
        browser.close()


@pytest.mark.live_api
@requires_openai_api_key
@pytest.mark.usefixtures("stand_in_microphone")
def test_spoken_spanish_is_typed_in_spanish_at_the_cursor(chromium, harness, tmp_path):
    """Someone turns the mic on and says a Spanish sentence.

    No wake word is said.  The pause after the sentence ends it; the mic
    is amber while the transcript is on its way.  The sentence then
    stands where the cursor was as it was said, in Spanish, with the
    text around it kept, and is not sent.
    """
    speech, rate = _read_aloud(SPANISH)
    spoken_seconds = len(speech) / (2 * rate)
    _mic_wav(tmp_path / "speech.wav", speech, rate)
    browser = _launch(chromium, str(tmp_path / "speech.wav"))
    try:
        _context, page, sent = _open_page(browser, harness)
        page.fill("#task-input", DRAFT)
        page.evaluate(
            "at => document.getElementById('task-input').setSelectionRange(at, at)",
            CURSOR,
        )
        page.evaluate(_WATCH_MIC_JS)
        mic = page.locator("#dictate-btn")
        mic.click()
        expect(mic).to_have_attribute("aria-pressed", "true")
        page.wait_for_function(
            "draft => document.getElementById('task-input').value !== draft",
            arg=DRAFT,
            timeout=120_000,
        )
        typed = page.input_value("#task-input")
        rest = " " + DRAFT[CURSOR:]
        assert typed.startswith(DRAFT[:CURSOR]) and typed.endswith(rest), typed
        said = typed[CURSOR : len(typed) - len(rest)]
        found = [word for word in SPANISH_WORDS if re.search(rf"\b{word}\b", said, re.I)]
        assert len(found) >= 2, said
        assert not re.search(r"tomorrow|bread|milk", said, re.I), said
        assert page.evaluate(
            "document.getElementById('task-input').selectionStart",
        ) == CURSOR + len(said), "the cursor follows what was typed"

        # One utterance went to the daemon: the sentence, from its first
        # sound to the pause that ended it.
        (request,) = [f for f in sent if f.get("type") == "voiceTranscribe"]
        assert request["dictation"] is True and "wakePrefixed" not in request
        heard_seconds = len(base64.b64decode(request["audio"])) / (2 * SAMPLE_RATE)
        assert spoken_seconds < heard_seconds < spoken_seconds + 4, heard_seconds
        assert not [f for f in sent if f.get("type") == "submit"]
        _mic, amber = page.evaluate(_MIC_COLOUR_JS, "--warning")
        assert amber in _mic_colours(page, "dictate-transcribing")

        mic.click()
        expect(mic).to_have_attribute("aria-pressed", "false")
        expect(mic).not_to_have_class(re.compile(r"\bactive\b"))
        assert page.input_value("#task-input") == typed
    finally:
        browser.close()
