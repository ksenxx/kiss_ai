# Author: Koushik Sen (ksen@berkeley.edu)
# ruff: noqa: F811  (the module fixtures are imported and used by parameter name)
"""Speech in KISS Office end to end: what is said to an office page is written down by Sorcar.

The live captions of a show (``slides-captions.js``) and the voice typing of the speaker notes
(``slides-film.js``) hear the microphone of the office's page (``Office.ai.listen`` of
``ai.js``), cut what they hear into utterances and send each through the AI bridge
(``Office.ai.transcribe``, the ``transcribe`` of ``kiss/server/office_ai.py``) to the
speech-to-text of every voice input of Sorcar, ``dictation.transcribe_said``.

A live daemon serves the real Sorcar page to Chromium, and the page frames a real
``kiss-office --capture`` behind a real ``kiss-relay`` (``OFFICE_BIN_DIR``, as
``test_office_tab.py`` takes it).  Chromium's microphone is a sound file of the test
(``--use-file-for-fake-audio-capture``): a buzz like a voice for half a second, then 1.1
seconds of silence, again and again, so the page hears one utterance every 1.6 seconds.  The
speech-to-text is the real one; its two models are a scripted local server (:class:`Scribe`,
on the scripted chat-completions server of the agent tests), which ``OPENAI_BASE_URL`` sends
their requests to, so nothing leaves the machine and no key is needed.  Where it refuses a
sound it does so as a provider that checks what it is sent: its answer quotes the sound.  The
tests that speak to the daemon without a browser use a real WebSocket, as a page does.
Nothing is mocked; a browser that cannot read the microphone it hands over is Chromium with no
``AudioContext`` to make in the office's page.

Branches that no test of this module reaches, and why:

* ``office_ai._heard``: the refusal of a sender who may not ask the speech-to-text
  (``speech.transcription_refusal``).  It is ``""`` for the owner of the machine, and
  ``officeAi`` is a command of the owner alone.  The bridge is asked as a guest without a key,
  and as one the owner shares a key with, in
  ``singularity/tests/core/test_model_access.py``.
* ``office_ai._start_transcription``: the thread of a sound that cannot start
  (``RuntimeError`` when the process is out of threads).  Only a process that is really out of
  threads takes it, and then the test's own threads would not start either.
* ``ai.js``, ``listen``: ``unread``, a page that is handed the microphone and cannot set up
  its reading (``new AudioContext()`` or the nodes of the context throw).  No configuration of
  Chromium makes that happen: the ``AudioContext`` of a headless Chromium without an audio
  output, with ``--disable-features=WebAudio`` or ``--disable-blink-features=AudioContext``
  is made and runs.  Only a page whose ``AudioContext`` a test replaced would take the line.
* ``ai.js``, ``listen``: the request to run an ``AudioContext`` that was made suspended
  (``context.resume()``, as the Baby TV's recorder has it).  Chromium lets a page that hears
  its microphone start one without a press, so the context of a page that was just given the
  microphone runs from the start there; the line is for a browser that makes it wait.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import functools
import io
import json
import math
import struct
import threading
import time
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Frame, Page, sync_playwright
from websockets.asyncio.client import ClientConnection

from kiss.server import office_ai, speech
from kiss.tests.agents.sorcar.local_model_server import ScriptedHandler, serve, text_body
from kiss.tests.server.pause import Pause, Pauses
from kiss.tests.server.test_explorer_scm_commands import (
    ExplorerHarness,
    _request,
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_office_ai import (
    ANSWERED,
    _files_kept,
    _nonce,
    _open_office,
    _raw_errors,
    _signed_in,
    _tell,
    _turn,
    _until,
    opens_the_office_tile,
)
from kiss.tests.webapp.test_office_tab import (
    BIN,
    login,  # noqa: F401  (fixture of ``office``)
    office_behind_relay,
)
from kiss.tests.webapp.test_remote_terminal_tab import _open_page

needs_office = pytest.mark.skipif(
    not BIN, reason="needs OFFICE_BIN_DIR: the kiss-relay and kiss-office binaries"
)

LIMITS = office_ai.LIMITS
HINDI, BENGALI, ENGLISH = "नमस्ते दुनिया", "আমার সোনার বাংলা", "and so on"
SCRIPT = [text_body(f"hi\n{HINDI}"), text_body(f"bn\n{BENGALI}"), text_body(f"en\n{ENGLISH}")]
"""What the scripted speech-to-text hears in the first sound, the second and every later one."""
DID_NOT_ANSWER = "The speech-to-text did not answer."
REFUSED = "refused"
"""The entry of ``Scribe.lines`` of a sound that the audio model refuses."""

DENIED = (
    "The browser did not let this page hear the microphone. Allow the microphone for this site."
)
NO_MICROPHONE = "No microphone was found. Connect one."
OLD = "This KISS Sorcar cannot write down speech for the office yet. Update KISS Sorcar."

CAPTIONS = "OfficeSlides.ed.parts.present.captions.state()"
TOASTS = "[...document.querySelectorAll('.toasts .toast')].map((one) => one.textContent)"
BOXES = """[...document.querySelectorAll('.sl-captions')].map((one) => {
  const box = one.querySelector('.sl-captions-box');
  const said = one.querySelector('p');
  const [all, words, line] = [one, box, said].map((node) => node.getBoundingClientRect());
  return { shown: !one.hidden, note: one.classList.contains('sl-captions-note'),
    text: one.textContent, lang: said.lang,
    letters: parseFloat(getComputedStyle(box).fontSize),
    box: [words.left - all.left, words.top - all.top, words.width, words.height].map(Math.round),
    cut: [words.top - line.top, line.bottom - words.bottom].map(Math.round),
    area: [all.width, all.height].map(Math.round) };
})"""
"""The captions on every screen of a window: whether the area shows, whether it holds a word to
the presenter instead of what was said, its text and the language of that, the size of its
letters, where the box of the words lies in the area (left, top, width, height), how much of
the words the box cuts off at their top and at their bottom, and how large the area is."""
BAR = ".sl-present > .sl-toolbar"
"""The bar of a show: it is there while the pointer moves, and all the time in the view of the
presenter."""
NOTES = """(() => {
  const part = (name) => document.querySelector(`.sl-film-${name}`);
  const [box, mic, line] = [part('notes-text'), part('voice'), part('notes-heard')];
  return {
    on: Boolean(OfficeSlides.ed.commands.get('tools.voice-notes').checked()),
    lit: mic.getAttribute('aria-pressed') === 'true', listening: line.checkVisibility(),
    held: box.contains(document.activeElement),
    lines: box.innerText.split(/\\n+/).filter(Boolean),
  };
})()"""
"""What the speaker notes say of a dictation: whether they are dictated (the check mark of the
command), whether their microphone is lit, whether the line under them says that the page
listens, whether the keyboard is in them, and their lines."""
STORED = "OfficeSlides.ed.deck.slides().map((one) => one.attrs.notes || '')"
ASKS_SEEN = """() => {
  window.asked = [];
  window.probed = 0;
  addEventListener('message', ({data}) => {
    if (data && data.kissVoiceProbe) probed = data.kissVoiceProbe;
    else if (data && data.kissOfficeAi === 1 && data.id) asked.push([data.type, data.id]);
  });
}"""
"""Keeps, in the Sorcar page, the type and the id of every request that the office's frame
posts to it from now on (``asked``), and the last probe it posted (``probed``); it changes
nothing of what the page does with them."""
ENDS_SEEN = """() => {
  window.ended = [];
  addEventListener('message', ({data}) => {
    if (data && data.kissOfficeAi === 1 && ['heard', 'error'].includes(data.type)) {
      ended.push([data.id, data.type, data.text || '']);
    }
  });
}"""
"""Keeps, in the office's frame, the id, the type and the words of every last event of a sound
that the Sorcar page posts to it from now on (``ended``).  ``ai.js`` listens first: what it
does at such an event (send the next sound that waits) is done once the event is kept."""


class Scribe(ScriptedHandler):
    """The scripted speech-to-text, which a test can take down and tell what to hear.

    The transcription asks two models of every sound (``dictation.transcribe_said``): the
    audio model for the words (``/chat/completions``, kept in ``requests``) and gpt-transcribe
    for whether it holds words at all (``/audio/transcriptions``).
    """

    down = threading.Event()
    """While set, the audio model refuses every sound: HTTP 422, and its answer quotes the
    sound, as that of a provider does that checks what it is sent."""
    noise = threading.Event()
    """While set, gpt-transcribe makes out no words in a sound, as in a cough."""
    lines: list[str | None] | None = None
    """What the audio model answers to the first sound, the second and so on, when a test says
    it itself: a sound waits until its entry is there and is not ``None``, and is refused where
    that is ``REFUSED``.  ``None`` (not a list): the answers are those of the script, the last
    of them again and again."""

    def _answer(self, body: bytes, status: int = 200) -> None:
        """Send *body* as the JSON of a request that went well, or failed with *status*."""
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _words(self, number: int) -> bytes | None:
        """The audio model's answer to the sound *number*, once the test lets it have one;
        ``None`` when the model refuses the sound."""
        script = type(self).script
        while not Scribe.down.is_set():
            lines = Scribe.lines
            if lines is None:
                return script[min(number, len(script) - 1)]
            if number < len(lines) and (line := lines[number]) is not None:
                return None if line == REFUSED else text_body(line)
            time.sleep(0.02)
        return None

    def do_POST(self) -> None:  # noqa: N802
        """Answer one of the two models' requests for a sound."""
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path.endswith("/audio/transcriptions"):
            words: dict[str, Any] = {"text": "", "languages": []}
            if not Scribe.noise.is_set():
                words = {"text": "शब्द", "languages": [{"code": "hi"}]}
            self._answer(json.dumps(words).encode())
            return
        if not self.path.endswith("/chat/completions"):
            self.send_error(404)
            return
        cls = type(self)
        with cls.lock:
            cls.requests.append(json.loads(raw))
            number = len(cls.requests) - 1
        body = self._words(number)
        if body is None:
            wrong = {"type": "value_error", "msg": "The audio could not be read."}
            quoted = {"detail": [{**wrong, "input": _sent(cls.requests[number])[1]}]}
            self._answer(json.dumps(quoted).encode(), 422)
        else:
            self._answer(body)


@pytest.fixture
def scribe(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict[str, Any]]]:
    """Serve the scripted speech-to-text as the transcription model; yield what it is sent."""
    Scribe.down.clear()
    Scribe.noise.clear()
    Scribe.lines = None
    with serve(SCRIPT, Scribe) as (url, received):
        monkeypatch.setenv("OPENAI_BASE_URL", url)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-kiss-office-voice-test")
        monkeypatch.setenv("KISS_VOICE_AUDIO_TIMEOUT", "40")
        yield received
        Scribe.lines = None  # the sounds that still wait are answered: their threads end


def _buzz(seconds: float, rate: int) -> list[int]:
    """A buzz like a voice as 16-bit samples: the harmonics of 130 Hz, louder and softer
    five times a second, as syllables are."""
    samples = []
    for at in range(int(seconds * rate)):
        t = at / rate
        tone = sum(math.sin(2 * math.pi * 130 * k * t) / k for k in range(1, 21))
        samples.append(int(6000 * tone * (0.6 + 0.4 * math.sin(2 * math.pi * 5 * t))))
    return samples


def _pcm(samples: list[int]) -> bytes:
    """*samples* as signed 16-bit little-endian PCM."""
    return struct.pack(f"<{len(samples)}h", *samples)


SPOKEN = _pcm(_buzz(1.0, speech.SAMPLE_RATE))
"""A second of speech as the page sends it: 16 kHz mono signed 16-bit PCM."""


@pytest.fixture(scope="module")
def microphone(tmp_path_factory: pytest.TempPathFactory) -> str:
    """The sound file that Chromium plays as its microphone, again and again: half a second of
    the buzz, then 1.1 seconds of silence."""
    path = tmp_path_factory.mktemp("voice") / "microphone.wav"
    with wave.open(str(path), "wb") as sound:
        sound.setnchannels(1)
        sound.setsampwidth(2)
        sound.setframerate(48000)
        sound.writeframes(_pcm(_buzz(0.5, 48000)) + bytes(2 * int(1.1 * 48000)))
    return str(path)


GIVEN = ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"]
"""The flags of a Chromium that hands its test microphone over without a question."""


@pytest.fixture(scope="module")
def browser(microphone: str) -> Iterator[Any]:
    """One headless Chromium for the module, which gives its microphone without a question."""
    flags = [
        "--ignore-certificate-errors",
        *GIVEN,
        f"--use-file-for-fake-audio-capture={microphone}",
    ]
    with sync_playwright() as playwright:
        chromium = playwright.chromium.launch(headless=True, args=flags)
        yield chromium
        chromium.close()


@pytest.fixture
def office(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, login: Path) -> Iterator[str]:
    """A real office behind a real relay whose pages may hear the microphone; its URL."""
    with office_behind_relay(tmp_path, monkeypatch, login, "--capture") as url:
        yield url


def _transcribe(sound_id: str, audio: object, bridge: str = "tab-1") -> str:
    """An ``officeAi`` command that asks for *audio* to be written down, as the page sends it."""
    return json.dumps(
        {"type": "officeAi", "op": "transcribe", "bridge": bridge, "id": sound_id, "audio": audio}
    )


async def _answers(page: ClientConnection, count: int) -> list[dict[str, Any]]:
    """The next *count* events of the bridge that *page* hears, without the time of each."""
    heard: list[dict[str, Any]] = []
    while len(heard) < count:
        event = json.loads(await asyncio.wait_for(page.recv(), 60))
        if event.pop("ts", None) and event.get("type") == "officeAiReply":
            heard.append(event)
    return heard


async def _asked(ws_url: str, sounds: dict[str, object]) -> dict[str, dict[str, Any]]:
    """Ask the daemon to write down each of *sounds*, one after the other; its answer to each,
    by the id of the sound."""
    async with contextlib.AsyncExitStack() as stack:
        page = await _signed_in(stack, ws_url)
        answers = {}
        for sound_id, audio in sounds.items():
            await page.send(_transcribe(sound_id, audio))
            (answers[sound_id],) = await _answers(page, 1)
        return answers


def _sounds_running() -> int:
    """How many sounds the daemon is having written down now: each has a thread of this name."""
    return sum(thread.name == "office-ai-transcribe" for thread in threading.enumerate())


def _sent(request: dict[str, Any]) -> tuple[str, str]:
    """What the speech-to-text was asked to do with the sound of *request*, and that sound as
    it was sent: the base64 text of a WAV file."""
    sound, words = next(m for m in request["messages"] if m["role"] == "user")["content"]
    assert sound["type"] == "input_audio" and sound["input_audio"]["format"] == "wav"
    return words["text"], sound["input_audio"]["data"]


def _heard_audio(request: dict[str, Any]) -> tuple[str, wave.Wave_read]:
    """What the speech-to-text was asked to do with the sound of *request*, and that sound."""
    asked, sound = _sent(request)
    return asked, wave.open(io.BytesIO(base64.b64decode(sound)))


def test_the_daemon_writes_down_a_sound_in_the_language_it_was_said_in(
    harness: ExplorerHarness, scribe: list[dict[str, Any]], caplog: pytest.LogCaptureFixture
) -> None:
    """A sound comes back as its words in their own language and script, with the tag of the
    language; silence comes back as no words without a question to the model, and so does a
    noise that holds none; a model that refuses the sound is told as ``unavailable``.  Nothing
    of a sound is logged or kept, where the answer of the model quotes it either: the log has
    the kind of the failure alone."""
    spoken = base64.b64encode(SPOKEN).decode()
    silence = base64.b64encode(bytes(2 * speech.SAMPLE_RATE)).decode()
    answers = harness.run(
        _asked(harness.ws_url, {"hindi": spoken, "bengali": spoken, "silence": silence})
    )
    reply = {"type": "officeAiReply", "bridge": "tab-1", "event": "heard"}
    assert answers == {
        "hindi": {**reply, "id": "hindi", "text": HINDI, "language": "hi"},
        "bengali": {**reply, "id": "bengali", "text": BENGALI, "language": "bn"},
        "silence": {**reply, "id": "silence", "text": "", "language": ""},
    }
    assert len(scribe) == 2  # silence holds no words: the model is not asked
    asked, sound = _heard_audio(scribe[0])
    # As every voice input: the words as they are said, never translated.
    assert asked.startswith(speech.TRANSCRIPTION_USER_PROMPT) and "Never translate" in asked
    assert (sound.getframerate(), sound.getnchannels(), sound.getsampwidth()) == (16000, 1, 2)
    assert sound.readframes(sound.getnframes()).startswith(SPOKEN)
    Scribe.noise.set()
    answers = harness.run(_asked(harness.ws_url, {"cough": spoken}))
    assert answers["cough"] == {**reply, "id": "cough", "text": "", "language": ""}
    Scribe.down.set()
    with caplog.at_level("WARNING", logger="kiss.server.office_ai"):
        answers = harness.run(_asked(harness.ws_url, {"down": spoken}))
    assert answers["down"]["error"] == {"code": "unavailable", "message": DID_NOT_ANSWER}
    logged, quoted = caplog.text, _sent(scribe[-1])[1]
    assert "an utterance could not be written down (UnprocessableEntityError)" in logged
    kept = _files_kept(harness)
    for secret in (spoken[:200], quoted[:200], quoted[-200:], HINDI, BENGALI):
        assert secret not in logged and secret.encode() not in kept
    assert _sounds_running() == 0 and office_ai._hearing == []


def test_the_daemon_refuses_what_is_no_sound_within_the_limits(
    harness: ExplorerHarness, scribe: list[dict[str, Any]]
) -> None:
    """A sound is base64 text of 16-bit samples, thirty seconds of them at most: the daemon
    says so of anything else and asks no model."""
    assert LIMITS["audio_chars"] == 1_280_000  # base64 of 30 s at 16000 samples of 2 bytes
    sounds: dict[str, object] = {
        "long": "A" * (LIMITS["audio_chars"] + 4),
        "none": None,
        "number": 7,
        "list": ["AAAA"],
        "empty": "",
        "text": "this is no base64",
        "padding": "AAA",
        "odd": base64.b64encode(b"abc").decode(),
    }
    answers = harness.run(_asked(harness.ws_url, sounds))
    codes = {name: answer["error"]["code"] for name, answer in answers.items()}
    assert codes.pop("long") == "too_large" and set(codes.values()) == {"bad_request"}
    assert "16-bit" in answers["odd"]["error"]["message"]
    # A sound without an id has no answer of its own to be told with.
    nameless = harness.run(_asked(harness.ws_url, {"": base64.b64encode(SPOKEN).decode()}))
    assert nameless[""]["error"] == {"code": "bad_request", "message": "Unknown request."}
    assert scribe == [] and _sounds_running() == 0 and office_ai._hearing == []


async def _crowd(ws_url: str, scribe: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Send more sounds at once than a tab may have written down, and than the daemon writes
    down in all, while the speech-to-text answers none; then let it answer.  What was heard,
    and last the answer to a sound that was sent when the others had theirs."""
    spoken = base64.b64encode(SPOKEN).decode()
    async with contextlib.AsyncExitStack() as stack:
        page = await _signed_in(stack, ws_url)
        for tab, sounds in (("tab-1", 9), ("tab-2", 8), ("tab-3", 8), ("tab-4", 8), ("tab-5", 1)):
            for number in range(sounds):
                await page.send(_transcribe(f"{tab}.{number}", spoken, bridge=tab))
        refused = await _answers(page, 2)
        try:
            deadline = time.monotonic() + 30
            while len(scribe) < 32:  # every sound that has a place is with the speech-to-text
                assert time.monotonic() < deadline, f"{len(scribe)} sounds were sent on"
                with contextlib.suppress(TimeoutError):  # recv() is safe to cancel
                    event = json.loads(await asyncio.wait_for(page.recv(), 0.05))
                    # A third refusal or an answer: fewer than 32 sounds can be waiting.
                    assert event.get("type") != "officeAiReply", event
        finally:
            Scribe.lines = None  # the sounds that wait are answered, whatever happened
        heard = await _answers(page, 32)
        await page.send(_transcribe("after", spoken))
        return refused + heard + await _answers(page, 1)


def test_the_daemon_writes_down_eight_sounds_of_a_tab_and_thirty_two_in_all(
    harness: ExplorerHarness, scribe: list[dict[str, Any]]
) -> None:
    """The sounds of one office tab that are written down at a time, and those of the daemon
    in all: one more is refused as ``busy``, and has a place again when the others are done."""
    Scribe.lines = []  # no sound is answered yet
    *crowd, after = harness.run(_crowd(harness.ws_url, scribe))
    busy = sorted(event["id"] for event in crowd if event["event"] == "error")
    assert busy == ["tab-1.8", "tab-5.0"]
    assert {event["error"]["code"] for event in crowd[:2]} == {"busy"}
    assert [event["event"] for event in crowd[2:]] == ["heard"] * 32
    assert after["event"] == "heard" and after["text"] == ENGLISH
    assert _sounds_running() == 0 and office_ai._hearing == []


def _new_deck(browser: Any, harness: ExplorerHarness, office: str) -> tuple[Any, Page, Frame]:
    """Open the Office tab and make a presentation in its Drive, as a user does.

    Returns the browser context, the Sorcar page and the office's frame, with the new
    presentation open in the editor.
    """
    context, page, framed = _open_office(browser, harness, office)
    try:
        _make_deck(page, framed)
    except BaseException:  # the caller gets no context to close
        context.close()
        raise
    return context, page, framed


def _make_deck(page: Page, framed: Frame) -> None:
    """Make a presentation in the Drive that the office's frame shows, as a user does, and
    wait until it is open in the editor; the pages keep the sounds asked and answered from
    then on (``ASKS_SEEN``, ``ENDS_SEEN``)."""
    framed.get_by_role("button", name="New", exact=True).click()
    framed.get_by_role("menuitem", name="New presentation", exact=True).click()
    named = framed.get_by_role("dialog", name="New presentation")
    named.get_by_role("textbox", name="Name").fill("Talk")
    page.keyboard.press("Enter")
    _until(
        framed,
        "Boolean(window.OfficeSlides && OfficeSlides.ed && OfficeSlides.ed.deck.slide("
        "OfficeSlides.ed.slideId) && document.querySelector('.sl-stage .ks-slide'))",
    )
    page.evaluate(ASKS_SEEN)
    framed.evaluate(ENDS_SEEN)


def _wait(framed: Frame | Page, script: str, want: Any, seconds: float = 30) -> None:
    """Wait until the JavaScript expression *script* gives *want* in the office's frame (or in
    a window that it opened); fail with what it gave last."""
    deadline = time.monotonic() + seconds
    while (got := framed.evaluate(script)) != want and time.monotonic() < deadline:
        time.sleep(0.05)
    assert got == want


def _say(words: str, language: str = "en") -> None:
    """The speech-to-text hears *words*, said in *language*, in the oldest sound that waits for
    its words, or in the next one that comes."""
    assert Scribe.lines is not None
    Scribe.lines.append(f"{language}\n{words}")


def _sounds(scribe: list[dict[str, Any]], count: int) -> None:
    """Wait until the speech-to-text was sent *count* sounds."""
    deadline = time.monotonic() + 30
    while len(scribe) < count:
        assert time.monotonic() < deadline, len(scribe)
        time.sleep(0.02)


def _asked_sounds(page: Page, framed: Frame) -> list[str]:
    """The ids of every sound that the office's frame has sent the Sorcar page so far.

    The frame posts a probe after what it sent before this call; the page gets the posts of
    one window in the order they were made, so once it has the probe it has every sound."""
    probe = page.evaluate("window.probed") + 1
    framed.evaluate("(probe) => parent.postMessage({kissVoiceProbe: probe}, '*')", probe)
    _wait(page, "window.probed", probe)
    return [sound for kind, sound in page.evaluate("window.asked") if kind == "transcribe"]


def _told(page: Page, framed: Frame, scribe: list[dict[str, Any]], words: str = "") -> None:
    """Every sound that waits for its words gets *words* (none by default), also one that
    comes meanwhile, and the office's frame has had the last event of every sound it sent when
    this returns.  For a page that listens no more."""
    deadline = time.monotonic() + 30
    while True:
        assert Scribe.lines is not None
        Scribe.lines.extend([f"en\n{words}"] * (len(scribe) - len(Scribe.lines)))
        # Read first: a sound that the end of another lets the frame send is sent before the
        # frame notes that end, so it is among the sounds asked after this.
        ended = {sound for sound, _kind, _text in framed.evaluate("window.ended")}
        asked = _asked_sounds(page, framed)
        if set(asked) <= ended:
            return
        assert time.monotonic() < deadline, (asked, ended)
        time.sleep(0.05)


def _heard(framed: Frame, words: str) -> None:
    """Wait until the office's frame has been told that a sound holds *words*, and has run
    what it does with them (a browser turn later)."""
    said = (
        "window.ended.some(([, kind, text]) => kind === 'heard' && text === "
        f"{json.dumps(words)})"
    )
    _wait(framed, said, True)
    _turn(framed)


def _sound_is(sound: str, frame_locals: dict[str, Any]) -> bool:
    """Whether ``_run_transcription`` writes down the sound *sound* of its page: a *matching*
    of ``Pause``, bound with ``partial``."""
    return bool(frame_locals["reply"].args[3] == sound)


def _sound_held(sound: str) -> Pause:
    """The daemon's thread of the sound *sound*, held before it asks the speech-to-text."""
    return Pause(office_ai._run_transcription.__code__, functools.partial(_sound_is, sound))


def _sounds_gated(
    after: int, gate: threading.Event, late: list[str], frame_locals: dict[str, Any]
) -> bool:
    """Hold each thread of ``_run_transcription`` that writes down a sound numbered after
    *after* until *gate* is set, for 60 s at most (*late* gets the sounds held that long): a
    *matching* of ``Pause``, bound with ``partial``, that never pauses."""
    sound = frame_locals["reply"].args[3]
    if int(sound) > after and not gate.wait(60):
        late.append(sound)
    return False


def _refuse_second(framed: Frame) -> int:
    """Of the two sounds that wait for their words the speech-to-text refuses the second, and
    the office's page has been told so when this returns.  The number of the first, which
    waits on."""
    assert Scribe.lines is not None
    framed.evaluate(
        "window.refused = 0; void addEventListener('message', ({data}) => {"
        " if (data && data.error) window.refused += 1; })"
    )
    Scribe.lines += [None, REFUSED]
    _wait(framed, "window.refused", 1)
    return len(Scribe.lines) - 2


def _notes(framed: Frame, *names: str) -> list[Any]:
    """The entries *names* of what the speaker notes say of a dictation (see ``NOTES``)."""
    said = framed.evaluate(NOTES)
    return [said[name] for name in names]


@opens_the_office_tile
def test_what_is_no_sound_is_refused_by_each_page(
    browser: Any, harness: ExplorerHarness, office: str, scribe: list[dict[str, Any]]
) -> None:
    """The kind and the size of a sound, at the office's page and at the Sorcar page: neither
    sends on what the daemon would refuse, and a sound that is one comes back as its words."""
    context, page, framed = _open_office(browser, harness, office)
    try:
        refused = framed.evaluate(
            """Promise.all([5, 'A'.repeat(Office.ai.limits.audio_chars + 4)].map((sound) =>
          Office.ai.transcribe(sound).catch((error) => error.code)))"""
        )
        assert refused == ["bad_request", "too_large"]
        # A frame that does not ask through Office.ai: the Sorcar page looks at the sound
        # itself.  Neither of these could be put on the page's connection: a BigInt is no JSON,
        # and the text is larger than a frame the daemon takes from a page (64 MiB).
        raw = _raw_errors(
            framed,
            _nonce(page),
            ["number", "long"],
            """(ask) => {
          ask({type: 'transcribe', id: 'number', audio: 5n});
          ask({type: 'transcribe', id: 'long', audio: 'A'.repeat(70 << 20)});
        }""",
        )
        assert raw == [["number", "bad_request"], ["long", "too_large"]] and scribe == []
        spoken = base64.b64encode(SPOKEN).decode()
        heard = framed.evaluate("(sound) => Office.ai.transcribe(sound)", spoken)
        assert heard == {"text": HINDI, "language": "hi"}
        assert (
            page.evaluate("document.getElementById('kiss-server-loading').style.display") == "none"
        )
    finally:
        context.close()


@opens_the_office_tile
def test_a_show_is_captioned_with_what_is_said(
    browser: Any, harness: ExplorerHarness, office: str, scribe: list[dict[str, Any]]
) -> None:
    """Ctrl+Shift+C in a show has the page hear its microphone.  Every utterance is written
    down by the speech-to-text of Sorcar and stands on the slide a moment after its pause,
    behind what was said before and in the language it was said in; the words keep the order
    they were said in, whichever is written down first.  Their box stands above the bar of the
    show while the pointer moves, and near the edge of the slide once the bar is gone.  They go
    when nothing follows them, and of a long speech the end stands there, two lines of it.
    Captions that are on wait for the next show while none runs, and the switch of the menu
    says what they are, as the one of the show's bar does.  The window of the audience has the
    words and never what the presenter is told meanwhile.  Switched off in a show, the words
    are gone at once.  A speech-to-text that refuses an utterance ends the captions with a
    sentence, when the words of what was said before that utterance have stood there, and the
    microphone is given back.  The captions go on when the window of the audience closes."""
    context, page, framed = _new_deck(browser, harness, office)
    try:
        ready = "[Office.ai.available, Office.limits.capture, Office.ai.limits.audio_chars]"
        assert framed.evaluate(ready) == [True, True, LIMITS["audio_chars"]]
        framed.evaluate(  # (void: Playwright would call the function that ``on`` returns)
            "window.seen = []; "
            "void OfficeSlides.ed.on('captions', (now) => window.seen.push(now.text))"
        )
        # The ids of the frame's requests count up: the utterances of the show are the three
        # after the list of the models.
        framed.evaluate(ANSWERED.format(promise="Office.ai.models().then(() => true)"))
        ((kind, last),) = page.evaluate("window.asked.slice(-1)")
        first, second = (str(int(last) + step) for step in (1, 2))
        assert kind == "models"
        # The daemon holds the first utterance before it is written down, and every one after
        # the second (the microphone goes on): the second is the first that the speech-to-text
        # hears, the first the second, and the later ones wait until the first had its words.
        Scribe.lines = [f"bn\n{BENGALI}"]
        held = _sound_held(first)
        gate, late = threading.Event(), list[str]()
        later = functools.partial(_sounds_gated, int(second), gate, late)
        code = office_ai._run_transcription.__code__
        with Pauses(held, Pause(code, later)), contextlib.ExitStack() as gates:
            gates.callback(gate.set)  # the later utterances go on, whatever happens
            page.keyboard.press("F5")
            _until(framed, "Boolean(document.querySelector('.sl-present'))")
            page.keyboard.press("Control+Shift+C")
            _wait(framed, f"{CAPTIONS}.status", "Listening…")
            (one,) = framed.evaluate(BOXES)
            assert [one[name] for name in ("shown", "note", "text", "lang")] == [
                True,
                True,
                "Listening…",
                "en",
            ]
            # The switch of the show's bar is lit.  The box stands above the bar while the
            # pointer moves, and near the edge of the slide once the bar is gone.
            switch = framed.locator(BAR).get_by_role("button", name="Captions", exact=True)
            page.mouse.move(700, 300)
            page.mouse.move(710, 310)
            foot, bar = framed.evaluate(
                "[document.querySelector('.sl-captions-box').getBoundingClientRect().bottom,"
                f" document.querySelector('{BAR}').getBoundingClientRect().top]"
            )
            assert switch.get_attribute("aria-pressed") == "true" and foot <= bar
            _wait(framed, "Boolean(document.querySelector('.sl-present-awake'))", False)
            (one,) = framed.evaluate(BOXES)
            (_, top, _, tall), (_, high) = one["box"], one["area"]
            assert abs(top + tall - 0.94 * high) <= 2
            # The words of the second utterance reach the page first: they wait for the first.
            assert held.paused.wait(30)
            _wait(framed, f"window.ended.some(([sound]) => sound === '{second}')", True)
            _turn(framed)
            assert set(framed.evaluate("window.seen")) <= {""}
            Scribe.lines.append(f"hi\n{HINDI}")
            held.release()
            _sounds(scribe, 2)  # the first utterance is heard before the later ones
            gate.set()
        assert not held.expired and late == []
        both = f"{HINDI} {BENGALI}"
        _wait(framed, f"{CAPTIONS}.text", both)
        assert framed.evaluate("[...new Set(window.seen)]") == ["", HINDI, both]
        assert framed.evaluate(f"{CAPTIONS}.lang") == "bn"
        (one,) = framed.evaluate(BOXES)
        assert [one[name] for name in ("shown", "note", "text", "lang")] == [
            True,
            False,
            both,
            "bn",
        ]
        (left, _, width, _), (wide, high) = one["box"], one["area"]
        assert abs(left + width / 2 - wide / 2) <= 1 and width <= 0.82 * wide + 1  # in the middle
        _, sound = _heard_audio(scribe[0])
        assert (sound.getframerate(), sound.getnchannels(), sound.getsampwidth()) == (16000, 1, 2)
        assert 0.9 <= sound.getnframes() / 16000 <= 1.9  # half a second of buzz and its pause
        letters = {}
        # The settings of the captions, as the menu beside their button chooses them.
        rows = "OfficeSlides.ed.parts.present.captions.items()"
        for size, label in (("small", "Small"), ("large", "Large"), ("huge", "Extra large")):
            framed.evaluate(f"{rows}[0].sub().find((one) => one.name === '{label}').run()")
            letters[size] = framed.evaluate(BOXES)[0]["letters"]
        assert letters["small"] < letters["large"] < letters["huge"]
        framed.evaluate(f"{rows}[1].sub().find((one) => one.name === 'Top').run()")
        (one,) = framed.evaluate(BOXES)
        assert abs(one["box"][1] - 0.06 * high) <= 2
        # The show ends: nothing is heard.  The next one, with the window of the audience, is
        # heard again, and what was said and not written down in the first show is given up.
        page.keyboard.press("Escape")
        _until(framed, "!document.querySelector('.sl-present')")
        rests = {"size": "huge", "place": "top", "lang": "", "status": "", "text": ""}
        assert framed.evaluate(CAPTIONS) == {"on": True, **rests}
        _told(page, framed, scribe, "said in the first show")
        # The switch of the menu, while no show runs: off, and on again for the next show.
        row = framed.get_by_role("menuitemcheckbox", name="Captions")
        for checked in ("true", "false"):
            framed.get_by_label("Ways to present").click()
            assert row.get_attribute("aria-checked") == checked
            row.click()
            assert framed.evaluate(CAPTIONS) == {"on": checked == "false", **rests}
        with page.expect_popup() as opened:
            framed.evaluate("OfficeSlides.ed.run('show.presenter')")
        hall = opened.value
        _wait(framed, f"{CAPTIONS}.status", "Listening…")
        _wait(hall, "document.querySelectorAll('.sl-captions-far > .sl-captions').length", 1)
        (far,) = hall.evaluate(BOXES)
        assert [far["shown"], far["text"]] == [False, ""]  # no word to the presenter there
        # Of a long speech the end stands on every screen, from a whole word on: in the window
        # of the audience its last two lines, four fifths of the window wide.
        long = " ".join(f"word{number}" for number in range(80))
        _say(long)
        _wait(framed, f"{CAPTIONS}.text.endsWith('word79')", True)
        text = framed.evaluate(f"{CAPTIONS}.text")
        assert 380 < len(text) <= 400 and long.endswith(f" {text}")
        _wait(hall, f"{BOXES}[0].text", text)
        (one,), (far,) = framed.evaluate(BOXES), hall.evaluate(BOXES)
        assert [one["text"], far["shown"], far["note"], far["lang"]] == [text, True, False, "en"]
        (_, _, width, tall), (wide, _) = far["box"], far["area"]
        assert tall <= 3.1 * far["letters"] + 2 and abs(width - 0.82 * wide) <= 1
        assert far["cut"][0] > 0 >= far["cut"][1]  # what was said first is cut off, at the top
        # Silence: every screen is clear, and the presenter reads that the captions still listen.
        _wait(framed, f"{CAPTIONS}.text", "")
        _wait(hall, f"{BOXES}[0].shown", False)
        (one,) = framed.evaluate(BOXES)
        assert [one["shown"], one["note"], one["text"]] == [True, True, "Listening…"]
        # A press on the switch of the bar switches them off: the words are gone from every
        # screen at once, and what was said until then is not written any more.  The next
        # press of the keys listens again.
        _say("on every screen")
        _wait(framed, f"{CAPTIONS}.text", "on every screen")
        assert hall.evaluate(BOXES)[0]["text"] == "on every screen"
        switch.click()
        assert framed.evaluate(CAPTIONS) == {"on": False, **rests}
        assert switch.get_attribute("aria-pressed") == "false"
        assert [box["shown"] for box in framed.evaluate(BOXES) + hall.evaluate(BOXES)] == [
            False,
            False,
        ]
        _told(page, framed, scribe, "said before they went off")
        assert framed.evaluate(f"{CAPTIONS}.text") == ""
        page.keyboard.press("Control+Shift+C")
        _wait(framed, f"{CAPTIONS}.status", "Listening…")
        assert framed.evaluate(TOASTS) == [] and switch.get_attribute("aria-pressed") == "true"
        # The speech-to-text refuses an utterance before it has written down the one that was
        # said before it.  The refusal waits for its turn: the words of the first stand there,
        # and then the captions are off, with a sentence.
        _sounds(scribe, len(Scribe.lines) + 2)
        waits = _refuse_second(framed)
        assert framed.evaluate(f"[{CAPTIONS}.status, {TOASTS}.length]") == ["Listening…", 0]
        framed.evaluate("window.seen = []")
        Scribe.lines[waits] = "en\nsaid before it"
        failed = f"{DID_NOT_ANSWER} Captions are off."
        _wait(framed, TOASTS, [failed])
        assert framed.evaluate("[...new Set(window.seen)]") == ["said before it", ""]
        assert framed.evaluate(f"{CAPTIONS}.on") is False
        assert [box["shown"] for box in framed.evaluate(BOXES) + hall.evaluate(BOXES)] == [
            False,
            False,
        ]
        _told(page, framed, scribe)
        heard = len(scribe)
        time.sleep(2.5)  # longer than an utterance and its pause: the microphone is given back
        assert len(scribe) == heard and framed.evaluate(TOASTS) == [failed]
        # Switched on again, they go on in this window when the one of the audience closes.
        page.keyboard.press("Control+Shift+C")
        _wait(framed, f"{CAPTIONS}.status", "Listening…")
        hall.close()
        _wait(framed, "Boolean(document.querySelector('.sl-present-console'))", False)
        _say("in this window")
        _wait(framed, f"{CAPTIONS}.text", "in this window")
        (one,) = framed.evaluate(BOXES)
        assert [one["shown"], one["note"], one["text"]] == [True, False, "in this window"]
    finally:
        context.close()


INPUTS = (
    "navigator.mediaDevices.enumerateDevices()"
    ".then((all) => all.filter((one) => one.kind === 'audioinput').length)"
)
"""How many microphones the browser of a page knows of."""
LISTENED = """new Promise((resolve) => {
  const told = [];
  const end = () => {
    listening.drop();
    resolve(told);
  };
  const onError = ({code, message}) => {
    told.push([code, message]);
    setTimeout(end, 300);
  };
  const listening = Office.ai.listen({
    onStart: () => told.push('start'), onText: () => told.push('text'), onError,
  });
  setTimeout(end, 30000);  // what was told, should the listening not fail
})"""
"""What ``Office.ai.listen`` tells a caller of the test's own, until a moment after it failed
(30 s at most); the listening is dropped then, whatever it was told."""


@opens_the_office_tile
@pytest.mark.parametrize(
    ("flags", "code", "why"),
    [
        (["--use-fake-device-for-media-stream"], "denied", DENIED),
        ([], "no_microphone", NO_MICROPHONE),
    ],
    ids=["denied", "none"],
)
def test_a_browser_that_gives_no_microphone_says_what_is_missing(
    browser: Any,
    harness: ExplorerHarness,
    office: str,
    scribe: list[dict[str, Any]],
    flags: list[str],
    code: str,
    why: str,
) -> None:
    """A browser in which nobody answers the question for the microphone, and one that has no
    microphone (a browser without Chromium's test microphone, on a machine that has none): the
    captions and the voice typing say in a sentence what is missing, once, and stay off, and
    nothing is sent to be written down."""
    other = browser.browser_type.launch(args=["--ignore-certificate-errors", *flags])
    try:
        _, page, framed = _new_deck(other, harness, office)
        if code == "no_microphone" and framed.evaluate(INPUTS):
            pytest.skip("this machine has a microphone: Chromium finds it without its test one")
        page.keyboard.press("F5")
        _until(framed, "Boolean(document.querySelector('.sl-present'))")
        page.keyboard.press("Control+Shift+C")
        _wait(framed, TOASTS, [f"{why} Captions are off."])
        assert framed.evaluate(CAPTIONS)["on"] is False
        assert [box["shown"] for box in framed.evaluate(BOXES)] == [False]
        page.keyboard.press("Escape")
        _until(framed, "!document.querySelector('.sl-present')")
        page.keyboard.press("Control+Shift+S")
        _wait(framed, TOASTS, [f"{why} Captions are off.", f"Voice typing has stopped. {why}"])
        assert _notes(framed, "on", "lit", "listening") == [False, False, False]
        # A caller hears of it once.
        assert framed.evaluate(LISTENED) == [[code, why]] and scribe == []
    finally:
        other.close()


@needs_office
def test_a_sorcar_from_before_the_bridge_took_sound_is_to_be_updated(
    browser: Any, harness: ExplorerHarness, office: str, scribe: list[dict[str, Any]]
) -> None:
    """An office that is newer than the KISS Sorcar that shows it.  Such a Sorcar answers the
    hello with limits that name no sound, and its page would drop a sound without an answer.
    The office sends it none and asks for no microphone: the bridge refuses at once, and the
    captions and the voice typing say that KISS Sorcar is to be updated, and stay off.

    That Sorcar is this test: it answers the hello of a frame that it adds to the page itself,
    as ``test_office_ai.py`` does for a frame the page did not make.  The frame is not allowed
    the microphone (it has no ``allow``), so a page that asked for one would say another
    sentence: that the browser did not let it hear.
    """
    context, page = _open_page(browser, harness)
    try:
        nonce = "ab" * 16
        link = _request(harness, {"type": "officeOpen", "theme": "dark"}, "officeLink")["url"]
        page.evaluate(
            """(src) => {
          const frame = Object.assign(document.createElement('iframe'), {name: 'told', src});
          frame.style.cssText =
            'position: fixed; inset: 0; width: 100%; height: 100%; z-index: 2147483647';
          document.body.appendChild(frame);
        }""",
            f"{link}&ai={nonce}",
        )
        online = page.frame_locator("iframe[name=told]").locator("body[data-status='online']")
        online.wait_for(timeout=30000)
        before = {name: bound for name, bound in LIMITS.items() if name != "audio_chars"}
        _tell(page, {"type": "ready", "limits": before, "nonce": nonce})
        framed = page.frame(name="told")
        assert framed.evaluate("Office.ai.ready.then(() => Office.ai.limits)") == before
        refused = framed.evaluate(
            """Promise.race([
          Office.ai.transcribe('AAAA').catch((error) => [error.code, error.message]),
          new Promise((resolve) => setTimeout(resolve, 5000, 'no answer')),
        ])"""
        )
        assert refused == ["unavailable", OLD]
        _make_deck(page, framed)
        page.keyboard.press("F5")
        _until(framed, "Boolean(document.querySelector('.sl-present'))")
        page.keyboard.press("Control+Shift+C")
        _wait(framed, TOASTS, [f"{OLD} Captions are off."])
        assert framed.evaluate(CAPTIONS)["on"] is False
        assert [box["shown"] for box in framed.evaluate(BOXES)] == [False]
        page.keyboard.press("Escape")
        _until(framed, "!document.querySelector('.sl-present')")
        page.keyboard.press("Control+Shift+S")
        _wait(framed, TOASTS, [f"{OLD} Captions are off.", f"Voice typing has stopped. {OLD}"])
        assert _notes(framed, "on", "lit", "listening") == [False, False, False]
        assert scribe == []
    finally:
        context.close()


@opens_the_office_tile
def test_the_speaker_notes_are_typed_by_voice(
    browser: Any, harness: ExplorerHarness, office: str, scribe: list[dict[str, Any]]
) -> None:
    """Ctrl+Shift+S, the microphone of the open notes and the row of the menu Tools have the
    page hear its microphone: the words of every utterance are typed into the notes where the
    caret is, with the spaces that words need, and are stored as typed words are.  The
    keyboard writes on meanwhile.  The dictation goes on while the keyboard is on the buttons
    of the notes, in a menu (whose row is checked then) or in the palette; it ends with a
    second press (what was said until then is still written), when the keyboard goes elsewhere
    or nowhere, when the notes are shut, with another slide (what was said and is not written
    yet is given up) and when the speech-to-text does not answer, which is said in words.  One
    that ends before the browser has handed the microphone over never listens.  An utterance
    of an ended dictation that the speech-to-text refuses is left out: nobody is told, the
    words of its other utterances are written, and the dictation that listens by then goes on."""
    context, page, framed = _new_deck(browser, harness, office)
    try:
        Scribe.lines = []  # the test says what is heard, sound by sound
        first = framed.evaluate("OfficeSlides.ed.slideId")
        framed.evaluate("OfficeSlides.ed.run('slide.new')")
        second = framed.evaluate("OfficeSlides.ed.slideId")
        framed.evaluate(f"OfficeSlides.ed.go('{first}')")
        assert first != second and _notes(framed, "on", "lit", "listening") == [False] * 3
        # Two presses at once: the dictation has ended when the browser hands the microphone
        # over, which is given back, and the page never says that it listens.
        framed.evaluate(
            """(async () => {
          for (const press of [1, 2]) OfficeSlides.ed.run('tools.voice-notes');
          await null;  // the notes have asked for the microphone: this question is behind theirs
          // Given back whenever it comes; waited for 10 s at most.
          const own = navigator.mediaDevices.getUserMedia({audio: true});
          own.then((stream) => { for (const track of stream.getTracks()) track.stop(); }, () => {});
          let timer = 0;
          const late = new Promise((_, fail) => {
            timer = setTimeout(() => fail(new Error('no microphone in 10 s')), 10000);
          });
          try {
            await Promise.race([own, late]);
          } finally {
            clearTimeout(timer);
          }
        })()"""
        )
        assert _notes(framed, "on", "lit", "listening") == [False] * 3
        page.keyboard.press("Control+Shift+S")  # the notes take the keyboard
        listens = {"on": True, "lit": True, "listening": True, "held": True}
        _wait(framed, NOTES, {**listens, "lines": []})
        _say("hello world")
        _wait(framed, f"{NOTES}.lines", ["hello world"])
        _say(" this is a test ")  # a space before what follows a word
        _wait(framed, f"{NOTES}.lines", ["hello world this is a test"])
        page.keyboard.press("Enter")
        _say("Second line")  # none at the start of a line
        _wait(framed, f"{NOTES}.lines.length", 2)
        page.keyboard.type(", typed")  # the keyboard writes on
        page.keyboard.press("Home")
        _say("At the start")  # and one before the word that follows
        lines = ["hello world this is a test", "At the start Second line, typed"]
        _wait(framed, NOTES, {**listens, "lines": lines})
        whole = "<p>hello world this is a test</p><p>At the start Second line, typed</p>"
        _wait(framed, f"{STORED}[0]", whole)  # stored as typed words are
        page.keyboard.press("End")
        page.keyboard.press("Tab")  # the keyboard on the microphone of the notes: it listens on,
        time.sleep(0.2)  # longer than the notes wait to ask where the keyboard rests
        assert _notes(framed, "on", "lit", "held") == [True, True, False]
        _say("and on")  # and words bring the keyboard back with them
        _wait(framed, f"{NOTES}.lines[1]", "At the start Second line, typed and on")
        assert _notes(framed, "on", "held") == [True, True]
        _sounds(scribe, len(Scribe.lines) + 2)  # two utterances wait to be written down
        page.keyboard.press("Tab")
        page.keyboard.press("Enter")  # a press on the microphone ends it,
        _wait(framed, f"{NOTES}.on", False)
        assert _notes(framed, "lit", "listening") == [False, False]
        mic = framed.locator(".sl-film-notes").get_by_role(
            "button", name="Voice type speaker notes"
        )
        mic.click()  # and the mouse starts the next one.
        _wait(framed, f"{NOTES}.listening", True)
        # What was said until the press is still written.  The speech-to-text refuses the second
        # of the two utterances before it has written down the first: nobody is told, the
        # dictation that listens now goes on, and the words of the first are written.
        waits = _refuse_second(framed)
        assert _notes(framed, "on", "lit", "listening") == [True, True, True]
        Scribe.lines[waits] = "en\none"
        _wait(framed, f"{NOTES}.lines[1]", "At the start Second line, typed and on one")
        assert _notes(framed, "on", "listening") == [True, True] and framed.evaluate(TOASTS) == []
        page.keyboard.press("Escape")  # the keyboard goes to the slide: nothing listens any more
        _wait(framed, f"{NOTES}.on", False)
        assert _notes(framed, "lit", "listening", "held") == [False, False, False]
        page.keyboard.press("Control+Shift+S")  # from the slide: the notes take the keyboard
        written = [lines[0], f"{lines[1]} and on one"]
        _wait(framed, NOTES, {**listens, "lines": written})
        framed.evaluate("document.activeElement.blur()")  # the keyboard goes nowhere: at once
        assert _notes(framed, "on", "lit", "listening") == [False, False, False]
        _told(page, framed, scribe)
        framed.evaluate("document.querySelector('.sl-app').focus()")
        page.keyboard.press("Control+Shift+S")
        _wait(framed, f"{NOTES}.listening", True)
        _sounds(scribe, len(Scribe.lines) + 1)
        framed.evaluate(f"OfficeSlides.ed.go('{second}')")  # another slide: it is over at once,
        assert _notes(framed, "on", "lit", "listening", "lines") == [False, False, False, []]
        _told(page, framed, scribe, "never written")  # and what was said is given up
        after = whole.replace("typed", "typed and on one")
        assert framed.evaluate(STORED) == [after, ""] and _notes(framed, "lines") == [[]]
        # So is what a dictation that the user ended had still to write: its words are not for
        # the notes of the slide that is shown when they come.
        page.keyboard.press("Control+Shift+S")
        _wait(framed, f"{NOTES}.listening", True)
        _sounds(scribe, len(Scribe.lines) + 1)
        page.keyboard.press("Control+Shift+S")
        framed.evaluate(f"OfficeSlides.ed.go('{first}')")
        _told(page, framed, scribe, "late")
        assert framed.evaluate(STORED) == [after, ""] and _notes(framed, "lines") == [written]
        framed.evaluate(f"OfficeSlides.ed.go('{second}')")
        # While an input method composes in the notes the words wait, and follow what it wrote.
        page.keyboard.press("Control+Shift+S")
        _wait(framed, f"{NOTES}.listening", True)
        ime = context.new_cdp_session(page)  # the office's frame is of the page's process
        composed = {"text": "にほん", "selectionStart": 3, "selectionEnd": 3}
        ime.send("Input.imeSetComposition", composed)
        _say("spoken")
        _heard(framed, "spoken")  # the words have come to the page, which holds them back
        assert "spoken" not in "".join(_notes(framed, "lines")[0])
        ime.send("Input.insertText", {"text": "日本"})
        _wait(framed, f"{NOTES}.lines.at(-1).endsWith('日本 spoken')", True)
        flag = framed.locator(".sl-film-notes").get_by_role(
            "button", name="Speaker notes", exact=True
        )
        flag.click()  # notes that are shut show no microphone: nothing listens unseen
        assert _notes(framed, "on", "lit") == [False, False]
        shown = "document.querySelector('.sl-film-voice').checkVisibility()"
        assert framed.evaluate(shown) is False
        _told(page, framed, scribe)
        # The row of the menu Tools, which an editor as narrow as the Office tab has behind the
        # button More: the notes open again for it and take the keyboard.  The dictation goes
        # on while the keyboard is in the palette: words that come then are typed nowhere.
        # The command of the palette ends it.
        framed.get_by_role("button", name="More", exact=True).click()
        framed.get_by_role("menuitem", name="Tools", exact=True).click()
        row = framed.get_by_role("menuitemcheckbox", name="Voice type speaker notes")
        assert row.get_attribute("aria-checked") == "false"
        row.click()
        _wait(framed, f"{NOTES}.listening", True)
        time.sleep(0.2)  # longer than the notes wait to ask where the keyboard rests
        assert _notes(framed, "on", "lit", "held") == [True, True, True]
        page.keyboard.press("Alt+/")
        field = framed.get_by_role("combobox", name="Commands")
        written = _notes(framed, "lines")[0]
        _say("left out")
        _heard(framed, "left out")  # the words have come to the page
        assert _notes(framed, "on", "lines") == [True, written] and field.input_value() == ""
        field.fill("voice type")
        page.keyboard.press("Enter")
        _wait(framed, f"{NOTES}.on", False)
        _told(page, framed, scribe)
        page.keyboard.press("Control+Shift+S")
        _wait(framed, f"{NOTES}.listening", True)
        framed.get_by_role("button", name="More", exact=True).click()
        framed.get_by_role("menuitem", name="Tools", exact=True).click()
        time.sleep(0.2)  # the menu has the keyboard and the page listens on: the row says so
        assert row.get_attribute("aria-checked") == "true"
        assert _notes(framed, "on", "listening", "held") == [True, True, False]
        Scribe.down.set()  # the speech-to-text does not answer: the user is told
        _wait(framed, TOASTS, [f"Voice typing has stopped. {DID_NOT_ANSWER}"])
        assert _notes(framed, "on", "lit", "listening") == [False, False, False]
    finally:
        context.close()


SIZES = [(1440, 900), (1024, 700), (390, 800)]
"""The windows that the notes are looked at in: of a desk, of a laptop and of a phone."""
SIZED = """([wide, high]) => {
  document.querySelector('iframe.office-frame').style.cssText =
    `position: fixed; left: 0; top: 0; width: ${wide}px; height: ${high}px; z-index: 2147483647`;
}"""
"""Gives the office's frame the size of a window, over the Sorcar page: that page hides the
frame where its own window is as narrow as a phone's."""
PLACED = """(() => {
  const boxOf = (name) => {
    const box = document.querySelector(`.sl-film-${name}`).getBoundingClientRect();
    return [box.left, box.top, box.right, box.bottom].map(Math.round);
  };
  const [text, count, mic, heard] = ['notes-text', 'notes-meta', 'voice', 'notes-heard'].map(boxOf);
  return { text, count, mic, heard, page: [document.documentElement.scrollWidth, innerWidth] };
})()"""
"""Where the open notes have their words, their count, their microphone and the line that says
that the page listens (left, top, right, bottom), and how wide the page and its window are."""
SETTLED = """new Promise((done) => requestAnimationFrame(() => setTimeout(done))).then(() =>
  document.getAnimations().every((one) =>
    one.playState !== 'running' || one.effect.getComputedTiming().iterations === Infinity))"""
"""The page has drawn itself once more, and nothing of it is on its way any more: what moves
without an end (a spinner) aside."""
LIT = "getComputedStyle(document.querySelector('.sl-film-voice')).backgroundColor.includes('0.16')"
"""Whether the microphone of the notes is lit, as it is while the page listens."""


def _apart(a: list[int], b: list[int]) -> bool:
    """Whether the boxes *a* and *b* (left, top, right, bottom) share no point."""
    return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


@opens_the_office_tile
def test_plain_notes_are_typed_by_voice_in_a_window_of_any_size(
    browser: Any, harness: ExplorerHarness, office: str, scribe: list[dict[str, Any]]
) -> None:
    """An editor that has the notes without the part that writes rich text: its notes are plain
    lines.  What is said is typed into them as into rich notes, and stored as paragraphs.  The
    dictation ends when the keyboard goes from the microphone of the notes to the slide, and
    when the grid of the slides covers the notes, where there are none to write.  While the
    notes are dictated their words, their count and their buttons stand where they stood, in
    the window of a desk, of a laptop and of a phone: the line that says that the page listens
    lies on the foot of the words, as wide as they are, and the lit microphone stands clear of
    the words and of the count."""
    context, page, framed = _open_office(browser, harness, office)
    try:
        framed.evaluate("window.OfficeSlidesOnly = ['film']")
        _make_deck(page, framed)
        Scribe.lines = []
        page.keyboard.press("Control+Shift+S")
        listens = {"on": True, "lit": True, "listening": True, "held": True}
        _wait(framed, NOTES, {**listens, "lines": []})
        _say("hello world")
        _wait(framed, f"{NOTES}.lines", ["hello world"])
        page.keyboard.press("Enter")
        _say("Second line")  # no space at the start of a line,
        _wait(framed, f"{NOTES}.lines.length", 2)
        page.keyboard.press("Home")
        _say("At the start")  # and one before the word that follows
        _wait(framed, f"{NOTES}.lines", ["hello world", "At the start Second line"])
        _wait(framed, f"{STORED}[0]", "<p>hello world</p><p>At the start Second line</p>")
        page.keyboard.press("Tab")  # the keyboard on the microphone of the notes: it listens on,
        time.sleep(0.2)  # longer than the notes wait to ask where the keyboard rests
        assert _notes(framed, "on", "held") == [True, False]
        framed.evaluate("document.querySelector('.sl-app').focus()")  # and on the slide: no more
        _wait(framed, f"{NOTES}.on", False)
        _told(page, framed, scribe)
        page.set_viewport_size({"width": 1440, "height": 900})
        for wide, high in SIZES:
            page.evaluate(SIZED, [wide, high])
            _wait(framed, f"innerWidth === {wide} && {SETTLED}", True)
            before = framed.evaluate(PLACED)
            page.keyboard.press("Control+Shift+S")
            _wait(framed, f"{NOTES}.listening && {LIT}", True)
            got = framed.evaluate(PLACED)
            for name in ("text", "count", "mic", "page"):
                assert got[name] == before[name], (name, got, before)
            text, heard = got["text"], got["heard"]
            assert got["page"] == [wide, wide] and text[2] - text[0] >= 300, got
            assert [heard[0], heard[2], heard[3]] == [text[0], text[2], text[3]], got  # their foot
            assert 24 <= heard[3] - heard[1] <= 28, got  # one line
            pairs = [("mic", "text"), ("mic", "count"), ("text", "count")]
            assert all(_apart(got[a], got[b]) for a, b in pairs), got
            page.keyboard.press("Control+Shift+S")
            _wait(framed, f"{NOTES}.on", False)
            _told(page, framed, scribe)
        page.keyboard.press("Control+Shift+S")
        _wait(framed, f"{NOTES}.listening", True)
        framed.evaluate("OfficeSlides.ed.setMode('grid')")  # the grid covers the notes
        assert _notes(framed, "on", "lit", "listening") == [False, False, False]
        assert framed.evaluate("OfficeSlides.ed.enabled('tools.voice-notes')") is False
        assert framed.evaluate(TOASTS) == []
    finally:
        context.close()
