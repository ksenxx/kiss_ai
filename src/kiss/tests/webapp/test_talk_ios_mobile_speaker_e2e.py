# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Real speaker→microphone e2e test: ``talk`` audio on an iPhone webapp.

Guards the CURRENT ``talk``-tool sound contract on iOS: the robotic
Web Speech (``speechSynthesis``) fallback has been removed from the
page for good.  A ``talk`` event now sounds in exactly one way —
the GPT-synthesized clip it carries (``ev.audioB64``) is played
through an ``Audio`` element (``new window.Audio(dataURL).play()``)
on the mobile page.  When the event carries no playable audio, or the
browser blocks playback (iOS autoplay policy rejecting ``play()``
outside user activation), the utterance degrades to SILENCE and the
talk queue advances — ``speechSynthesis.speak()`` must NEVER be
called, with or without a user gesture.  The old gesture-unlock
primer for Web Speech (the empty utterance spoken on the first tap)
is gone because nothing uses the speech engine anymore.

The test exercises the WHOLE pipeline with real audio hardware — no
mocks of production code, no synthetic buffers:

1. A REAL speech clip is synthesized with macOS ``say -o`` and
   base64-encoded exactly like speech_synthesis.py's GPT clip.
2. The REAL production page (``media/main.js`` — the exact same
   file the remote mobile webapp serves via ``chat.html``) runs in
   jsdom under a simplified model of iOS Safari's two media states:
   an ``Audio`` element whose ``play()`` either succeeds (autoplay
   allowed) or rejects with ``NotAllowedError`` (autoplay blocked),
   plus a spy ``speechSynthesis`` that records every call — the
   page must make none.  Production neither detects gestures nor
   retries a blocked ``play()`` — it attempts playback exactly once
   and degrades to silence — so the driver's tap flag only toggles
   which environment state the stub simulates.
3. The driver optionally simulates the user's tap on the mobile
   webapp and then delivers agent ``talk`` broadcasts — which, as in
   production, arrive over the WebSocket OUTSIDE any gesture.
4. The exact clip the Audio element played (its data URL payload) is
   rendered aloud through the device SPEAKERS with ``afplay``.
5. The device MICROPHONE records the playback and the recording is
   checked to contain that very clip: laid over the samples that were
   played, it agrees with them at one delay far better than at any
   other (``heard``).  How loud the recording is says nothing: after
   some minutes of a full test run the fans of the Mac are as loud at
   its own microphone as its speakers.

The suite skips itself when the acoustic loop is unavailable (no
input device, not macOS, jsdom missing, the output muted or its
volume at zero, the microphone withheld by macOS, or the calibration
playback inaudible to the microphone — headphones, etc.).
"""

from __future__ import annotations

import base64
import io
import json
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path

import numpy as np

from kiss.core.file_lock import lock_exclusive

PROJECT_ROOT = Path(__file__).resolve().parents[4]
WEBAPP_DIR = PROJECT_ROOT / "src" / "kiss" / "webapp"
JSDOM_PKG = WEBAPP_DIR / "node_modules" / "jsdom" / "package.json"

SAMPLE_RATE = 44100
# Held by the one process that uses the speakers and the microphone.  At a
# fixed place: the suite gives every pytest process a temp folder of its own.
AUDIO_LOCK = Path("/tmp/kiss-test-real-audio.lock")
# The least by which a clip stands out of a recording that has it (``heard``).
# On 2026-12-28 the talk clip stood out by 171 to 176 in a quiet room, and by
# 96 to 137 while the fans, after minutes of a full run's load, were louder
# at the microphone than the clip (0.02 to 0.03 against 0.014, where a quiet
# room has 0.0004).  A recording without the clip never reached 10: the
# room, the fans, another sentence in the same voice.
HEARD = 30.0

TALK_TEXT = (
    "Alright, I looked into it. "
    "The tests are green and the fix is ready!"
)

NODE_IOS_DRIVER = r"""
'use strict';
const fs = require('fs');
const path = require('path');
const {JSDOM} = require('jsdom');

const MEDIA = process.argv[2];
const scenario = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const {loadPageScripts} = require(path.join(MEDIA, '..', 'test', 'simplify2_harness'));

let html = fs.readFileSync(path.join(MEDIA, 'chat.html'), 'utf8');
html = html.replace(/\{\{MODEL_NAME\}\}/g, 'test-model');
html = html.replace('{{BODY_CLASS_ATTR}}', ' class="remote-chat"');
html = html.replace(/\{\{[A-Z_]+\}\}/g, '');
html = html.replace(/<script[^>]*>[\s\S]*?<\/script>/g, '');

const dom = new JSDOM(html, {
  runScripts: 'dangerously',
  pretendToBeVisual: true,
  url: 'https://localhost/',
});
const win = dom.window;
win.Element.prototype.scrollIntoView = function () {};
win.Element.prototype.scrollTo = function () {};
win.HTMLElement.prototype.scrollTo = function () {};
win.requestAnimationFrame = function (cb) { cb(); return 0; };
win.acquireTransport = function () {
  let state;
  return {postMessage: () => {}, getState: () => state,
          setState: s => { state = s; }};
};

// --- speechSynthesis spy: the page must NEVER call it ---
// The robotic Web Speech fallback was removed from main.js; every
// method invocation and every SpeechSynthesisUtterance construction
// is recorded and must stay at zero, tap or no tap.
const speechSynthesisCalls = [];
let utterancesConstructed = 0;
win.SpeechSynthesisUtterance = function (t) {
  utterancesConstructed++;
  this.text = t;
  this.lang = '';
};
win.speechSynthesis = {
  speaking: false,
  paused: false,
  getVoices: () => { speechSynthesisCalls.push('getVoices'); return []; },
  addEventListener: () => { speechSynthesisCalls.push('addEventListener'); },
  cancel: () => { speechSynthesisCalls.push('cancel'); },
  resume: () => { speechSynthesisCalls.push('resume'); },
  pause: () => { speechSynthesisCalls.push('pause'); },
  speak: u => {
    speechSynthesisCalls.push('speak:' + (u && u.text));
  },
};

// --- iOS Safari Audio autoplay gate (simplified environment model) ---
// Models the two states of Apple's media policy
// (webkit.org/blog/6784): audio playback is either allowed or
// blocked — a blocked ``play()`` rejects with NotAllowedError.  The
// ``userGestureSeen`` flag only selects which state this stub
// simulates; the production page neither detects gestures nor
// retries — it attempts ``play()`` exactly once and degrades to
// silence when rejected.  Successful playback fires ``ended``
// asynchronously like a real clip so the talk queue advances.
let userGestureSeen = false;
const constructed = [];
const played = [];
const rejected = [];
function IOSAudio(src) {
  constructed.push(src);
  this.src = src;
  this.onended = null;
  this.onerror = null;
  this.onabort = null;
  const self = this;
  this.play = function () {
    if (!userGestureSeen) {
      rejected.push(src);
      return Promise.reject(new Error('NotAllowedError'));
    }
    played.push(src);
    return new Promise(resolve => {
      resolve();
      setTimeout(() => { if (self.onended) self.onended(); }, 0);
    });
  };
  this.pause = function () {};
}
win.Audio = IOSAudio;

// The scripts every page gets, from the one list the JS suites keep:
// main.js needs those before it (it wires the apps of the Apps panel,
// window.KissApps, when it starts), and a list of this driver's own
// went stale when the apps were added.
loadPageScripts(win);

// The user taps the mobile webapp (focusing the box / submitting
// their question) — the stub then simulates the autoplay-allowed
// state that user activation grants on iOS.
function gesture(type) {
  userGestureSeen = true;
  win.document.body.dispatchEvent(
      new win.Event(type, {bubbles: true, cancelable: true}));
}
if (scenario.tap) {
  gesture('touchend');
  gesture('click');
}

// The agent's ``talk`` broadcasts arrive over the WebSocket long
// after any tap — NOT inside any user-gesture handler.
const tabId = win._testApi.getActiveTabId();
for (const ev of scenario.events) {
  win.dispatchEvent(new win.MessageEvent('message', {data: Object.assign(
      {type: 'talk', emotion: '', tabId: tabId}, ev)}));
}

// Let the serialized talk queue drain (play() resolutions and the
// async 'ended' events are timer/microtask hops), then report.
setTimeout(() => {
  console.log(JSON.stringify({
    constructed: constructed,
    played: played,
    rejected: rejected,
    speechSynthesisCalls: speechSynthesisCalls,
    utterancesConstructed: utterancesConstructed,
  }));
}, 300);
"""


def synthesize_clip(text: str) -> str:
    """Synthesize *text* as a real speech clip and return its base64.

    Uses macOS ``say -o`` to produce a WAV file — a stand-in with
    identical plumbing to the GPT clip speech_synthesis.py attaches to
    live ``talk`` events as ``audioB64``.  Its samples come as fast as
    the microphone's, so a recording can be laid over them (``heard``).
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        clip = Path(tmpdir) / "clip.wav"
        subprocess.run(
            ["say", "-o", str(clip), f"--data-format=LEI16@{SAMPLE_RATE}", text],
            check=True,
            timeout=120,
        )
        return base64.b64encode(clip.read_bytes()).decode("ascii")


def ios_talk_pipeline(events: list[dict], tap: bool) -> dict:
    """Deliver *events* through the real page talk pipeline on "iOS".

    Executes the production ``media/main.js`` in jsdom via node under
    the iOS Audio autoplay gate and speechSynthesis spy, optionally
    simulating the user's tap first.  Each event dict is merged into a
    ``{"type": "talk"}`` broadcast (supply ``text``, ``talkId`` and
    optionally ``audioB64``/``audioMime``).  Returns
    ``{"constructed": [src...], "played": [src...],
    "rejected": [src...], "speechSynthesisCalls": [...],
    "utterancesConstructed": N}`` — which clips the Audio element
    played or had blocked, and whether Web Speech was ever touched.
    """
    node = shutil.which("node")
    if node is None:
        raise unittest.SkipTest("node binary not found on PATH")
    with tempfile.TemporaryDirectory() as tmpdir:
        driver = Path(tmpdir) / "driver.js"
        driver.write_text(NODE_IOS_DRIVER)
        scenario = Path(tmpdir) / "scenario.json"
        scenario.write_text(json.dumps({"tap": tap, "events": events}))
        proc = subprocess.run(
            [node, str(driver), str(WEBAPP_DIR / "media"), str(scenario)],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=WEBAPP_DIR,
            env={"PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
                 "NODE_PATH": str(WEBAPP_DIR / "node_modules")},
        )
    if proc.returncode != 0:
        raise AssertionError(
            f"iOS talk driver failed: {proc.stderr}\n{proc.stdout}"
        )
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert isinstance(result, dict)
    return result


def play_data_url_aloud(data_url: str) -> None:
    """Play the audio *data_url* through the speakers via ``afplay``.

    Decodes the base64 payload — the exact bytes the page's Audio
    element was given — and renders it on the default output device,
    reproducing what the iPhone's speaker plays.
    """
    b64 = data_url.split(";base64,", 1)[1]
    with tempfile.TemporaryDirectory() as tmpdir:
        clip = Path(tmpdir) / "clip.wav"
        clip.write_bytes(base64.b64decode(b64))
        subprocess.run(["afplay", str(clip)], check=True, timeout=120)


# What records, in a process of its own: CoreAudio has left the stop of a
# recording stream (``Pa_StopStream``) waiting for good, in native code
# that no timeout of the suite reaches, and the pytest process with it.
# It records from "recording" until its input ends, saves what it heard
# to the file it was given and says "saved" before it stops its stream.
# One that takes ``RECORDER_SECONDS`` over a step is killed (``_said``,
# ``record_while``).  The start waits like that while macOS has no answer
# to whether the program that started the tests may use the microphone
# (the suite run by the ``kiss-web`` daemon, 2026-12-25), and the class
# skips itself for it (``MicrophoneWithheldError``); nothing here makes
# CoreAudio wait over the other steps when asked to, so no test takes
# those branches.
_RECORDER = """
import sys

import numpy as np
import sounddevice as sd

chunks = []


def on_audio(indata, _frames, _time, _status):
    chunks.append(indata.copy())


with sd.InputStream(samplerate=int(sys.argv[2]), channels=1, callback=on_audio):
    print("recording", flush=True)
    sys.stdin.read()
    np.save(sys.argv[1], np.concatenate(chunks)[:, 0])
    print("saved", flush=True)
"""
# How long the recorder may take over each of its steps: to start
# recording, to save what it heard, and to stop.
RECORDER_SECONDS = 30.0


class MicrophoneWithheldError(AssertionError):
    """The recorder was killed for not having started in ``RECORDER_SECONDS``."""


def _said(recorder: subprocess.Popen[str]) -> str:
    """The next line *recorder* prints, "" from one that prints none in ``RECORDER_SECONDS``.

    That one is killed, and its output ends with it.
    """
    assert recorder.stdout is not None
    patience = threading.Timer(RECORDER_SECONDS, recorder.kill)
    patience.start()
    try:
        line: str = recorder.stdout.readline()
        return line
    finally:
        patience.cancel()


def record_while(action) -> np.ndarray:
    """Record the default microphone while *action*() runs.

    Returns the mono float32 recording, with ~0.4s of the room before
    the action and ~0.4s after it.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        saved = Path(tmpdir) / "recording.npy"
        with subprocess.Popen(
            [sys.executable, "-c", _RECORDER, str(saved), str(SAMPLE_RATE)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as recorder:
            assert recorder.stdin is not None
            try:
                started = _said(recorder)
                if not started and recorder.wait() == -signal.SIGKILL:
                    raise MicrophoneWithheldError(
                        f"the microphone did not start in {RECORDER_SECONDS:.0f} s"
                    )
                assert started == "recording\n", "the microphone did not start"
                time.sleep(0.4)
                action()
                time.sleep(0.4)
                recorder.stdin.close()
                assert _said(recorder) == "saved\n", "the recording was not saved"
                recording: np.ndarray = np.load(saved)
                return recording
            finally:
                recorder.stdin.close()
                try:
                    recorder.wait(timeout=RECORDER_SECONDS)
                except subprocess.TimeoutExpired:
                    recorder.kill()


def heard(recording: np.ndarray, data_url: str) -> float:
    """Return how far the clip *data_url* stands out of *recording*.

    The recording is laid over the clip's own samples at every delay.
    What comes back is how well the two agree at the best delay, in
    standard deviations of how they agree over all the delays: under
    10 in the recordings made without the clip, 96 to 176 in those
    made with it (``HEARD``).
    Every pitch between 1 and 8 kHz counts the same, however loud it
    is: a fan is loudest below, and at the Mac's own microphone it can
    be louder than the speakers.  A recording that is all zeros (a
    microphone turned off) agrees nowhere: 0.
    """
    with wave.open(io.BytesIO(base64.b64decode(data_url.split(";base64,", 1)[1]))) as clip:
        shape = (clip.getframerate(), clip.getnchannels(), clip.getsampwidth())
        assert shape == (SAMPLE_RATE, 1, 2), f"the clip is not as the microphone records: {shape}"
        played = np.frombuffer(clip.readframes(clip.getnframes()), dtype="<i2")
    size = len(recording) + len(played)
    both = np.fft.rfft(recording, size) * np.conj(np.fft.rfft(played, size))
    pitch = np.fft.rfftfreq(size, 1 / SAMPLE_RATE)
    both = np.where((pitch >= 1000) & (pitch <= 8000), both / np.maximum(np.abs(both), 1e-30), 0)
    agreement = np.fft.irfft(both, size)[: len(recording)]
    return float(np.abs(agreement).max() / max(agreement.std(), 1e-30))


class TestTalkIosMobileSpeakerE2E(unittest.TestCase):
    """The agent's ``talk`` clip must be audible on an iOS device."""

    clip_b64: str

    @classmethod
    def setUpClass(cls) -> None:
        """Calibrate the speaker→microphone loop or skip the suite."""
        if sys.platform != "darwin":
            raise unittest.SkipTest("macOS `say`/`afplay` required")
        if shutil.which("node") is None:
            raise unittest.SkipTest("node is not available on PATH")
        if not JSDOM_PKG.is_file():
            raise unittest.SkipTest(
                f"jsdom is not installed under {WEBAPP_DIR/'node_modules'}"
                " — run `npm install` there"
            )
        try:
            import sounddevice as sd

            sd.query_devices(kind="input")
        except Exception as exc:  # noqa: BLE001 - any device error
            raise unittest.SkipTest(f"no audio input device: {exc}")
        # Asked of the system, which can say why: with the output muted
        # the calibration below hears nothing either.
        volume = subprocess.run(
            ["osascript", "-e", "get volume settings"],
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout
        if "output muted:true" in volume or "output volume:0," in volume:
            raise unittest.SkipTest(
                f"the output is muted or its volume is zero ({volume.strip()})"
            )
        # One class at a time on this machine.  A parallel runner gives
        # the two tests of this class to two processes, each of which
        # calibrates: a second recorder heard the first's clip in its
        # own calibration, which then skipped, and one that opened and
        # closed its stream while the first recorded left the first's
        # stop waiting (``_RECORDER``) in one pair of eight.  The lock
        # goes with its process, however that ends; a holder that is
        # stopped or stuck fails the waiter after ten minutes, far
        # longer than a class run takes.
        lock = AUDIO_LOCK.open("w")
        cls.addClassCleanup(lock.close)
        try:
            lock_exclusive(lock, timeout=600)
        except TimeoutError:
            raise AssertionError(
                f"another test process held the real-audio lock {AUDIO_LOCK} for 10 minutes"
            ) from None
        calibration = "data:audio/wav;base64," + synthesize_clip("calibration check one two three")
        try:
            recording = record_while(lambda: play_data_url_aloud(calibration))
        except MicrophoneWithheldError as withheld:
            raise unittest.SkipTest(
                f"{withheld}: macOS holds it until somebody at the screen answers whether"
                " the program that started the tests may use the microphone"
                " (System Settings > Privacy & Security > Microphone)"
            ) from None
        # Twice what the tests ask of their clip: a loop that only just
        # hears the calibration is not one to judge another clip by.
        clearly = heard(recording, calibration)
        if clearly < 2 * HEARD:
            raise unittest.SkipTest(
                "speaker playback is inaudible to the microphone "
                f"(the calibration clip stands out of its recording by {clearly:.1f}, "
                f"{2 * HEARD:.0f} are asked) — speakers muted "
                "or headphones in use"
            )
        cls.clip_b64 = synthesize_clip(TALK_TEXT)

    def test_talk_after_user_tap_is_spoken_and_audible(self) -> None:
        """A talk clip on a tapped iPhone webapp must make real sound.

        The user taps the mobile webapp to ask their question; the
        agent's ``talk`` broadcasts then arrive over the WebSocket
        carrying the GPT-synthesized clip (``audioB64``).  The page
        must play exactly that clip through an Audio element — the
        speaker→microphone loop must record audible speech — while a
        talk event WITHOUT audio in between degrades to silence and
        the queue still advances to the next clip.  ``speechSynthesis``
        must never be touched: the robotic fallback is gone.
        """
        clip_url = "data:audio/wav;base64," + self.clip_b64
        result = ios_talk_pipeline(
            [
                {"text": TALK_TEXT, "talkId": "ios-e2e-talk-1",
                 "audioB64": self.clip_b64, "audioMime": "audio/wav"},
                {"text": "this event carries no audio",
                 "talkId": "ios-e2e-talk-2"},
                {"text": TALK_TEXT, "talkId": "ios-e2e-talk-3",
                 "audioB64": self.clip_b64, "audioMime": "audio/wav"},
            ],
            tap=True,
        )

        self.assertEqual(result["speechSynthesisCalls"], [])
        self.assertEqual(result["utterancesConstructed"], 0)

        self.assertEqual(result["constructed"], [clip_url, clip_url])
        self.assertEqual(result["played"], [clip_url, clip_url])
        self.assertEqual(result["rejected"], [])

        recording = record_while(
            lambda: play_data_url_aloud(result["played"][0])
        )
        self.assertGreater(
            heard(recording, result["played"][0]),
            HEARD,
            "the microphone heard no talk audio: the clip does not stand out of its recording",
        )

    def test_talk_without_any_user_gesture_stays_silent_on_ios(self) -> None:
        """Without ANY user gesture iOS blocks the clip — silence only.

        Apple's autoplay policy rejects ``Audio.play()`` on a page the
        user never touched.  The page must accept that rejection
        and degrade to SILENCE: no retry through ``speechSynthesis``
        (the robotic fallback is gone for good), no hang — the talk is
        simply skipped.
        """
        clip_url = "data:audio/wav;base64," + self.clip_b64
        result = ios_talk_pipeline(
            [
                {"text": TALK_TEXT, "talkId": "ios-e2e-talk-nogesture-1",
                 "audioB64": self.clip_b64, "audioMime": "audio/wav"},
            ],
            tap=False,
        )

        self.assertEqual(result["constructed"], [clip_url])
        self.assertEqual(result["rejected"], [clip_url])
        self.assertEqual(result["played"], [])

        self.assertEqual(result["speechSynthesisCalls"], [])
        self.assertEqual(result["utterancesConstructed"], 0)


if __name__ == "__main__":
    unittest.main()
