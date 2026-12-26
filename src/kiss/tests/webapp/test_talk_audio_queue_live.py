# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""In Chromium: the clips of ``talk`` events sound one after another, each to its end.

The agent's ``talk`` tool sends a clip with each event.  The page
(``main.js`` through ``test_history_failed_red_cross._open_history_page``)
plays them from a queue: a clip starts only when the one before it has
ended, in the order they were sent; an event without a clip is silent
and holds nobody up; a clip the browser cannot decode is passed over,
once, and the clips behind it still play in turn.

The page is a static copy that the test hands the events, not a
daemon's page, because no test daemon can send a clip, and every case
here needs two at least.  A clip comes only from the agent's ``talk``
tool (``sorcar_agent.py``), which gets it from
``synthesize_talk_audio`` (``kiss/core/speech_synthesis.py``).  That
asks the model ``gpt-audio-1.5`` with a ``model_config`` that names no
``base_url``, so ``_build_model`` (``kiss/core/models/model_info.py``)
builds the adapter of the vendor's own endpoint,
``https://api.openai.com/v1`` with ``OPENAI_API_KEY``, whatever model
the task runs on: a stand-in model server is never asked for a clip,
and a daemon without the key sends its ``talk`` events without one.
A chat opened from the list brings none either: the daemon passes a
``talk`` event on to the open pages and leaves it out of the events
it stores (``web_server.py``).

The clips are real: short tones of different pitch and length, encoded
here as WAV files, and bytes that are no audio at all.  Chromium decodes
and plays them, and what is read are the browser's own media events
with their times and positions: ``playing``, the ``pause`` Chromium
fires at a clip's last sample (the page moves on at it and drops the
player's source, so the ``ended`` that would follow is never seen) and
``error``.  The page's ``Audio`` is only wrapped to remember the
elements it makes, as in ``test_chat_sounds_live``; the elements are
Chromium's.

The failures a real browser cannot be made to produce here (an
``abort`` of the clip, a ``play()`` the autoplay policy refuses, a
browser without ``Audio``) stay in the jsdom suite
``src/kiss/webapp/test/talkAudioOverlap.test.js``.
"""

from __future__ import annotations

import base64
import io
import math
import struct
import wave
from typing import Any

from playwright.sync_api import Page

from kiss.tests.webapp.test_history_failed_red_cross import _open_history_page

_RATE = 8000

# Remember every element the page makes and each media event it fires:
# its name, when it fired, how far the clip had played and how many
# elements the page had made by then.  Registered before the page sets
# its own handlers, so each entry is written before the page reacts.
_REMEMBER_JS = """() => {
  const RealAudio = window.Audio;
  const spoken = window.speechSynthesis.speak.bind(window.speechSynthesis);
  window.__clips = [];
  window.__spoken = 0;
  window.speechSynthesis.speak = utterance => { window.__spoken++; spoken(utterance); };
  window.Audio = function Audio(src) {
    const element = new RealAudio(src);
    const clip = {src: src, events: []};
    for (const name of ['playing', 'pause', 'error']) {
      element.addEventListener(name, () => clip.events.push({
        name: name,
        at: performance.now(),
        position: element.currentTime,
        made: window.__clips.length,
      }));
    }
    window.__clips.push(clip);
    return element;
  };
}"""

_SETTLED_JS = """(count) => window.__clips.length === count && window.__clips.every(
  clip => clip.events.some(event => event.name === 'pause' || event.name === 'error'))"""


def _tone(hertz: int, seconds: float) -> str:
    """A WAV file of a *hertz* tone lasting *seconds*, as base64."""
    samples = b"".join(
        struct.pack("<h", int(6000 * math.sin(2 * math.pi * hertz * n / _RATE)))
        for n in range(int(_RATE * seconds))
    )
    clip = io.BytesIO()
    with wave.open(clip, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(_RATE)
        out.writeframes(samples)
    return base64.b64encode(clip.getvalue()).decode("ascii")


_LOW, _MID, _HIGH = _tone(330, 0.30), _tone(660, 0.40), _tone(990, 0.35)
_LENGTHS = {_LOW: 0.30, _MID: 0.40, _HIGH: 0.35}
_NO_AUDIO = base64.b64encode(b"these bytes are no audio clip at all").decode("ascii")


def _talk(talk_id: str, clip: str | None) -> dict[str, Any]:
    """The ``talk`` event *talk_id*, with *clip* as its WAV file when it has one."""
    event: dict[str, Any] = {
        "type": "talk", "language": "en-US", "text": f"says {talk_id}", "talkId": talk_id,
    }
    if clip is not None:
        event.update(audioB64=clip, audioMime="audio/wav")
    return event


def _play(page: Page, events: list[dict[str, Any]], clips: int) -> list[dict[str, Any]]:
    """Deliver *events* at once and return what the page's *clips* elements did.

    The first element is the only one made while the events arrive: the
    rest wait their turn.  Waits, at most 20 s, until every element has
    played out or failed.
    """
    page.evaluate(_REMEMBER_JS)
    made_at_once = page.evaluate(
        "(events) => { events.forEach(ev => window.__post(ev)); return window.__clips.length; }",
        events,
    )
    assert made_at_once == 1, f"{made_at_once} clips started at once"
    page.wait_for_function(_SETTLED_JS, arg=clips, timeout=20_000)
    assert page.evaluate("() => window.__spoken") == 0, "the page spoke with the browser's voice"
    played: list[dict[str, Any]] = page.evaluate("() => window.__clips")
    return played


def _assert_played_in_turn(
    played: list[dict[str, Any]], clips: list[str], ahead: int = 0,
) -> None:
    """*played* are *clips* in order, each heard to its end before the next started.

    *ahead* is the number of elements the page made before the first of them.
    """
    assert [clip["src"] for clip in played] == [f"data:audio/wav;base64,{c}" for c in clips]
    ended_at = 0.0
    for index, (clip, sent) in enumerate(zip(played, clips, strict=True)):
        started, ended = clip["events"][:2]
        assert [started["name"], ended["name"]] == ["playing", "pause"], clip["events"]
        assert abs(ended["position"] - _LENGTHS[sent]) < 0.05, f"clip {index} cut short: {ended}"
        made = ahead + index + 1
        assert started["made"] == ended["made"] == made, f"a clip started early: {clip}"
        assert started["at"] >= ended_at, f"clip {index} sounded over the clip before it"
        ended_at = ended["at"]


def test_clips_sound_one_after_another_in_the_order_sent(_browser) -> None:
    """Three clips sent at once play first to last, none before the one ahead has ended."""
    context, page = _open_history_page(_browser)
    try:
        events = [_talk("f1", _LOW), _talk("f2", _MID), _talk("f3", _HIGH)]
        _assert_played_in_turn(_play(page, events, 3), [_LOW, _MID, _HIGH])
    finally:
        context.close()


def test_an_event_without_a_clip_is_silent_and_holds_no_clip_up(_browser) -> None:
    """Events without a clip, ahead of and between two clips, make no player; both play."""
    context, page = _open_history_page(_browser)
    try:
        events = [_talk("s0", None), _talk("s1", _HIGH), _talk("s2", None), _talk("s3", _LOW)]
        _assert_played_in_turn(_play(page, events, 2), [_HIGH, _LOW])
    finally:
        context.close()


def test_a_clip_the_browser_cannot_decode_is_passed_over_once(_browser) -> None:
    """The broken clip fails with the browser's own error and rejected ``play()``; the two
    behind it still play in turn, so the failure moved the queue on only once."""
    context, page = _open_history_page(_browser)
    try:
        events = [_talk("e1", _NO_AUDIO), _talk("e2", _MID), _talk("e3", _LOW)]
        played = _play(page, events, 3)
        broken = played[0]
        assert broken["src"] == f"data:audio/wav;base64,{_NO_AUDIO}"
        assert broken["events"][0]["name"] == "error", broken
        assert {event["name"] for event in broken["events"]} == {"error"}, broken
        _assert_played_in_turn(played[1:], [_MID, _LOW], ahead=1)
    finally:
        context.close()
