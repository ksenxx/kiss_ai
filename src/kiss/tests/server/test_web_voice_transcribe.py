# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for remote-webapp voice transcription.

Bug being reproduced — the remote webapp recognized the "Hey Sorcar" wake
word but never transcribed the speech that followed.  The daemon's
local listener captures and transcribes post-wake speech on the
daemon's own microphone; in the browser nothing did: the page's
``voice.js`` only flashed the mic button on a wake, captured no audio,
and the server had no handler to transcribe it.  The fix makes the
page capture the utterance and ship it as ``{"type":
"voiceTranscribe", "audio": <base64 16kHz mono s16le PCM>}`` over the
WebSocket, and adds a server-side handler that transcribes the audio
with the same KISS transcription agent the local listener uses
(:func:`kiss.server.speech.transcribe_pcm`) and replies
with ``{"type": "voiceSpeech", "text": ..., "speaker": ...,
"language": ...}`` — ``language`` being the agent-reported tag of the
spoken language (``null`` when unknown).

These tests spin up the real :class:`RemoteAccessServer` on a free
port and talk to it over a real ``wss://`` connection — no mocks.
The transcription test uses ACTUAL VOICE: a sentence synthesized with
the macOS TTS engine (``say``) is sent as PCM and the real gpt-audio
API must return its text.  Before the fix, a ``voiceTranscribe``
message got no ``voiceSpeech`` reply at all (it fell through to the
generic client-command translator), so every test here timed out.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from typing import Any, cast
from unittest import IsolatedAsyncioTestCase

import pytest
from websockets.asyncio.client import ClientConnection, connect

import kiss.agents.sorcar.persistence as th
import kiss.core.user_config as vc
from kiss.server.speech import (
    VOICE_DEBUG_KEEP,
    save_voice_recording,
    update_voice_recording_info,
    voice_debug_dir,
)
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import _generate_self_signed_cert
from kiss.tests.server.conftest import (
    find_free_port,
    no_verify_ssl,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.test_dictation import _grown, _until, use_speech_api
from kiss.tests.server.test_voice_dual_check import _tone_pcm

HAVE_MAC_TTS = bool(shutil.which("say")) and bool(shutil.which("afconvert"))
HAVE_OPENAI_KEY = bool(os.environ.get("OPENAI_API_KEY"))


def _tts_pcm_base64(directory: Path, text: str) -> str:
    """Speak *text* with macOS TTS and return base64 16kHz s16le PCM.

    This is the exact payload the browser-mode voice.js posts after
    capturing the utterance that follows the wake word: the capture
    endpoints on ~2s of trailing silence and INCLUDES those silent
    blocks, so the same trailing silence is appended here (the server
    trims trailing silence before the transcription-agent call, so
    the padded payload also exercises that trimming).
    """
    pcm = _tts_pcm(directory, "speech", text)
    pcm += b"\x00" * (2 * 2 * 16000)
    return base64.b64encode(pcm).decode("ascii")


def _tts_pcm(directory: Path, name: str, text: str) -> bytes:
    """Return 16kHz mono s16le PCM of *text* spoken by macOS TTS."""
    aiff = directory / f"{name}.aiff"
    wav = directory / f"{name}.wav"
    subprocess.run(["say", text, "-o", str(aiff)], check=True)
    subprocess.run(
        ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1",
         str(aiff), str(wav)],
        check=True,
    )
    with wave.open(str(wav), "rb") as wf:
        return wf.readframes(wf.getnframes())


class WebVoiceTranscribeTest(IsolatedAsyncioTestCase):
    """A remote-web client's post-wake speech must be transcribed."""

    async def asyncSetUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-web-voice-")
        self.saved = redirect_persistence(self.tmpdir)
        self._orig_cfg_dir = vc.CONFIG_DIR
        self._orig_cfg_path = vc.CONFIG_PATH
        vc.CONFIG_DIR = Path(self.tmpdir) / "config"
        vc.CONFIG_PATH = vc.CONFIG_DIR / "config.json"

        certfile = Path(self.tmpdir) / "cert.pem"
        keyfile = Path(self.tmpdir) / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)

        self.port = find_free_port()
        self.url = f"wss://127.0.0.1:{self.port}/ws"
        self.ctx = no_verify_ssl()
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=self.port,
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
        )
        await self.server.start_async()
        self._sockets: list[ClientConnection] = []

    async def asyncTearDown(self) -> None:
        for ws in self._sockets:
            try:
                await ws.close()
            except Exception:
                pass
        await self.server.stop_async()
        th._close_thread_db()
        restore_persistence(self.saved)
        vc.CONFIG_DIR = self._orig_cfg_dir
        vc.CONFIG_PATH = self._orig_cfg_path
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    async def _connect_ok(self) -> ClientConnection:
        """Open + successfully authenticate one WSS connection."""
        ws = await connect(self.url, ssl=self.ctx, max_size=64 * 1024 * 1024)
        self._sockets.append(ws)
        await ws.send(json.dumps({"type": "auth", "password": ""}))
        resp = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
        self.assertEqual(resp["type"], "auth_ok")
        return ws

    async def _voice_speech_reply(
        self,
        ws: ClientConnection,
        audio_b64: str,
        timeout: float,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Send a ``voiceTranscribe`` and await its ``voiceSpeech`` reply.

        *extra* fields (e.g. ``wakePrefixed``/``wakeSamples``) are
        merged into the message.  Unrelated broadcast messages
        arriving on the same socket are skipped.  Fails the test when
        no reply arrives in *timeout* seconds — the reproduced bug:
        the server never answered.
        """
        message: dict[str, Any] = {
            "type": "voiceTranscribe", "audio": audio_b64,
        }
        message.update(extra or {})
        await ws.send(json.dumps(message))
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            remaining = deadline - loop.time()
            self.assertGreater(
                remaining, 0,
                "no voiceSpeech reply to voiceTranscribe (the reproduced "
                "bug: post-wake speech is never transcribed)",
            )
            raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
            msg = json.loads(raw)
            if isinstance(msg, dict) and msg.get("type") == "voiceSpeech":
                return cast(dict[str, Any], msg)

    async def test_empty_audio_replies_empty_voice_speech(self) -> None:
        """Silence (empty capture) must reply with an empty text.

        The page uses the reply to clear its transcribing indicator,
        so even a no-op transcription must be answered.  No gpt-audio
        call is made for empty PCM, so this runs offline.
        """
        ws = await self._connect_ok()
        msg = await self._voice_speech_reply(ws, "", timeout=15)
        self.assertEqual(msg["text"], "")
        self.assertIsNone(msg["speaker"])
        self.assertIsNone(msg["language"])

    async def test_received_audio_is_saved_for_debugging(self) -> None:
        """Every received clip is kept as WAV + JSON before transcription.

        The clip is silence, so no gpt-audio call is made (offline):
        the saved WAV must hold the exact received samples (wake
        prefix included) and the note the wake flags and the outcome.
        Older recordings beyond ``VOICE_DEBUG_KEEP`` are pruned (a
        transcript arriving for one afterwards leaves no note behind),
        and an unwritable folder does not stop the reply.
        """
        saved_home = os.environ.get("KISS_HOME")
        os.environ["KISS_HOME"] = str(Path(self.tmpdir) / "home")
        try:
            folder = voice_debug_dir()
            folder.mkdir(parents=True)
            for i in range(VOICE_DEBUG_KEEP):
                (folder / f"00000000-{i:03d}.wav").write_bytes(b"")
                (folder / f"00000000-{i:03d}.json").write_text("{}")
            ws = await self._connect_ok()
            pcm = b"\x01\x00" * 16000
            msg = await self._voice_speech_reply(
                ws, base64.b64encode(pcm).decode("ascii"), timeout=15,
                extra={
                    "wakePrefixed": True, "wakeSamples": 8000,
                    "wakeAgreed": True,
                },
            )
            self.assertEqual(msg["text"], "")
            wavs = sorted(folder.glob("*.wav"))
            self.assertEqual(len(wavs), VOICE_DEBUG_KEEP)
            self.assertFalse((folder / "00000000-000.wav").exists())
            self.assertFalse((folder / "00000000-000.json").exists())
            # Its transcription ends only now: no note without a recording, which no sweep finds.
            update_voice_recording_info(folder / "00000000-000.wav", {"text": "late"})
            self.assertEqual(len(list(folder.glob("*.json"))), VOICE_DEBUG_KEEP)
            with wave.open(str(wavs[-1]), "rb") as wf:
                self.assertEqual(wf.getframerate(), 16000)
                self.assertEqual(wf.readframes(wf.getnframes()), pcm)
            note = json.loads(wavs[-1].with_suffix(".json").read_text())
            self.assertEqual(note, {
                "wakePrefixed": True, "wakeSamples": 8000, "wakeAgreed": True,
                "text": "", "language": None, "accepted": False,
            })

            shutil.rmtree(folder)
            folder.write_text("not a folder")
            msg = await self._voice_speech_reply(
                ws, base64.b64encode(pcm).decode("ascii"), timeout=15,
            )
            self.assertEqual(msg["text"], "")
            self.assertIsNone(save_voice_recording(pcm, {}))
            note_dir = Path(self.tmpdir) / "clip.json"
            note_dir.mkdir()
            update_voice_recording_info(note_dir.with_suffix(".wav"), {})
            self.assertTrue(note_dir.is_dir())
        finally:
            if saved_home is None:
                os.environ.pop("KISS_HOME", None)
            else:
                os.environ["KISS_HOME"] = saved_home

    async def test_undecodable_audio_replies_empty_voice_speech(self) -> None:
        """Malformed base64 must degrade to an empty transcription."""
        ws = await self._connect_ok()
        msg = await self._voice_speech_reply(
            ws, "!!!not-base64$$$", timeout=15,
        )
        self.assertEqual(msg["text"], "")
        self.assertIsNone(msg["speaker"])
        self.assertIsNone(msg["language"])

    async def test_oversized_audio_replies_empty_voice_speech(self) -> None:
        """An absurdly large payload is dropped, not transcribed."""
        ws = await self._connect_ok()
        oversized = base64.b64encode(b"\x00" * (4 * 1024 * 1024)).decode()
        msg = await self._voice_speech_reply(ws, oversized, timeout=15)
        self.assertEqual(msg["text"], "")
        self.assertIsNone(msg["speaker"])
        self.assertIsNone(msg["language"])

    async def test_dictation_comes_back_whole_and_names_no_speaker(self) -> None:
        """Speech typed with the composer's mic keeps its first word.

        A message marked ``dictation`` follows no wake word, so a first
        word that sounds like the name ("Soccer") is the user's and must
        come back; it used to be cut.  No speaker is looked for either:
        the page types the words for the user, and the speaker model is
        a download no dictation should wait for.

        The page sends such an utterance in pieces while it records it
        (``voiceStream``) and is told the words made out so far
        (``voicePartial``); a piece that names no utterance or carries
        no audio is dropped.  The speech API is a local stand-in.
        """
        api = use_speech_api(
            self,
            heard={"text": "Soccer practice is at five.", "languages": [{"code": "en"}]},
            written="en\nSoccer practice is at five.",
            words=("Soccer", " practice"),
        )
        ws = await self._connect_ok()
        spoken = _tone_pcm(1.0)
        audio = base64.b64encode(spoken).decode("ascii")
        half = base64.b64encode(spoken[:len(spoken) // 2]).decode("ascii")
        rest = base64.b64encode(spoken[len(spoken) // 2:]).decode("ascii")
        for piece in (
            {"round": "3", "audio": audio},
            {"round": True, "audio": audio},
            {"round": 3, "audio": 7},
            {"round": 3, "audio": ""},
            {"round": 3, "audio": "!!!not-base64$$$"},
            {"round": 3, "audio": half},
            {"round": 3, "audio": rest},
        ):
            await ws.send(json.dumps({"type": "voiceStream", **piece}))
        partials: list[dict[str, Any]] = []
        while len(partials) < 2:
            told = json.loads(await asyncio.wait_for(ws.recv(), timeout=15))
            if told.get("type") == "voicePartial":
                partials.append(told)
        self.assertEqual(partials, [
            {"type": "voicePartial", "round": 3, "text": "Soccer"},
            {"type": "voicePartial", "round": 3, "text": "Soccer practice"},
        ])
        msg = await self._voice_speech_reply(
            ws, audio, timeout=60, extra={"dictation": True, "round": 3},
        )
        self.assertEqual(msg["text"], "Soccer practice is at five.")
        self.assertEqual(msg["language"], "en")
        self.assertEqual(msg["round"], 3)
        self.assertIsNone(msg["speaker"])
        self.assertIsNone(self.server._voice_speaker_identifier)
        self.assertFalse(self.server._voice_speaker_broken)
        (session,) = api.sessions
        self.assertEqual(len(session["audio"]), 2 * 23999, "the two pieces, at 24 kHz")
        self.assertEqual([asked["pcm"] for asked in api.transcriptions], [spoken])
        self.assertEqual(len(api.chats), 1, "the audio model writes the words, once")

        # An utterance that ends without audio is typed as nothing, and
        # what was sent ahead of it is given up there and then; one that
        # is never finished ends with its connection.
        for round_tag in (4, 5):
            await ws.send(json.dumps({"type": "voiceStream", "round": round_tag, "audio": audio}))
            await _grown(api.sessions, round_tag - 2, "its session")
            session = api.sessions[-1]
            await _grown(session["updates"], 1, "asked for")
            if round_tag == 4:
                msg = await self._voice_speech_reply(
                    ws, "", timeout=15, extra={"dictation": True, "round": 4},
                )
                self.assertEqual((msg["text"], msg["round"]), ("", 4))
            else:
                await ws.close()
            await _until(session["closed"].is_set, "its session is closed")
        self.assertEqual(
            (len(api.transcriptions), len(api.chats)), (1, 1), "nothing more was asked for",
        )

    @pytest.mark.live_api
    @unittest.skipUnless(
        HAVE_MAC_TTS, "requires macOS `say` and `afconvert`",
    )
    @unittest.skipUnless(
        HAVE_OPENAI_KEY, "requires OPENAI_API_KEY (real gpt-audio call)",
    )
    async def test_actual_voice_is_transcribed(self) -> None:
        """ACTUAL VOICE: real spoken audio must come back as its text.

        Synthesizes a sentence with the macOS TTS engine — the same
        real-audio technique the wake-listener tests use — sends it
        exactly as browser-mode voice.js does after a wake, and
        requires the real gpt-audio transcription to return the words.
        """
        ws = await self._connect_ok()
        audio_b64 = _tts_pcm_base64(
            Path(self.tmpdir), "open the readme file",
        )
        msg = await self._voice_speech_reply(ws, audio_b64, timeout=180)
        text = msg["text"].lower()
        self.assertIn("readme", text)
        self.assertIn("open", text)
        self.assertEqual(msg["language"], "en")
        speaker = msg["speaker"]
        self.assertTrue(
            speaker is None or (isinstance(speaker, int) and speaker >= 1),
            f"speaker must be None or a positive int, got {speaker!r}",
        )

    @pytest.mark.live_api
    @unittest.skipUnless(
        HAVE_MAC_TTS, "requires macOS `say` and `afconvert`",
    )
    @unittest.skipUnless(
        HAVE_OPENAI_KEY, "requires OPENAI_API_KEY (real gpt-audio call)",
    )
    async def test_wake_prefixed_audio_confirms_and_strips_the_wake(
        self,
    ) -> None:
        """The dual wake check over the real WSS + gpt-audio route.

        Sends what browser-mode voice.js posts after a wake with the
        wake word's own audio prepended (``wakePrefixed`` +
        ``wakeSamples``): the transcript must confirm the wake word,
        the reply text must carry only the command, and the same
        command WITHOUT wake audio must be rejected as a false wake
        (empty text).
        """
        ws = await self._connect_ok()
        wake_pcm = _tts_pcm(Path(self.tmpdir), "wake", "Hey Sorcar")
        gap = b"\x00" * (2 * 16000)
        command_pcm = _tts_pcm(
            Path(self.tmpdir), "command", "open the readme file",
        )
        wake_samples = (len(wake_pcm) + len(gap)) // 2
        prefixed = base64.b64encode(
            wake_pcm + gap + command_pcm + b"\x00" * (2 * 2 * 16000)
        ).decode("ascii")
        msg = await self._voice_speech_reply(
            ws, prefixed, timeout=180,
            extra={"wakePrefixed": True, "wakeSamples": wake_samples},
        )
        text = msg["text"].lower()
        self.assertIn("readme", text)
        self.assertNotIn("sorcar", text)
        self.assertEqual(msg["language"], "en")

        unprefixed = base64.b64encode(
            command_pcm + b"\x00" * (2 * 2 * 16000)
        ).decode("ascii")
        rejected = await self._voice_speech_reply(
            ws, unprefixed, timeout=180, extra={"wakePrefixed": True},
        )
        self.assertEqual(rejected["text"], "")
        self.assertIsNone(rejected["language"])


if __name__ == "__main__":
    unittest.main()
