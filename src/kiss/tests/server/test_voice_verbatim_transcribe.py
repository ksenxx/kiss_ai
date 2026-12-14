# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: speech written down in the language it was said in, and a failure that is raised.

``transcribe_pcm`` has two options for a caller that keeps a record of
what was said instead of taking a dictated command: ``verbatim`` asks the
speech-to-text for the words as they were said, not for their English,
and ``raise_failure`` raises when the model does not answer, so that such
a caller can tell silence from a provider that is down.

The tests drive the real ``transcribe_pcm`` against the scripted local
chat-completions server of the agent tests, which the transcription
model is sent to by ``OPENAI_BASE_URL``: nothing leaves the machine.
"""

from __future__ import annotations

import math
import struct
import threading
from collections.abc import Iterator
from typing import Any

import pytest

from kiss.server import speech
from kiss.tests.agents.sorcar.local_model_server import ScriptedHandler, serve, text_body

NO_WORDS: dict[str, Any] = {"text": "", "language": None}
"""What ``transcribe_pcm`` returns for sound that holds no words."""


class RefusingModel(ScriptedHandler):
    """The scripted model; while ``down`` is set it answers as a provider that refuses the key."""

    down = threading.Event()

    def do_POST(self) -> None:  # noqa: N802
        """Answer as scripted, or with a 401 while the provider is down."""
        if RefusingModel.down.is_set():
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_error(401, "Incorrect API key provided")
            return
        super().do_POST()


def tone() -> bytes:
    """Return a second of a loud 440 Hz tone (16 kHz mono s16le): sound that counts as speech."""
    return b"".join(
        struct.pack("<h", int(20000 * math.sin(2 * math.pi * 440 * i / speech.SAMPLE_RATE)))
        for i in range(speech.SAMPLE_RATE)
    )


def asked(request: dict[str, Any]) -> str:
    """Return what the model was asked to do with the sound of *request*."""
    sound, words = next(m for m in request["messages"] if m["role"] == "user")["content"]
    assert sound["type"] == "input_audio"
    return str(words["text"])


@pytest.fixture
def requests(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict[str, Any]]]:
    """Serve a model that hears French, as the transcription model; yield what it is asked."""
    RefusingModel.down.clear()
    with serve([text_body("fr\nNous livrons vendredi.")], RefusingModel) as (url, received):
        monkeypatch.setenv("OPENAI_BASE_URL", url)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-kiss-verbatim-test")
        monkeypatch.setenv("KISS_VOICE_AUDIO_TIMEOUT", "20")
        yield received
    RefusingModel.down.clear()


def test_verbatim_asks_for_the_words_as_they_were_said(requests: list[dict[str, Any]]) -> None:
    """With ``verbatim`` the model is asked for the words in their language, else for English."""
    assert speech.transcribe_pcm(tone(), verbatim=True) == {
        "text": "Nous livrons vendredi.", "language": "fr",
    }
    speech.transcribe_pcm(tone())
    as_said, in_english = (asked(request) for request in requests)
    assert as_said == speech.VERBATIM_USER_PROMPT
    assert "English" not in as_said
    assert in_english == speech.TRANSCRIPTION_USER_PROMPT
    assert "English" in in_english


def test_a_model_that_does_not_answer_is_raised_to_the_caller_that_asks(
    requests: list[dict[str, Any]], capsys: pytest.CaptureFixture[str],
) -> None:
    """A failed call comes back as no words, unless the caller asked to be told of it."""
    RefusingModel.down.set()
    assert speech.transcribe_pcm(tone()) == NO_WORDS
    assert "transcription failed" in capsys.readouterr().err
    with pytest.raises(Exception, match="Incorrect API key provided"):
        speech.transcribe_pcm(tone(), raise_failure=True)
    assert "transcription failed" not in capsys.readouterr().err
    # Silence holds no words, whatever was asked for: the model is not called.
    RefusingModel.down.clear()
    assert speech.transcribe_pcm(bytes(32_000), raise_failure=True, verbatim=True) == NO_WORDS
    assert requests == []
