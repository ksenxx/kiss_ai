# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: speech written down in the language it was said in, and a failure that is raised.

``transcribe_pcm`` asks the speech-to-text for the words as they were
said, never for a translation, with the product's name spelled as it
is; of a recording that begins with the wake word it asks for that word
in Latin letters instead, and beside that for a second transcript as
of any other recording.  ``raise_failure`` raises when
the model does not answer, so that a caller that keeps a record of what
was said can tell silence from a provider that is down.

The tests drive the real ``transcribe_pcm`` against the scripted local
chat-completions server of the agent tests, which the transcription
model is sent to by ``OPENAI_BASE_URL``: nothing leaves the machine.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from typing import Any

import pytest

from kiss.core import config as config_module
from kiss.server import speech
from kiss.tests.agents.sorcar.local_model_server import ScriptedHandler, serve, text_body
from kiss.tests.server.test_voice_dual_check import (
    _asked,
    _second_transcripts_ended,
    _tone_pcm,
)

NO_WORDS: dict[str, Any] = {"text": "", "language": None}
"""What ``transcribe_pcm`` returns for sound that holds no words."""


class RefusingModel(ScriptedHandler):
    """The scripted model; while ``down`` is set it answers as a provider that refuses the key."""

    down = threading.Event()

    def do_POST(self) -> None:  # noqa: N802
        """Answer as scripted, or with a 401 while the provider is down."""
        if RefusingModel.down.is_set():
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            # The SDK surfaces the provider's error.message, not a raw HTML body.
            body = b'{"error":{"message":"Incorrect API key provided"}}'
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_POST()


def tone() -> bytes:
    """Return a second of a loud 440 Hz tone (16 kHz mono s16le): sound that counts as speech."""
    return _tone_pcm(1.0, 20000)


@pytest.fixture
def requests(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict[str, Any]]]:
    """Serve a model that hears French, as the transcription model; yield what it is asked."""
    RefusingModel.down.clear()
    # No listed language (KISS_VOICE_LANGUAGES): only gpt-audio, on the local server.
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "voice_languages", "")
    with serve([text_body("fr\nNous livrons vendredi.")], RefusingModel) as (url, received):
        monkeypatch.setenv("OPENAI_BASE_URL", url)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-kiss-verbatim-test")
        monkeypatch.setenv("KISS_VOICE_AUDIO_TIMEOUT", "20")
        yield received
    RefusingModel.down.clear()


def test_the_words_are_asked_for_as_they_were_said(requests: list[dict[str, Any]]) -> None:
    """The model is asked for the words in their language; of the wake word only after one."""
    assert speech.transcribe_pcm(tone()) == {
        "text": "Nous livrons vendredi.", "language": "fr",
    }
    # French that does not begin with the wake word is no command.
    heard = speech.transcribe_pcm(tone(), expect_wake_prefix=True)
    _second_transcripts_ended()
    assert heard == NO_WORDS
    as_said, *after_the_wake_word = (_asked(request) for request in requests)
    assert as_said == speech.TRANSCRIPTION_USER_PROMPT + speech.PRODUCT_NAME_PROMPT
    assert "Never translate" in as_said and speech.WAKE_PHRASE not in as_said
    told_of_it = speech.TRANSCRIPTION_USER_PROMPT + speech.WAKE_WORD_PROMPT
    assert speech.WAKE_PHRASE in told_of_it
    # The recording's second transcript is asked for as the words above were; it
    # is not made when the recording is decided before its turn has come.
    assert sorted(after_the_wake_word) in ([told_of_it], sorted([as_said, told_of_it]))


def test_a_model_that_does_not_answer_is_raised_to_the_caller_that_asks(
    requests: list[dict[str, Any]], capsys: pytest.CaptureFixture[str],
) -> None:
    """A failed call comes back as no words, unless the caller asked to be told of it."""
    RefusingModel.down.set()
    assert speech.transcribe_pcm(tone()) == NO_WORDS
    # The one user of the machine is told why, in the provider's words.
    told = capsys.readouterr().err
    assert "transcription failed: " in told and "Incorrect API key provided" in told
    with pytest.raises(Exception, match="Incorrect API key provided"):
        speech.transcribe_pcm(tone(), raise_failure=True)
    assert "transcription failed" not in capsys.readouterr().err
    # Silence holds no words, whatever was asked for: the model is not called.
    RefusingModel.down.clear()
    assert speech.transcribe_pcm(bytes(32_000), raise_failure=True) == NO_WORDS
    assert requests == []
