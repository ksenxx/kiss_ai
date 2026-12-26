# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for GPT-audio speech synthesis of the ``talk`` tool.

Calls the real OpenAI default GPT audio model (``gpt-audio-1.5``, no
mocks) and checks
that :func:`kiss.core.speech_synthesis.synthesize_talk_audio`
returns base64 MP3 audio whose decoded bytes carry a valid MP3 stream
header and whose audio-billed spend is reported through ``usage_out``,
plus the degradation contract (empty text / bad model → None).
"""

import base64
import re
from pathlib import Path

import pytest

from kiss.core import user_context
from kiss.core.speech_synthesis import synthesize_talk_audio
from kiss.tests.conftest import requires_openai_api_key


def _is_mp3(data: bytes) -> bool:
    """True when *data* starts with an ID3 tag or an MPEG frame sync."""
    return data.startswith(b"ID3") or (
        len(data) > 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0
    )


@pytest.mark.live_api
@requires_openai_api_key
@pytest.mark.parametrize(
    ("text", "emotion", "min_bytes"),
    [
        # A short cheerful utterance.
        ("Hi there! I'm KISS Sorcar, and this is my new natural voice.", "cheerful", 1000),
        # The default narrator voice reads a multi-sentence script as one
        # substantial clip (the case where breaks/stutter artifacts used
        # to appear).
        (
            "I finished refactoring the parser module. All twelve tests "
            "pass. Let me know if you would like a deeper cleanup next.",
            "",
            10000,
        ),
        # Literal ``{...}`` braces survive KISSAgent's prompt-template
        # substitution untouched.
        ('The config is {"retries": 3} and the template stays {script}.', "", 1000),
    ],
    ids=["short-cheerful", "multi-sentence-default-voice", "literal-braces"],
)
def test_synthesize_returns_playable_mp3_and_billed_usage(
    text: str, emotion: str, min_bytes: int,
) -> None:
    """The text synthesizes to valid MP3 audio and its audio-billed spend is reported."""
    usage: dict = {}
    result = synthesize_talk_audio(
        text, language="en-US", emotion=emotion, usage_out=usage,
    )
    assert result is not None
    audio_b64, mime = result
    assert mime == "audio/mpeg"
    data = base64.b64decode(audio_b64)
    assert len(data) > min_bytes
    assert _is_mp3(data)
    assert usage["total_tokens_used"] > 0
    # Over 100 tokens' worth at the cheapest audio rate ($10 per million).
    assert usage["budget_used"] > 100 * 10.0 / 1e6


@pytest.mark.live_api
@requires_openai_api_key
def test_synthesis_persists_no_trajectory_files() -> None:
    """A TTS run must not write a trajectory YAML to the artifact dir.

    Speech synthesis is an infrastructure call made once per spoken
    utterance; ``TalkSynthesisAgent`` overrides ``_save`` so no
    trajectory files pile up in the artifact directory.
    """
    from pathlib import Path

    from kiss.core import config as config_module

    traj_dir = Path(config_module.get_artifact_dir()) / "trajectories"
    pattern = "trajectory_talk-speech-synthesis_*.yaml"
    before = set(traj_dir.glob(pattern)) if traj_dir.exists() else set()
    assert synthesize_talk_audio("Quick trajectory check.") is not None
    after = set(traj_dir.glob(pattern)) if traj_dir.exists() else set()
    assert after == before


def test_empty_text_returns_none() -> None:
    """Blank text must not hit the API and must return None."""
    assert synthesize_talk_audio("") is None
    assert synthesize_talk_audio("   \n") is None


def test_api_failure_degrades_to_none(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A nonexistent model fails the API call and returns None.

    The daemon's stderr is told of it: the owner's line holds the error's
    text, the line of a guest's task only what kind of error it was (the
    text of an error can quote the script that was to be spoken).
    """
    guest = user_context.UserContext("alice@example.com", tmp_path / "store", tmp_path / "home")
    for ctx in (None, guest):
        with user_context.use(ctx):
            assert synthesize_talk_audio("hello", model="no-such-model-xyz") is None
    owners, guests = capsys.readouterr().err.splitlines()
    assert owners.startswith("talk speech synthesis failed: ") and "no-such-model-xyz" in owners
    assert re.fullmatch(r"talk speech synthesis failed: <\w+ of a guest's task>", guests), guests
