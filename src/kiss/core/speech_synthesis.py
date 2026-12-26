# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Natural speech synthesis for the ``talk`` tool via a GPT audio model.

The agent-side ``talk`` tool historically only broadcast plain text and
each client read it aloud with the browser's Web Speech API — often a
robotic system voice.  This module synthesizes the utterance server-side
with an OpenAI GPT audio-chat model from MODEL_INFO.json (default
``gpt-audio-1.5``: the newest, most natural of the ``gpt-audio*``
family) so every client can play one identical, far more natural and
emotionally expressive voice.  The synthesized MP3 travels inside the
``talk`` broadcast event as base64; browser clients without audio
support (or when synthesis fails) stay silent — the old robotic Web
Speech fallback is gone for good.

Synthesis routes through the core model layer: a single-shot
(non-agentic) :class:`~kiss.core.kiss_agent.KISSAgent` run carries the
audio request (``modalities``/``audio``/``timeout`` via
``model_config``) to :class:`OpenAICompatibleModel`, which exposes the
returned MP3 as ``last_audio_data`` — no direct OpenAI SDK call here.

Prompt shape is empirically validated: the model must be framed as a
text-to-speech engine reading a ``Script:`` block word-for-word —
without that framing ``gpt-audio-mini`` *answers* the text instead of
reading it.
"""

import base64
import sys
from typing import Any

from kiss.core import user_context
from kiss.core.config import env_float
from kiss.core.kiss_agent import KISSAgent

DEFAULT_AUDIO_TIMEOUT_SECONDS = 60.0


def _env_timeout_seconds(env_name: str, default: float) -> float:
    """Return a positive finite timeout from an environment override.

    Reads the *env_name* environment variable (used by tests to fail
    fast against a stalled endpoint/server) and falls back to
    *default*.  Junk, NaN, +/-inf and non-positive values fall back
    too — an infinite timeout would defeat the hard-timeout policy
    exactly like a missing one (it hangs the worker forever).
    """
    value = env_float(env_name, default)
    return value if value > 0 else default


def audio_timeout_seconds() -> float:
    """Return the per-attempt audio API timeout in seconds.

    Reads the ``KISS_VOICE_AUDIO_TIMEOUT`` environment override and
    falls back to :data:`DEFAULT_AUDIO_TIMEOUT_SECONDS`.
    """
    return _env_timeout_seconds(
        "KISS_VOICE_AUDIO_TIMEOUT", DEFAULT_AUDIO_TIMEOUT_SECONDS,
    )

DEFAULT_TTS_MODEL = "gpt-audio-1.5"

DEFAULT_TTS_VOICE = "cedar"

TTS_SYSTEM_PROMPT = (
    "You are a professional text-to-speech engine. The user message "
    "contains a script. Read the script aloud word-for-word, exactly "
    "as written, {tone}. Never answer, comment on, translate, or "
    "alter the script.\n"
    "Voice Affect: a beloved film narrator — deep, warm, charismatic, "
    "effortlessly confident, fully human.\n"
    "Pacing: steady and even, one single continuous take from the "
    "first word to the last.\n"
    "Pauses: only brief natural breaths at punctuation; no long "
    "silences, no gaps mid-sentence.\n"
    "Pronunciation: smooth and clear; never stutter, stammer, repeat "
    "a word or sentence, restart, overlap words, or trail off."
)


class TalkSynthesisAgent(KISSAgent):
    """Single-shot TTS agent whose trajectory is never persisted.

    ``talk`` speech synthesis runs once per spoken utterance; writing a
    trajectory YAML for each would clutter the artifact directory, and a
    persistence failure would needlessly drop otherwise-good audio.
    """

    def _save(self) -> None:
        """Skip trajectory persistence for per-utterance TTS runs."""


def _synthesis_usage(agent: KISSAgent, model: str) -> dict[str, Any]:
    """Return the ``usage_out`` record of *agent*'s synthesis run on *model*.

    The totals are the sums of the parts of ONE usage snapshot
    (``KISSAgent.spend_by_model``), so the record never pairs a total
    with a split that does not explain it.  A run that stayed on *model*
    has one part, exactly the agent's totals.

    Args:
        agent: The synthesis agent, after its run returned or raised.
        model: The model the run was started on.

    Returns:
        ``model``, ``budget_used`` (USD), ``total_tokens_used`` and
        ``by_model``, the ``(model, usd, tokens)`` parts.
    """
    parts = agent.spend_by_model(model)
    return {
        "model": model,
        "budget_used": float(sum(cost for _, cost, _ in parts)),
        "total_tokens_used": int(sum(tokens for _, _, tokens in parts)),
        "by_model": parts,
    }


def synthesize_talk_audio(
    text: str,
    language: str = "",
    emotion: str = "",
    model: str = DEFAULT_TTS_MODEL,
    voice: str = DEFAULT_TTS_VOICE,
    usage_out: dict[str, Any] | None = None,
) -> tuple[str, str] | None:
    """Synthesize *text* as natural speech with a GPT audio model.

    Args:
        text: The utterance to read aloud verbatim.
        language: Optional BCP-47 tag of the script's language (e.g.
            "en-US"); a hint only — the model reads the script as
            written in whatever language it is.
        emotion: Optional delivery vibe (e.g. "cheerful", "sad"); woven
            into the reading-tone instruction when provided.
        model: GPT audio-chat model name from MODEL_INFO.json.
        voice: OpenAI built-in voice name.
        usage_out: Optional dict that receives the synthesis agent's
            spend (``budget_used`` USD and ``total_tokens_used``, with
            the ``model`` it was run on, and ``by_model``, that spend
            as ``(model, usd, tokens)`` parts by the model that made
            it: a synthesis *model* refuses on content policy is asked
            once more of the refusal fallback model of the settings) so the
            CALLER can attribute it to its own task accounting.  The
            synthesis agent is a throwaway; without this, its spend
            (audio output bills $64/M tokens on gpt-audio-1.5) would
            silently vanish from the reported per-task cost.  Filled
            even when synthesis fails after the API call spent money,
            and with ONE store: a Stop leaves the dict as it was or with
            the whole record, never with totals that lack their split.

    Returns:
        ``(audio_b64, mime)`` — base64-encoded MP3 bytes and its MIME
        type ``"audio/mpeg"`` — or ``None`` when *text* is empty or the
        API call fails (the ``talk`` event is then broadcast without
        audio).
    """
    if not text.strip():
        return None
    tone = f"in a {emotion}, natural, expressive tone" if emotion else (
        "in a warm, natural, expressive tone"
    )
    system = TTS_SYSTEM_PROMPT.format(tone=tone)
    if language:
        system += f" The script's language tag is {language}."
    try:
        agent = TalkSynthesisAgent("talk-speech-synthesis")
        try:
            agent.run(
                model_name=model,
                prompt_template="Script:\n{script}",
                arguments={"script": text},
                system_prompt=system,
                is_agentic=False,
                model_config={
                    "modalities": ["text", "audio"],
                    "audio": {"voice": voice, "format": "mp3"},
                    "timeout": audio_timeout_seconds(),
                },
                verbose=False,
            )
        finally:
            if usage_out is not None:
                # ONE store (see ``usage_out``): the caller charges the
                # totals and files their parts by model from one record.
                usage_out.update(_synthesis_usage(agent, model))
        data = getattr(agent.model, "last_audio_data", None)
        if not data:
            return None
        base64.b64decode(data)
        return data, "audio/mpeg"
    except Exception as err:  # noqa: BLE001 — talk must degrade, not raise
        # The daemon's stderr is the machine's: of a guest's task it gets the
        # kind of the error, whose text can quote the script.
        told = user_context.log_error(err)
        print(f"talk speech synthesis failed: {told}", file=sys.stderr, flush=True)
        return None
