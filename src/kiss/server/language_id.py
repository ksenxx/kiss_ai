# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Which of the user's languages an utterance is spoken in.

The transcription models name the language of speech from every
language there is, and they got it wrong for the owner, who speaks
English, Hindi and Bengali only: gpt-audio tagged that speech ``ur``,
``ru``, ``fr``, ``es``, ``it``, ``tr``, ``ko`` or ``id``, and
gpt-transcribe wrote Hindi down in Urdu, Gurmukhi or even Dhivehi
script and short Bengali words as English ("Obose.", "Hummel.").  When
the user lists the languages they speak (``voice_languages`` in
``config.json``, ``KISS_VOICE_LANGUAGES``, e.g. ``en,hi,bn``),
:func:`identify_language` asks an audio model to pick one of those and
nothing else, and the voice paths take its answer for the language of
the speech.

Measured on 2026-12-18 over 430 clips of English, Hindi and Bengali
(FLEURS read speech, whole sentences and their first two seconds;
one-to-six-word commands in four synthetic voices; 79 of the owner's
own recordings): the closed choice by gemini-3.8-flash-low was wrong
for 5 or 6 clips (gemini-3.7-flash-low 5 to 9, gemini-3.8-flash 6,
gemini-3.5-flash-lite 28, gpt-audio about 40, most of them refusals),
against 53 wrong languages of the dictation path and 61 of the wake
path before.  The clips it still gets wrong are two-second fragments
that hold only an English name ("Majorcan", "Timbuktu") and one-word
commands ("Send.", "Calmly.") that sound like Hindi or Bengali words.
It answered in 1.9 s (median; 2.8 s at the 90th percentile).
"""

from __future__ import annotations

import concurrent.futures
import logging
import threading

from kiss.core import config as config_module
from kiss.core import user_context
from kiss.core.kiss_agent import KISSAgent
from kiss.core.models.model import Attachment

logger = logging.getLogger(__name__)

#: Who asks the models of the voice input, in the ledger of a guest's
#: spend (:func:`kiss.server.office_ai.account_guest_agent`).
VOICE = "KISS Voice"
LANGUAGE_ID_MODEL = "gemini-3.8-flash-low"
#: Bound of one language identification request.
LANGUAGE_ID_TIMEOUT_SECONDS = 10.0
#: How many requests are under way at once, of all the voice paths
#: together (:func:`request_language`).
MAX_REQUESTS = 4
#: One permit for each request that may still start, on a thread of its
#: own beside the transcription's: an utterance's language is asked for
#: while it is being transcribed.
_free_threads = threading.BoundedSemaphore(MAX_REQUESTS)
#: The names the model is told the languages by.  A tag missing here is
#: named by the tag itself.
LANGUAGE_NAMES = {
    "ar": "Arabic",
    "bn": "Bengali (Bangla)",
    "de": "German",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "gu": "Gujarati",
    "hi": "Hindi",
    "it": "Italian",
    "ja": "Japanese",
    "kn": "Kannada",
    "ko": "Korean",
    "ml": "Malayalam",
    "mr": "Marathi",
    "pa": "Punjabi",
    "pt": "Portuguese",
    "ru": "Russian",
    "ta": "Tamil",
    "te": "Telugu",
    "ur": "Urdu",
    "zh": "Chinese",
}


def voice_languages() -> list[str]:
    """Return the languages the user speaks, as lowercase tags.

    Read from ``DEFAULT_CONFIG.voice_languages``, a comma-separated
    list (``"en,hi,bn"``), each tag once, in the order given.

    Returns:
        The tags; empty when the user listed none, and speech may then
        be in any language.
    """
    tags: list[str] = []
    for raw in config_module.DEFAULT_CONFIG.voice_languages.split(","):
        tag = raw.strip().lower()
        if tag and tag not in tags:
            tags.append(tag)
    return tags


def join_names(names: list[str]) -> str:
    """Return *names* as an English list: "A", "A or B", "A, B or C".

    Args:
        names: The items, in order.

    Returns:
        The items joined by commas and a last "or".
    """
    if len(names) < 3:
        return " or ".join(names)
    return ", ".join(names[:-1]) + " or " + names[-1]


def language_names(languages: list[str]) -> str:
    """Return the English names of *languages* as a list ("English or Hindi").

    Args:
        languages: Language tags.

    Returns:
        Their names (:data:`LANGUAGE_NAMES`, else the tag) joined by
        :func:`join_names`.
    """
    return join_names([LANGUAGE_NAMES.get(tag, tag) for tag in languages])


def language_id_prompt(languages: list[str]) -> str:
    """Return what the model is asked about an utterance.

    Args:
        languages: The tags it may answer with, at least two.

    Returns:
        The instruction that follows the audio in the request.
    """
    prompt = (
        "The audio above is a short recording of one person speaking. It is in "
        f"exactly one of these languages: {language_names(languages)}. "
    )
    if "en" in languages:
        prompt += (
            "English spoken with any accent is English, and a lone English word "
            "or short English command is English. Sentences in the other "
            "languages may contain English words or names; they are still in "
            "those languages. "
        )
    return prompt + f"Reply with exactly one tag: {join_names(languages)}."


def identify_language(wav: bytes, languages: list[str]) -> str | None:
    """Return which of *languages* the utterance *wav* is spoken in.

    Args:
        wav: The utterance as a WAV file
            (:func:`~kiss.server.speech.pcm_to_wav_bytes`).
        languages: The tags to choose from (:func:`voice_languages`).

    Returns:
        One of *languages*: the only one when there is one; else the
        model's choice, or ``None`` when there are none, the request
        failed or the reply names none of them.
    """
    # Imported here: ``office_ai`` imports the speech modules, which import this one.
    from kiss.server import office_ai

    if len(languages) == 1:
        return languages[0]
    if not languages:
        return None
    agent = KISSAgent("voice-language-id")
    try:
        reply = agent.run(
            model_name=LANGUAGE_ID_MODEL,
            prompt_template=language_id_prompt(languages),
            is_agentic=False,
            verbose=False,
            # Gemini bounds a request by its stall timeout.
            model_config={"stream_stall_timeout": LANGUAGE_ID_TIMEOUT_SECONDS},
            attachments=[Attachment(wav, "audio/wav")],
        )
    except Exception:
        user_context.log_failure(logger, "%s request failed", LANGUAGE_ID_MODEL)
        return None
    finally:
        # A guest's request is the guest's spend, answered or not.
        office_ai.account_guest_agent(VOICE, agent, LANGUAGE_ID_MODEL)
    words = reply.strip().strip(".*`'\" ").lower().split()
    tag = words[0].strip(".*`'\",") if words else ""
    return tag if tag in languages else None


def request_language(
    wav: bytes, languages: list[str],
) -> concurrent.futures.Future[str | None] | None:
    """Ask :func:`identify_language` about *wav* on a thread of its own, when one is free.

    A request never waits for its turn.  An API that does not answer
    keeps a thread for half a minute, and a request that started
    behind such ones was made, and paid for, after its answer was
    given up on, with its audio kept until then.

    Args:
        wav: The utterance as a WAV file.
        languages: The tags to choose from, at least two.

    Returns:
        The request, or ``None`` when :data:`MAX_REQUESTS` are under
        way or no thread can be started: the utterance's language is
        then the one its transcription names.
    """
    if not _free_threads.acquire(blocking=False):
        return None
    request: concurrent.futures.Future[str | None] = concurrent.futures.Future()
    # A thread started for the request, not a pool's queue: a pool
    # queues the request before it starts a thread, and one it could
    # not start was still made, and paid for, once a thread was free.
    thread = threading.Thread(
        target=_answer, args=(request, wav, languages), name="kiss-language-id", daemon=True,
    )
    try:
        thread.start()
    except RuntimeError:  # no thread to be had
        _free_threads.release()
        logger.warning("No thread for a language request", exc_info=True)
        return None
    return request


def _answer(
    request: concurrent.futures.Future[str | None], wav: bytes, languages: list[str],
) -> None:
    """Answer *request* with :func:`identify_language` of *wav*, its permit freed first."""
    try:
        language = identify_language(wav, languages)
    finally:
        _free_threads.release()
    request.set_result(language)
