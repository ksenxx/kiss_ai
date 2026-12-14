# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Helper utilities for Sorcar agent backends (autocomplete, model info, media dir)."""

from __future__ import annotations

from pathlib import Path

from kiss.core import singularity
from kiss.core.models.model_info import _OPENAI_PREFIXES

# The web app's static files (``kiss/webapp/media``), served by the web
# server and read by the standalone launcher for the app icon.
MEDIA_DIR = Path(__file__).resolve().parent.parent / "webapp" / "media"


def media_dirs() -> list[Path]:
    """Return the folders the web app's files are in: the released one first.

    An installation with private features (:mod:`kiss.core.singularity`)
    has a second folder, of the files of those features.
    """
    private = singularity.module("webapp")
    return [MEDIA_DIR] if private is None else [MEDIA_DIR, private.MEDIA]


def media_file(name: str) -> Path:
    """Return where the web app's file *name* is.

    Args:
        name: The file's path under a folder of :func:`media_dirs`.

    Returns:
        The file in the first folder that has it; where neither has it,
        its path in the released folder, which is then no file.
    """
    for folder in media_dirs():
        if (folder / name).is_file():
            return folder / name
    return MEDIA_DIR / name


def media_sources(name: str) -> list[Path]:
    """Return the files the content of the web app's file *name* is made of.

    The file itself and, where a private feature has parts of its own
    in it, the file of those parts: a change of either changes what
    :func:`media_bytes` returns.
    """
    private = singularity.module("webapp")
    sources = [media_file(name)]
    if private is not None and (private.FRAGMENTS / name).is_file():
        sources.append(private.FRAGMENTS / name)
    return sources


def filled_media(name: str, content: bytes) -> bytes:
    """Return *content*, the bytes of the released file *name*, as a page is to get them.

    A released file holds a line ``@@singularity:<id>@@`` wherever a
    private feature has a part of its own; an installation with that
    feature puts the part there, and one without serves the line, a
    comment, as it is.
    """
    private = singularity.module("webapp")
    return content if private is None else bytes(private.filled(name, content))


def media_bytes(name: str) -> bytes:
    """Return the content of the web app's file *name* as a page is to get it.

    Raises:
        OSError: There is no such file, or it cannot be read.
    """
    return filled_media(name, media_file(name).read_bytes())


def media_text(name: str) -> str:
    """Return :func:`media_bytes` of the text file *name* as a string (UTF-8)."""
    return media_bytes(name).decode("utf-8")


def clip_autocomplete_suggestion(query: str, suggestion: str) -> str:
    """Normalise an autocomplete continuation suffix for ghost display.

    *suggestion* is always a continuation **suffix** (a prefix-matched
    history task minus the query, or an identifier candidate minus the
    typed partial) — the call site (``_AutocompleteMixin._complete``)
    strips the query before calling.  It must therefore NOT be prefix-stripped again here: a
    legitimate suffix can itself begin with the query text (active file
    holds ``quxqux_token``, user typed ``qux`` → suffix ``qux_token``),
    and re-stripping would corrupt the accepted completion (``qux`` +
    ``_token`` types the non-existent ``qux_token``).

    For the same reason it must NOT strip quote characters at the
    suffix boundary: they are real characters of the matched history
    task, not LLM decoration (history ``run "make test"`` typed as
    ``run "make`` continues with `` test"`` — stripping the closing
    quote would make the accepted completion diverge from the task).
    Quote-stripping belongs only to :func:`clean_llm_output`, which
    handles raw LLM responses.

    Stops at newlines — including CR/CRLF and unicode line
    boundaries, so a CRLF-sourced suggestion never leaks a trailing
    ``"\\r"`` (or an embedded lone CR) into the ghost text.

    Normalises the cursor-to-ghost gap so the overlay (which uses
    ``white-space: pre-wrap``) never renders visible extra spaces
    between the user's cursor and the start of the ghost text:

    - When the user's query is empty or already ends in whitespace, the
      user's cursor (or empty input) already provides the gap, so any
      leading whitespace on the suggestion would render as visible
      *extra* spaces.  All leading whitespace is stripped.

    - When the query ends in a non-whitespace character, exactly one
      space is allowed as the legitimate cursor-to-ghost separator
      (e.g. query ``"fix"`` + suggestion ``" the bug"`` reads as
      ``"fix the bug"``).  Any *additional* leading whitespace is the
      same visible-padding bug — it happens when the prefix-matched
      history task contains consecutive spaces (e.g. user types
      ``"parse"`` and history holds ``"parse  arguments"`` with two
      spaces) — and is collapsed away, leaving exactly one separator
      space.  A suggestion that starts with non-whitespace gets no
      separator prepended (e.g. identifier completion ``"os.pa"`` →
      ``"th"``).
    """
    s = suggestion
    if not s:
        return ""
    s = s.splitlines()[0]
    if not query or (query[-1:].isspace()):
        s = s.lstrip()
    else:
        stripped = s.lstrip()
        if len(stripped) != len(s):
            s = " " + stripped
    return s


def model_vendor(name: str) -> tuple[str, int]:
    """Return (vendor_display_name, sort_order) for a model name.

    Args:
        name: The model name string.

    Returns:
        Tuple of (display name, numeric sort order).  Each vendor has its
        own order, so a sort on it keeps every vendor's models contiguous
        (the model picker draws a group header wherever the vendor changes).
        A name of none of the vendors below is ``"Other"``, last.
    """
    if name.startswith(("claude-", "cc/")):
        return "Anthropic", 0
    if name.startswith("bedrock/"):
        return "Bedrock", 1
    if name.startswith("openai/") or name.startswith(_OPENAI_PREFIXES):
        return "OpenAI", 2
    if name.startswith("gemini-"):
        return "Gemini", 3
    if name.startswith("openrouter/"):
        return "OpenRouter", 4
    return "Other", 5


SUGGESTION_LIMIT = 20
